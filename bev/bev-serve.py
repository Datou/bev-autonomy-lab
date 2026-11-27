# bev-serve.py — 本地推理服务：面板发来一帧传感器数据，回 BEV 语义图 + 占据图。
#
# 为什么做成独立进程而不是在浏览器里跑模型：
#   1) 与真实车端一致 —— 感知在独立进程/ECU 里跑，HMI 只订阅结果；
#   2) 面板要 7Hz 刷新，不能被推理阻塞；
#   3) 训练用的是 torch+CUDA，浏览器里没有等价物。
# 预处理与模型定义都 import 自 bev_common.py；融合模型 import 自 train-fusion.py
# （importlib 按路径加载）—— 服务与训练共用同一份实现，架构不可能分叉。
#
# 协议 v2（本地回环，简单优先）：
#   POST /bev2  body = rangeImg(128*1024*uint16 LE) + passage(256*256 uint8)
#                      + [可选] 相机 JPEG（从 262144+65536 字节到结尾；长度 0 = 没有相机图）
#               返回 语义 65536 字节 | 占据 65536 字节（占据取值 0=unknown/1=free/2=occupied）
#   POST /bev   与 /bev2 同一个 body 布局，但只回语义 65536 字节（旧面板兼容）
#   GET  /health -> {"ok":true,"ckpt":...,"classes":[...],"params":N,"dev":...,"has_camera":bool,
#                    "camera":{fov,w,h,eye*}|null, "bev_disabled":原因|null, "max_skew_ms":N,
#                    "stream":{seq,dropped,lastInferMs,clients,lastTMs,lastErr}}
#
# 协议 v3（流式第一阶段：传输/调度流式，不改模型）：
#   POST /push  body 同上（含可选相机图）。**立即 202 空体**，不做推理、不等待：
#               只是把这一帧放进"最新帧槽"（容量 1，新帧覆盖旧帧 = drop-stale，绝不排队）。
#   GET  /latest?since=<seq> -> seq(uint32 LE) | t_ms(uint32, /push 带 ?t= 时为客户端扫描时刻原样回显，
#                               否则为服务端收到该帧的毫秒时间戳低位)
#                               | sem(65536) | occ(65536)；没有比 since 更新的结果时回 204。
#   设计要点：常驻推理线程 + 条件变量，任何时刻最多一帧在算；HTTP 线程绝不持锁做推理，
#   所以"提交速率 > 推理能力"时表现为**丢帧**而不是**排队**：延迟不随时间增长。
import importlib.util, json, math, os, threading, time
from urllib.parse import urlparse, parse_qs
import numpy as np
import torch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from bev_common import (CLS_NAMES, N, OCC_FREE, OCC_MIN_HEIGHT, OCC_NAMES, OCC_OCCUPIED, OCC_UNKNOWN,
                        direction_table, decode_range, pillarize, occupancy_from_range,
                        occupancy_evidence, make_bevnet, decode_range_torch, pillarize_torch,
                        occupancy_evidence_torch, passage_torch)

CKPT = os.environ.get("BEV_CKPT", "model/bev.pt")
PORT = int(os.environ.get("BEV_PORT", "8765"))
OCC_GEOMETRY = os.environ.get("BEV_OCC_GEOMETRY", "") not in ("", "0", "false", "False")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
RANGE_BYTES, PAS_BYTES = 128 * 1024 * 2, N * N
HEAD_BYTES = RANGE_BYTES + PAS_BYTES
# Shared-GPU scheduling: 0 preserves uncapped behavior; e.g. 20 leaves time for planning.
MAX_HZ = float(os.environ.get("BEV_MAX_HZ", "0"))
if not math.isfinite(MAX_HZ) or MAX_HZ < 0:
    raise ValueError("BEV_MAX_HZ must be finite and non-negative")

# ---- 性能开关 ----
#   BEV_PROFILE=1      每个请求多打一行耗时拆分（解码/pillar/占据/前向/后处理）
#   BEV_FP16=autocast  前向用 torch.autocast(fp16)（权重保持 fp32）——实测无收益，见 optimize-ab.py
#   BEV_FP16=half      model.half()（整模型半精度）——实测更慢，留作对照
#   BEV_AZ=512|256     方位降采样（面板照旧发 1024 列，服务端按整数倍抽列；输入点云随之变稀）
#   BEV_THREADS=N      torch.set_num_threads(N)（CPU 侧线程数）——实测无影响
#   BEV_OCC_FAST=1     门控用 occupancy_evidence（只算"有没有证据"）而不是整张 3 态占据图。
#                      **默认开**：门控本来只用 `占据图 > 0`，两者逐格相同
#                      （optimize-ab.py --verify-gate 在真实帧上逐帧断言），零精度代价。
#   BEV_PILLAR_PTS=N   pillar 内最多取 N 个点（默认 32；16 有精度代价）
#   BEV_PILLAR_MINPTS=N 丢掉点数 < N 的 pillar（默认 1 = 不丢）
#   BEV_DECODE_F32=0   关掉 decode_range 的 float32 方向表副本。**默认开**：A/B 实测（te-/tt- 134 帧）
#                      逐类 IoU 与 fp64 完全相同（Δ=0.0000），微观基准 3.90 -> 3.12 ms/帧。
DECODE_F32 = os.environ.get("BEV_DECODE_F32", "1") not in ("", "0", "false", "False")
#   BEV_PILLAR_SORT=quick pillarize 用非稳定排序（实测 9.8 -> 4.0 ms/帧，精度代价见表）
#   BEV_CUDNN_BENCH=1  torch.backends.cudnn.benchmark（默认 0）
PROFILE = os.environ.get("BEV_PROFILE", "") not in ("", "0", "false", "False")
FP16 = os.environ.get("BEV_FP16", "").strip().lower()
AZ_DOWN = int(os.environ.get("BEV_AZ", "0") or 0)
if os.environ.get("BEV_THREADS"):
    torch.set_num_threads(int(os.environ["BEV_THREADS"]))
OCC_FAST = os.environ.get("BEV_OCC_FAST", "1") not in ("", "0", "false", "False")
PILLAR_PTS = int(os.environ.get("BEV_PILLAR_PTS", "0") or 0) or 32
PILLAR_MINPTS = int(os.environ.get("BEV_PILLAR_MINPTS", "0") or 0) or 1
CUDNN_BENCH = os.environ.get("BEV_CUDNN_BENCH", "") not in ("", "0", "false", "False")
PILLAR_SORT = os.environ.get("BEV_PILLAR_SORT", "stable").strip().lower()
PILLAR_SORT = "stable" if PILLAR_SORT not in ("stable", "quicksort") else PILLAR_SORT
#   BEV_GPU_PREP=1     **整条预处理搬 GPU**：range/passage 一次性 H2D，之后 decode → pillarize →
#                      占据证据 → 前向 → 结果全部留在显存，最后一次 D2H 回读 128 KB。
#                      与 CPU 版逐元素等价由 optimize-gpu.py 在真实帧上断言
#                      （decode 逐位相同、pillar coords/mask/P 相同、feats max|Δ|=0、占据逐格相同）。
GPU_PREP = os.environ.get("BEV_GPU_PREP", "1") not in ("", "0", "false", "False")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


ck = torch.load(CKPT, map_location=DEV, weights_only=False)
lidar = ck["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
tab = direction_table(lidar)
AZ_SRC = az                                  # 面板/分片里的原始方位数
if AZ_DOWN and AZ_DOWN < az and az % AZ_DOWN == 0:
    step_az = az // AZ_DOWN
    tab = np.ascontiguousarray(tab[:, ::step_az])     # 与 range 图同列抽样，方向表必须一起抽
    az = AZ_DOWN
    print(f"BEV_AZ={AZ_DOWN}：方位降采样 {AZ_SRC}->{az}（每 {step_az} 列取 1）", flush=True)
CLASSES = list(ck.get("classes") or CLS_NAMES)
if CLASSES != CLS_NAMES:
    print(f"警告：checkpoint 的类别表 ({len(CLASSES)} 类) 与代码的 {len(CLS_NAMES)} 类不一致：{CLASSES}\n"
          f"      /health 会按 ckpt 实际类别返回；面板侧的颜色表要对得上这个数。", flush=True)
HAS_CAM = "camera" in ck and any(k.startswith("cam_bb.") for k in ck["state"])
NPARAM = 0

if HAS_CAM:                                        # 融合 ckpt：相机分支 + 雷达分支
    tf = load_module(os.path.join(HERE, "train-fusion.py"), "trainfusion")
    fr_meta = ck.get("frustum", {"nd": 32, "stride": 8, "dmin": 1.0, "dmax": 60.0})
    nd, stride = int(fr_meta["nd"]), int(fr_meta["stride"])
    fidx, fok, depths, f, cx, cy, Hp, Wp = tf.build_frustum(ck["camera"], nd=nd, stride=stride)
    nocc = len(OCC_NAMES) if any(k.endswith("occ_head.weight") for k in ck["state"]) else 0
    model = tf.FusionNet(len(CLASSES), nd=nd, stride=stride, nocc=nocc).to(DEV).eval()
    model.frustum_idx = fidx.to(DEV)
    model.frustum_ok = fok.to(DEV, torch.float32)   # 与 train-fusion 同一份掩码（栅格外视锥点不进 BEV）
    model.load_state_dict(ck["state"])
    CAM_W, CAM_H = int(ck["camera"]["w"]), int(ck["camera"]["h"])
    IMG_MEAN, IMG_STD = tf.IMG_MEAN, tf.IMG_STD
else:                                              # 纯雷达 ckpt（含旧 6 类 ckpt：nocc 自动为 0）
    model = make_bevnet(ck["state"], ncls=len(CLASSES)).to(DEV).eval()
    model.load_state_dict(ck["state"])
    CAM_W = CAM_H = 0
NPARAM = sum(p.numel() for p in model.parameters())
OCC_HEAD = model.occ_head is not None             # 融合 ckpt 时指融合占据头；lidar 模式用雷达分支的
if FP16 == "half":
    model = model.half()                          # 整模型半精度（BN 走 running stats，eval 下安全）
LOCK = threading.Lock()

# ---- 前融合路线：在线 BEV 只跑融合模型，输入必须是同一拍的相机 + 雷达 ----
# 纯雷达 ckpt 默认**不做 BEV 推理**（/health、/light 照常；灯色是另一个模型）。A/B 对照要显式放行。
# 融合 ckpt 收到不带相机图的帧时拒收（422），不再像以前那样悄悄改走冻结的雷达分支（mode="lidar"）。
ALLOW_LIDAR_ONLY = os.environ.get("BEV_ALLOW_LIDAR_ONLY", "") not in ("", "0", "false", "False")
BEV_DISABLED = None if (HAS_CAM or ALLOW_LIDAR_ONLY) else (
    f"{CKPT} 是纯雷达 checkpoint：在线 BEV 只走前融合（需要带相机分支的 ckpt）；A/B 对照请设 BEV_ALLOW_LIDAR_ONLY=1")
if BEV_DISABLED:
    print("警告：" + BEV_DISABLED, flush=True)
# 同拍核对：/push 同时带 ?t=（雷达扫描时刻）与 ?ct=（相机时刻）时，两者之差大于此值（毫秒）就拒收。
# 面板按"雷达触发相机"同一拍采样，两者应完全相等，所以默认 0。
MAX_SKEW_MS = float(os.environ.get("BEV_MAX_SKEW_MS", "0"))


def frame_rejection(cam: bytes, q: dict):
    """前融合输入核对。返回 (HTTP 码, 计数键, 原因) 或 None（可以推理）。"""
    if BEV_DISABLED:
        return 503, "bev_disabled", BEV_DISABLED
    if HAS_CAM and not cam:
        return 422, "no_camera", "前融合：这一帧没有同拍相机图（服务端不做纯雷达兜底）"
    if HAS_CAM and "t" in q and "ct" in q:
        try:
            skew = abs(float(q["t"][0]) - float(q["ct"][0]))
        except ValueError:
            return 400, "bad_ct", "bad t/ct"
        if skew > MAX_SKEW_MS:
            return 422, "skew", f"相机与雷达不同拍：相差 {skew:.0f} ms > BEV_MAX_SKEW_MS={MAX_SKEW_MS:g}"
    return None

# ---- 灯色分类器（可选模块：文件不在就关掉这条能力，绝不让整个服务起不来）----
# 它是**独立于 BEV 网络**的小模型：/bev2 与类别表完全不受影响，面板按需调 /light。
LIGHT_CKPT = os.environ.get("LIGHT_CKPT", "model/light_head_kenney.pt")   # validated Kenney head crops; legacy override remains explicit
try:
    import light_common as LC
    # 【灯色模型放 CPU，不占 GPU】它是 3.2 万参数 / 32x32 输入的小网，CPU 上 <1ms。
    # 放 GPU 会和 BEV 推理抢同一条 CUDA 流：实测灯色请求平时 1ms，和 /bev2 抢的时候飙到
    # 728 / 3592 / 2212 / 946 / **24982** ms —— 面板侧一个请求挂 25 秒，再配上"单飞标志没有
    # 看门狗"，表现就是灯色永久冻结（用户报的"只显示第一次看到的灯"）。
    light_net, _light_ck = LC.load_light(LIGHT_CKPT, "cpu")
    LIGHT_LABELS = list(LC.LIGHT_LABELS)
    LIGHT_PARAMS = sum(p.numel() for p in light_net.parameters())
    HAS_LIGHT = True
except Exception as _e:                       # 文件缺失/结构不符都不该拖垮服务
    light_net = None; LIGHT_LABELS = []; LIGHT_PARAMS = 0
    HAS_LIGHT = False; LIGHT_ERR = str(_e)[:160]
    print(f"警告：灯色模型未加载（{LIGHT_CKPT}）：{LIGHT_ERR}", flush=True)


CAM_RESIZED = 0                  # load_cam_bytes 在 LOCK 内调用，计数不另加锁


def load_cam_bytes(buf: bytes):
    """JPEG 字节 -> [3,H,W] 归一化 float32，缩放/均值方差与 train-fusion.load_cam 同一套。"""
    import io
    from PIL import Image
    global CAM_RESIZED
    im = Image.open(io.BytesIO(buf)).convert("RGB")
    if im.size != (CAM_W, CAM_H):
        # 训练用的是原生 CAM_W x CAM_H 抓图；这里缩放说明客户端没按 ckpt 相机参数采样（训练/推理偏斜），计数可审计
        CAM_RESIZED += 1
        im = im.resize((CAM_W, CAM_H), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return ((a - IMG_MEAN) / IMG_STD).transpose(2, 0, 1)


def split_body(body: bytes, query: dict):
    """把请求体拆成 (range, passage_or_None, camera)。

    新协议（面板侧不用再算 passage —— 那 92~114 ms 是主线程定时器里的一次性长任务）：
      POST /bev2?pas=0  或  /push?pas=0
        body = range(262144) + [可选 相机 JPEG]   -> 服务端用 GPU 自己算 passage
    旧协议（一字不改）：
        body = range(262144) + passage(65536) + [可选 相机 JPEG]  -> 用客户端发来的 passage
    不带 ?pas 时按长度自动判定：剩余 ≥65536 就当旧布局，否则当"只有相机图 / 什么都没有"。
    """
    rest = len(body) - RANGE_BYTES
    pas_flag = (query.get("pas") or [None])[0]
    if pas_flag in ("0", "false", "False", "no"):
        return body[:RANGE_BYTES], None, body[RANGE_BYTES:]
    if rest >= PAS_BYTES:
        return (body[:RANGE_BYTES], body[RANGE_BYTES:RANGE_BYTES + PAS_BYTES],
                body[RANGE_BYTES + PAS_BYTES:])
    return body[:RANGE_BYTES], None, body[RANGE_BYTES:]


def passage_from_range_bytes(range_bytes: bytes, device):
    """服务端自己算 passage：GPU 版 passage_torch 与 sensors.js 的 encodePassage **逐格相同**
    （check-passage.py 对拍：393216 格、差异 0）。device 可以给 'cpu'（同一条代码路径）。"""
    rng_t = torch.frombuffer(range_bytes, dtype=torch.uint16)
    if AZ_DOWN and az != AZ_SRC:
        rng_t = rng_t.reshape(nch, AZ_SRC)[:, ::AZ_SRC // az].contiguous()
    else:
        rng_t = rng_t.reshape(nch, az).contiguous()
    return passage_torch(rng_t.to(device), lidar)


def resolve_passage(passage_bytes, range_bytes, device):
    """返回 (passage uint8 [N,N] 的 torch 张量, 来源标记)。客户端发了就用客户端的（旧口径不变）。"""
    if passage_bytes is not None and len(passage_bytes) >= PAS_BYTES:
        t = torch.frombuffer(passage_bytes, dtype=torch.uint8).reshape(N, N)
        return t.to(device), "client"
    return passage_from_range_bytes(range_bytes, device), "server"


@torch.inference_mode()          # 比 no_grad 再省一点（不做版本计数），且语义上更准确：服务只推理
def infer(range_bytes: bytes, passage_bytes=None, cam_bytes: bytes = b""):
    """返回 (语义 256x256 uint8, 占据 256x256 uint8)。/bev 与 /bev2 共用这一条路径。

    passage_bytes=None 表示客户端没发通过图，服务端自己算（GPU，与 JS 逐格相同）。

    融合 ckpt 只有在**请求里真的带了相机图**时才走融合（mode=front）；没带相机图就走冻结的
    雷达分支（mode=lidar）—— 不拿一张假图去喂相机分支，那会让零初始化的残差头在分布外乱修。
    纯雷达 ckpt 走 BEVNet 本身。三条路的预处理（距离图像/pillar/pas）完全一样。

    耗时拆分（BEV_PROFILE=1 时打印）故意写得很细：面板侧的"白模滞后"根因就在这几个数上，
    不能只报一个总时间。BEV_GPU_PREP=1 时走 GPU 路径（一次 H2D、一次 D2H），下面的计时口径不变。"""
    t = {}
    t0 = time.perf_counter()
    if GPU_PREP and DEV == "cuda":
        sem, occ, used_cam, h2d, d2h, ntr, src = _infer_gpu(range_bytes, passage_bytes, cam_bytes)
        t6 = time.perf_counter()
        if PROFILE:
            tt = dict(gpu_total=round((t6 - t0) * 1e3, 1), h2d_kb=round(h2d / 1024.0, 1),
                      d2h_kb=round(d2h / 1024.0, 1), transfers=ntr, pas=src)
            print("  PROF " + " ".join(f"{k}={v}" for k, v in tt.items()), flush=True)
        return sem, occ, used_cam
    if AZ_DOWN and az != AZ_SRC:                      # 与服务端方向表同列抽样
        rng = np.frombuffer(range_bytes, dtype=np.uint16).reshape(nch, AZ_SRC)[:, ::AZ_SRC // az]
        rng = np.ascontiguousarray(rng)
    else:
        rng = np.frombuffer(range_bytes, dtype=np.uint16).reshape(nch, az)
    t1 = time.perf_counter()
    pts = decode_range(rng, tab, lidar, f32=DECODE_F32)
    t2 = time.perf_counter()
    c, f, m = pillarize(pts, max_pts=PILLAR_PTS, min_pts=PILLAR_MINPTS, sort=PILLAR_SORT)
    t3 = time.perf_counter()
    pas_t, pas_src = resolve_passage(passage_bytes, range_bytes, "cpu")
    pas_np = pas_t.numpy()
    pas = (pas_t.to(torch.float32) / 8.0)[None, None].to(DEV)
    cdev = [c.to(DEV)]; fdev = [f.to(DEV)]; mdev = [m.to(DEV)]
    CPU_H2D = c.numel() * 8 + f.numel() * 4 + m.numel() + pas.numel() * 4   # 老路径每帧搬多少字节（见报告）
    if FP16 == "half":                                # 权重是 half，输入必须跟着转
        fdev = [x.half() for x in fdev]
        pas = pas.half()
    used_cam = bool(HAS_CAM and len(cam_bytes) > 0)
    t4 = time.perf_counter()
    with LOCK:
        if used_cam:
            img = torch.from_numpy(load_cam_bytes(cam_bytes))[None].to(DEV)
            if FP16 == "half":
                img = img.half()
            if FP16 == "autocast":
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(img, cdev, fdev, mdev, pas, mode="front")
            else:
                out = model(img, cdev, fdev, mdev, pas, mode="front")
        elif HAS_CAM:
            # 前融合：不拿冻结的雷达分支兜底（HTTP 层的 frame_rejection 已拒收；这里是第二道防线）
            raise ValueError("前融合 ckpt 收到不带相机图的帧")
        else:
            out = model(cdev, fdev, mdev, pas)
    if DEV == "cuda":
        torch.cuda.synchronize()                      # 前向是异步的：不同步会把时间算到别处去
    t5 = time.perf_counter()
    sem = out[0].argmax(1)[0].to(torch.uint8).cpu().numpy()
    occ_logits = out[4] if HAS_CAM else out[1]
    # 只在可观测域输出类别：没观测到的地方强制 0（unknown），不让模型在无证据区"编"
    sem[pas_np <= 0] = 0
    if occ_logits is not None and not OCC_GEOMETRY:
        occ_pred = occ_logits.argmax(1)[0].to(torch.uint8).cpu().numpy() + OCC_FREE
    else:
        occ_pred = None
    t5b = time.perf_counter()
    # 占据：几何 unknown 门控 + 网络 2 类判定（与训练指标同一口径）。
    # 旧 ckpt 没有占据头 -> 直接回几何占据（启动日志与 /health 都会说明）。
    # BEV_OCC_FAST（默认开）：门控只需要"有没有证据"，用 occupancy_evidence 就够 ——
    # 它与 `occupancy_from_range(...) > 0` 逐格相同（optimize-ab.py --verify-gate 断言），
    # 但省掉了每格回波高度极值的那次 argsort。OCC_GEOMETRY 模式要整张 3 态图，不能走快捷路。
    if occ_pred is None or OCC_GEOMETRY:
        geo = occupancy_from_range(rng, tab, lidar)
        occ = geo if occ_pred is None else np.where(geo > OCC_UNKNOWN, occ_pred,
                                                    np.uint8(OCC_UNKNOWN)).astype(np.uint8)
    elif OCC_FAST:
        ev = occupancy_evidence(rng, tab, lidar)
        occ = np.where(ev, occ_pred, np.uint8(OCC_UNKNOWN)).astype(np.uint8)
    else:
        geo = occupancy_from_range(rng, tab, lidar)
        occ = np.where(geo > OCC_UNKNOWN, occ_pred, np.uint8(OCC_UNKNOWN)).astype(np.uint8)
    t6 = time.perf_counter()
    if PROFILE:
        t = dict(decode=round((t2 - t1) * 1e3, 1), pillar=round((t3 - t2) * 1e3, 1),
                 prep=round((t4 - t3) * 1e3, 1), forward=round((t5 - t4) * 1e3, 1),
                 post=round((t5b - t5) * 1e3, 1), occ_gate=round((t6 - t5b) * 1e3, 1),
                 total=round((t6 - t0) * 1e3, 1),
                 h2d_kb=round(CPU_H2D / 1024.0, 1), d2h_kb=round(2 * N * N / 1024.0, 1))
        print("  PROF " + " ".join(f"{k}={v}" for k, v in t.items()), flush=True)
    return sem, occ, used_cam


def _infer_gpu(range_bytes, passage_bytes, cam_bytes):
    """GPU 路径：**一次 H2D**（range + passage/passage 由服务端算 [+相机]），decode/pillar/占据/前向
    全在显存里，**一次 D2H**（语义+占据各 64 KB 打包回读）。
    返回 (sem, occ, used_cam, h2d_bytes, d2h_bytes, transfers, pas_source)。

    为什么要这么改：老的 CPU 路径每帧要把 pillar 特征（P×32×7 float32 ≈ 20~27 MB）从主机搬到显存，
    H2D 本身就是大头；而且 CPU 预处理占了 74% 的时间。
    passage 也不再用客户端发来的那份 —— 那在浏览器主线程上要 92~114 ms（面板 rAF p99 149.8 ms 的根因）。
    """
    global _TAB64_T
    if _TAB64_T is None:
        _TAB64_T = torch.from_numpy(np.ascontiguousarray(tab)).to(DEV)
    h2d = 0
    rng_t = torch.frombuffer(range_bytes, dtype=torch.uint16)
    if AZ_DOWN and az != AZ_SRC:                      # 与服务端方向表同列抽样
        rng_t = rng_t.reshape(nch, AZ_SRC)[:, ::AZ_SRC // az].contiguous()
    else:
        rng_t = rng_t.reshape(nch, az).contiguous()
    rng_t = rng_t.to(DEV); h2d += rng_t.numel() * 2
    with LOCK:
        if passage_bytes is not None and len(passage_bytes) >= PAS_BYTES:
            pas_t = torch.frombuffer(passage_bytes, dtype=torch.uint8).reshape(N, N).to(DEV)
            h2d += pas_t.numel(); pas_src = "client"
        else:
            # 服务端自己算，**直接用已经上传到显存的 rng_t**：别再 frombuffer 上传第二遍 ——
            # 第一版就是那么写的，等于每帧多搬 256 KB 外加重算一次 reshape/contiguous。
            pas_t = passage_torch(rng_t, lidar); pas_src = "server"
        pas_u8 = pas_t
        pas = (pas_u8.to(torch.float32) / 8.0)[None, None]
        pts = decode_range_torch(rng_t, _TAB64_T, lidar, f32=DECODE_F32)
        c, f, m = pillarize_torch(pts, max_pts=PILLAR_PTS, min_pts=PILLAR_MINPTS)
        cdev, fdev, mdev = [c], [f], [m]
        if FP16 == "half":
            fdev = [x.half() for x in fdev]; pas = pas.half()
        used_cam = bool(HAS_CAM and len(cam_bytes) > 0)
        if used_cam:
            img = torch.from_numpy(load_cam_bytes(cam_bytes))[None].to(DEV)
            h2d += img.numel() * 4
            if FP16 == "half":
                img = img.half()
            if FP16 == "autocast":
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(img, cdev, fdev, mdev, pas, mode="front")
            else:
                out = model(img, cdev, fdev, mdev, pas, mode="front")
        elif HAS_CAM:
            # 前融合：不拿冻结的雷达分支兜底（HTTP 层的 frame_rejection 已拒收；这里是第二道防线）
            raise ValueError("前融合 ckpt 收到不带相机图的帧")
        else:
            out = model(cdev, fdev, mdev, pas)
        torch.cuda.synchronize()
        sem = out[0].argmax(1)[0].to(torch.uint8)
        occ_logits = out[4] if HAS_CAM else out[1]
        zero8 = torch.zeros((), dtype=torch.uint8, device=DEV)
        # 可观测域门控：沿用旧做法（pas<=0 的格强制 masked）
        sem = torch.where(pas_u8 > 0, sem, zero8)
        if occ_logits is None or OCC_GEOMETRY:
            if occ_logits is None:
                occ = occupancy_from_range(rng_t.cpu().numpy(), tab, lidar)   # 旧 ckpt：回几何占据
                occ = torch.from_numpy(occ).to(DEV)
            else:
                geo = torch.from_numpy(occupancy_from_range(rng_t.cpu().numpy(), tab, lidar)).to(DEV)
                occ = torch.where(geo > OCC_UNKNOWN, occ_logits.argmax(1)[0].to(torch.uint8) + OCC_FREE, zero8)
        elif OCC_FAST:
            ev = occupancy_evidence_torch(rng_t, _TAB64_T, lidar)
            occ = torch.where(ev, occ_logits.argmax(1)[0].to(torch.uint8) + OCC_FREE, zero8)
        else:
            geo = torch.from_numpy(occupancy_from_range(rng_t.cpu().numpy(), tab, lidar)).to(DEV)
            occ = torch.where(geo > OCC_UNKNOWN, occ_logits.argmax(1)[0].to(torch.uint8) + OCC_FREE, zero8)
        both = torch.stack([sem, occ]).cpu().numpy()      # 唯一一次 D2H：128 KB
    return both[0], both[1], used_cam, h2d, both.nbytes, 1, pas_src


_TAB64_T = None


class Stream:
    """流式第一阶段：最新帧槽（容量 1）+ 最新结果。

    为什么是"槽"而不是"队列"：面板要的是**最新**的 BEV，不是按顺序处理完所有历史帧。
    排队的后果是延迟随时间线性增长（越跑越落后），而丢帧的后果只是刷新率下降 ——
    这正是这一阶段要的取舍（drop-stale）。槽里永远最多一帧，内存恒定。
    """
    def __init__(self):
        self.cv = threading.Condition()
        self.slot = None            # (range_bytes, passage_bytes, cam_bytes, t_ms)
        self.latest = None          # (seq, t_ms, sem_bytes, occ_bytes)
        self.seq = 0
        self.dropped = 0
        self.clients = 0            # 正在被服务的 /latest 轮询者数量（瞬时值）
        self.last_infer_ms = 0.0
        self.last_t_ms = 0
        self.last_err = None
        self.rejected = {}          # 前融合拒收计数 {原因: 次数}（frame_rejection）；/health 原样报出
        self.fused = 0              # 真正走了 mode="front" 的推理次数

    def push(self, frame):
        with self.cv:
            if self.slot is not None:
                self.dropped += 1           # 覆盖 = 丢帧，绝不排队
            self.slot = frame
            self.cv.notify()

    def take(self, not_before=0.0):
        with self.cv:
            # Wait before taking the slot: arrivals during the cooldown replace old frames.
            # Taking first and sleeping afterwards would infer a stale frame on purpose.
            while True:
                delay = not_before - time.perf_counter()
                if self.slot is not None and delay <= 0:
                    break
                self.cv.wait(timeout=delay if self.slot is not None and delay > 0 else None)
            f, self.slot = self.slot, None
            return f

    def publish(self, seq, t_ms, sem, occ, ms):
        with self.cv:
            self.latest = (seq, t_ms, sem.tobytes(), occ.tobytes())
            self.last_infer_ms = ms
            self.last_t_ms = t_ms
            self.cv.notify_all()

    def snapshot(self, since):
        """返回 (header_or_None, sem, occ)。since 之后没有新结果 -> None（HTTP 204）。"""
        with self.cv:
            if self.latest is None or self.latest[0] <= since:
                return None
            seq, t_ms, sem, occ = self.latest
            return (seq, t_ms), sem, occ


STREAM = Stream()


def stream_loop():
    """常驻推理线程：等到有新帧 -> 取走（清空槽）-> 推理 -> 发布结果。
    异常绝不能让循环退出（否则服务看着还活着但再也不出结果），捕获后记进 lastErr 继续。"""
    print("流式循环已就绪：POST /push 提交最新帧，GET /latest?since=<seq> 取结果", flush=True)
    next_start = 0.0
    while True:
        try:
            rg, ps, cam, t_ms = STREAM.take(next_start)
            t0 = time.perf_counter()
            next_start = t0 + 1.0 / MAX_HZ if MAX_HZ else 0.0
            sem, occ, used_cam = infer(rg, ps, cam)
            if used_cam:
                with STREAM.cv:
                    STREAM.fused += 1
            ms = (time.perf_counter() - t0) * 1e3
            with STREAM.cv:
                STREAM.seq += 1
                seq = STREAM.seq
            STREAM.publish(seq, t_ms, sem, occ, ms)
        except Exception as e:
            import traceback; traceback.print_exc()
            with STREAM.cv:
                STREAM.last_err = f"{type(e).__name__}: {e}"
            time.sleep(0.05)


# 跨源只放行本机开发页面（vite :5173）；不带 Origin 的本地脚本照常可用。
# 原来回 ACAO: * 且不看 Origin：浏览器里打开的**任何网页**都能往 /push 注入帧（Blob 体是"简单请求"，
# 不触发预检）、读走 /latest 的感知结果。换了主机名/端口时用 BEV_ALLOWED_ORIGINS 显式加上。
ALLOWED_ORIGINS = {o for o in os.environ.get(
    "BEV_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o}
# 请求体上限：range 256KB + passage 64KB + 相机 JPEG，8MB 绰绰有余。原来按 Content-Length 原样读，
# 一个伪造的超大/负数长度就能吃光内存或卡住线程。
MAX_BODY = int(os.environ.get("BEV_MAX_BODY", str(8 << 20)))


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _origin_ok(self):
        o = self.headers.get("Origin")
        return o is None or o in ALLOWED_ORIGINS
    def _send(self, code, body: bytes, ctype="application/octet-stream"):
        # 客户端（浏览器）在响应写完前断开是常态（刷新页面、切走、fetch 被中止）。
        # socketserver 会把它当成"处理请求时发生异常"打一整段回溯，把日志刷满 —— 这里直接吞掉。
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            o = self.headers.get("Origin")
            if o in ALLOWED_ORIGINS:
                self.send_header("Access-Control-Allow-Origin", o)
                self.send_header("Access-Control-Allow-Headers", "*")
                self.send_header("Vary", "Origin")
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            self.close_connection = True
    def _read_body(self):
        """按 Content-Length 读请求体；越界/非法时已回 4xx，返回 None。"""
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            self.close_connection = True      # 没读走的请求体不能留在连接上被当成下一个请求
            self._send(413 if n > MAX_BODY else 400, f"bad Content-Length (max {MAX_BODY})".encode())
            return None
        return self.rfile.read(n)
    def _reject_frame(self, cam, q):
        """前融合输入不合格时回 4xx/503、计数并返回 True（见 frame_rejection）。"""
        rej = frame_rejection(cam, q)
        if rej is None:
            return False
        code, key, why = rej
        with STREAM.cv:
            STREAM.rejected[key] = STREAM.rejected.get(key, 0) + 1
        self._send(code, why.encode())
        return True
    def do_OPTIONS(self): self._send(204, b"")
    def do_GET(self):
        path = self.path.split("?")[0]
        if path.startswith("/health"):
            with STREAM.cv:
                stream = dict(seq=STREAM.seq, dropped=STREAM.dropped,
                              lastInferMs=round(STREAM.last_infer_ms, 1), clients=STREAM.clients,
                              lastTMs=STREAM.last_t_ms, lastErr=STREAM.last_err,
                              queued=1 if STREAM.slot is not None else 0, maxHz=MAX_HZ,
                              fused=STREAM.fused, rejected=dict(STREAM.rejected), camResized=CAM_RESIZED)
            body = {"ok": True, "ckpt": CKPT, "classes": CLASSES, "params": NPARAM,
                    "dev": DEV, "has_camera": bool(HAS_CAM), "stream": stream,
                    # 前融合：面板按 camera（ckpt 训练时的相机内外参）采同拍相机帧；bev_disabled 非空 = 不推帧
                    "camera": ck.get("camera") if HAS_CAM else None,
                    "bev_disabled": BEV_DISABLED, "max_skew_ms": MAX_SKEW_MS,
                    "light": ({"ckpt": LIGHT_CKPT, "labels": LIGHT_LABELS, "params": LIGHT_PARAMS,
                               "asset_mode": _light_ck.get("asset_mode", "legacy"), "crop": _light_ck.get("crop", 32)}
                              if HAS_LIGHT else {"err": LIGHT_ERR})}
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
        elif path.startswith("/latest"):
            q = parse_qs(urlparse(self.path).query)
            try:
                since = int(q.get("since", ["0"])[0])
            except ValueError:
                since = 0
            with STREAM.cv:
                STREAM.clients += 1
            try:
                snap = STREAM.snapshot(since)
                if snap is None:
                    self._send(204, b"")            # 没有新结果：客户端保持上一帧并外推
                else:
                    (seq, t_ms), sem, occ = snap
                    hdr = seq.to_bytes(4, "little") + (t_ms & 0xFFFFFFFF).to_bytes(4, "little")
                    self._send(200, hdr + sem + occ, "application/octet-stream")
            finally:
                with STREAM.cv:
                    STREAM.clients -= 1
        else:
            self._send(404, b"")
    def do_POST(self):
        path = self.path.split("?")[0]
        q = parse_qs(urlparse(self.path).query)
        if not self._origin_ok():
            print(f"  拒绝来自 {self.headers.get('Origin')} 的 POST {path}（不在 BEV_ALLOWED_ORIGINS）", flush=True)
            self.close_connection = True
            return self._send(403, b"origin not allowed")
        if path.startswith("/push"):                # 流式：只入槽，立即 202，不推理不等待
            body = self._read_body()
            if body is None:
                return
            if len(body) < RANGE_BYTES:             # 现在最小只要 range（passage 服务端自己算）
                return self._send(400, f"short body {len(body)} < {RANGE_BYTES}".encode())
            rg, pas, cam = split_body(body, q)
            if self._reject_frame(cam, q):
                return
            # ?t=<客户端扫描时刻，毫秒> 原样回显到 /latest 的 t_ms：与面板同一个时钟，龄期直接可算。
            # 原来回显的是"服务端收到的时刻"，面板拿它估时钟偏移时会把推理+排队时间吃进偏移里，
            # 龄期因此系统性偏小。不带 t 的旧客户端保持原行为；t 不是数字 -> 400，不静默替换。
            if "t" in q:
                try:
                    t_ms = int(float(q["t"][0]))
                except ValueError:
                    return self._send(400, b"bad t")
            else:
                t_ms = int(time.time() * 1000)
            STREAM.push((rg, pas, cam, t_ms))
            return self._send(202, b"")
        if path.startswith("/light"):               # 灯色：body = n 张 24x24 RGB，回 n*4 个 float32 概率
            if light_net is None:
                return self._send(503, f"灯色模型未加载: {LIGHT_ERR}".encode())
            body = self._read_body()
            if body is None:
                return
            try:
                k = max(1, int(q.get("n", ["1"])[0]))
                x = LC.crops_to_tensor(body, k)
                t0 = time.time()
                with LOCK:            # 与 /bev2 串行：CPU 推理也走 Python，别和 BEV 抢 GIL
                    p = LC.infer_lights(light_net, x, "cpu")
                out = p.astype("<f4").tobytes()
                print(f"  /light n={k} {len(body)}B -> {len(out)}B  {(time.time()-t0)*1000:.1f} ms", flush=True)
                return self._send(200, out, "application/octet-stream")
            except Exception as e:
                return self._send(400, str(e).encode())
        want_occ = path.startswith("/bev2")
        if not (want_occ or path.startswith("/bev")):
            return self._send(404, b"")
        body = self._read_body()
        if body is None:
            return
        if len(body) < RANGE_BYTES:
            return self._send(400, f"short body {len(body)} < {RANGE_BYTES}".encode())
        rg, pas, cam = split_body(body, q)          # 纯雷达 ckpt（A/B 放行时）相机字节直接忽略
        if self._reject_frame(cam, q):
            return
        t0 = time.time()
        try:
            sem, occ, used_cam = infer(rg, pas, cam)
        except Exception as e:
            import traceback; traceback.print_exc()
            try:
                return self._send(500, str(e).encode())
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                return
        out = sem.tobytes() + occ.tobytes() if want_occ else sem.tobytes()
        print(f"  {path} {len(body)}B(cam {len(cam)}B{'+融合' if used_cam else ''}) -> {len(out)}B"
              f"  {(time.time()-t0)*1000:.0f} ms", flush=True)
        self._send(200, out, "application/octet-stream")

if __name__ == "__main__":
    print(f"模型 {CKPT} 已载入 {DEV} | 参数 {NPARAM/1e6:.3f}M | 输入 {nch}x{az} 距离图像 | "
          f"类别 {len(CLASSES)} | 相机分支 {'有' if HAS_CAM else '无'}"
          f"{'（占据头缺失，占据回退为几何推导）' if not OCC_HEAD else ''}", flush=True)
    if OCC_GEOMETRY:
        print(f"BEV_OCC_GEOMETRY=1：占据直接回几何结果（阈值 {OCC_MIN_HEIGHT} m，不过网络）"
              f"—— 过渡开关，重训占据头后请关掉", flush=True)
    print(f"监听 127.0.0.1:{PORT} | 协议 /bev2 = 语义65536+占据65536，/bev = 语义65536", flush=True)
    print(f"passage：客户端可只发 range（?pas=0，或 body 里不带 passage 段）——服务端自己算，" 
          f"与 sensors.js 的 encodePassage 逐格相同（check-passage.py：393216 格差异 0，8.4 ms/帧）", flush=True)
    print(f"预处理：gpu_prep={'on' if GPU_PREP else 'off'}（gpu_prep=on 时每帧 H2D 320 KB / D2H 128 KB，中间不下车）", flush=True)
    print(f"推理开关：inference_mode=on | fp16={FP16 or 'off'} | az={az}/{AZ_SRC} | "
          f"threads={torch.get_num_threads()} | profile={'on' if PROFILE else 'off'}", flush=True)
    print(f"效率开关：occ_fast={'on' if OCC_FAST else 'off'}（门控只算证据，默认开、零精度代价） | "
          f"pillar_pts={PILLAR_PTS} | pillar_minpts={PILLAR_MINPTS} | pillar_sort={PILLAR_SORT} | "
          f"decode_f32={'on' if DECODE_F32 else 'off'} | cudnn_bench={'on' if CUDNN_BENCH else 'off'}"
          f"{' | OCC_GEOMETRY=1（占据回几何，occ_fast 不生效）' if OCC_GEOMETRY else ''}", flush=True)
    threading.Thread(target=stream_loop, daemon=True, name="bev-stream").start()
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()









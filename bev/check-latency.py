# check-latency.py — /bev2 推理耗时分布 + 时间去向 + 优化项的**精度代价**。
#
# 面板侧的"白模滞后于点云柱"能不能修，取决于三件事：单次推理多慢（p50/p95）、慢在哪一段、
# 提速方案的精度代价。这个脚本一次给出三组数字，同一批帧、同一套 GT，便于横向对比：
#   ① 端到端往返（客户端计时）；② 服务端总耗时与拆分（BEV_PROFILE=1 的 PROF 行）；
#   ③ 服务输出 vs 分片真值的逐类 IoU（可观测域 = passage>0，与面板 check-serve-v2.mjs 同口径）。
#
# 用法（自己起服务，逐项对比）：
#   python check-latency.py --ckpt model/bev10.pt --port 8801 --label baseline
#   python check-latency.py --ckpt model/bev10.pt --port 8802 --label fp16-autocast --env BEV_FP16=autocast
#   python check-latency.py --ckpt model/bev10.pt --port 8803 --label az512          --env BEV_AZ=512
#   python check-latency.py --ckpt model/bev10.pt --port 8804 --label threads4       --env BEV_THREADS=4
#   python check-latency.py --url http://127.0.0.1:8765 --label panel-live           # 打已在跑的服务
import argparse, json, os, statistics, subprocess, sys, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bev_common import CLS_NAMES, N, load_shard, list_shards

RANGE_BYTES, PAS_BYTES = 128 * 1024 * 2, N * N
HEAD_BYTES = RANGE_BYTES + PAS_BYTES


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def pick(dir_arg, want):
    """返回 [(shard, idx, mm), ...]：--dir 可以是分片、也可以是目录（自动发现已写完的分片）。
    前缀过滤走环境变量 BEV_LATENCY_PREFIX（optimize-ab.py 用它把帧池限制到 te-/tt- 等测试集）。"""
    if dir_arg and os.path.exists(os.path.join(HERE, dir_arg, "index.json")):
        cands = [dir_arg]
    else:
        cands = list_shards(os.path.join(HERE, dir_arg or "data/v4"))
    pref = os.environ.get("BEV_LATENCY_PREFIX", "").strip()
    if pref:
        cands = [d for d in cands if os.path.basename(d).startswith(tuple(p for p in pref.split(",") if p))]
    out = []
    for d in cands:
        idx, mm = load_shard(d)
        if idx.get("classes") == CLS_NAMES or os.environ.get("BEV_ANY_CLASSES"):
            out.append((d, idx, mm))
    if not out:
        raise SystemExit(f"没有可用分片（类别表需与代码一致）：{dir_arg} 前缀={pref!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/bev10.pt")
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--url", default="")
    ap.add_argument("--dir", default="data/v4/te-9401-city")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE，传给服务进程")
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--no-pas", action="store_true", help="只发 range（passage 由服务端算，?pas=0）")
    a = ap.parse_args()
    shards = pick(a.dir, a.frames)
    nch, az = shards[0][1]["lidar"]["channels"], shards[0][1]["lidar"]["azimuths"]
    url = a.url or f"http://127.0.0.1:{a.port}"
    proc = logf = log_path = None
    if not a.url:
        log_path = os.path.join(HERE, "_smoke", f"latency-{a.port}.log")
        env = dict(os.environ, BEV_CKPT=os.path.abspath(os.path.join(HERE, a.ckpt)),
                   BEV_PORT=str(a.port), BEV_PROFILE="1", PYTHONIOENCODING="utf-8")
        for kv in a.env:
            k, _, v = kv.partition("="); env[k] = v
        logf = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "bev-serve.py"], cwd=HERE, env=env,
                                stdout=logf, stderr=subprocess.STDOUT)
        for _ in range(180):
            try:
                h = json.loads(urllib.request.urlopen(url + "/health", timeout=5).read()); break
            except Exception:
                if proc.poll() is not None:
                    raise SystemExit("服务起不来：" + open(log_path, encoding="utf-8", errors="replace").read()[-600:])
                time.sleep(1)
        else:
            raise SystemExit("服务 180s 未就绪")
        print(f"[{a.label or a.ckpt}] {json.dumps(h, ensure_ascii=False)}")
    # 帧列表：按分片顺序拼，不足 a.frames 就循环（延迟测量与帧内容无关，IoU 用到的帧集合固定）
    body_cache = []
    pool = []
    for d, idx, mm in shards:
        for m in idx["frames"]:
            off = m["off"]
            # 每帧字节布局 = range(262144) + label(65536) + passage(65536)（见 bev_common.load_labels）
            lab_off = off + RANGE_BYTES
            pas_off = lab_off + PAS_BYTES
            pool.append((mm[off:off + RANGE_BYTES].tobytes(),
                         mm[pas_off:pas_off + PAS_BYTES].tobytes(),      # 请求体里是 passage
                         mm[lab_off:lab_off + PAS_BYTES].tobytes()))    # GT 标签只用于算 IoU
            if len(pool) >= a.frames:
                break
        if len(pool) >= a.frames:
            break
    uniq = list(pool)
    while len(pool) < a.frames:
        pool.append(uniq[len(pool) % len(uniq)])
    body_cache = pool
    print(f"帧池 {len(uniq)} 帧（来自 {len(shards)} 个分片），压测 {len(body_cache)} 次"
          + ("（循环使用）" if len(body_cache) > len(uniq) else ""))

    def post(u, body):
        req = urllib.request.Request(u, data=body,
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            return r.read()

    url2 = url + ("/bev2?pas=0" if a.no_pas else "/bev2")

    def body_of(t):
        return t[0] if a.no_pas else (t[0] + t[1])

    for i in range(min(a.warmup, len(body_cache))):                     # 预热：第一次调用含 cudnn 选算法等
        post(url2, body_of(body_cache[i]))
    rtt, inter = [], np.zeros((len(CLS_NAMES),), np.int64)
    union = np.zeros((len(CLS_NAMES),), np.int64)
    gt_cnt = np.zeros((len(CLS_NAMES),), np.int64)
    per_frame = []
    t_all = time.perf_counter()
    for i, (rg, ps, lb) in enumerate(body_cache):
        t0 = time.perf_counter()
        out = post(url2, rg if a.no_pas else rg + ps)
        rtt.append((time.perf_counter() - t0) * 1e3)
        sem = np.frombuffer(out[:N * N], dtype=np.uint8).reshape(N, N)
        pas = np.frombuffer(ps, dtype=np.uint8).reshape(N, N)
        gt = np.frombuffer(lb, dtype=np.uint8).reshape(N, N)
        obs = pas > 0
        f_i = f_u = 0
        for c in range(1, len(CLS_NAMES)):
            p, g = (sem == c) & obs, (gt == c)
            i_ = int((p & g).sum()); u_ = int((p | g).sum())
            inter[c] += i_; union[c] += u_; gt_cnt[c] += int(g.sum())
            f_i += i_; f_u += u_
        per_frame.append((100 * f_i / max(1, f_u), int((sem == 0).sum())))
    elapsed = time.perf_counter() - t_all
    ious = {CLS_NAMES[c]: round(inter[c] / max(1, union[c]), 4) for c in range(1, len(CLS_NAMES))}
    miou = sum(ious.values()) / len(ious)
    lane = {k: ious[k] for k in ("lane_dashed", "lane_solid") if k in ious}
    same_table = all(idx.get("classes") == CLS_NAMES for _, idx, _ in shards)
    print(f"\n=== {a.label or a.ckpt} | {len(shards)} 个分片 / {len(uniq)} 独立帧 / 压测 {len(body_cache)} 次 ===")
    print(f"端到端往返 ms: p50 {pct(rtt, .5):.0f} | p95 {pct(rtt, .95):.0f} | p99 {pct(rtt, .99):.0f} | "
          f"min {min(rtt):.0f} | max {max(rtt):.0f} | mean {statistics.mean(rtt):.0f}")
    print(f"串行吞吐 {len(body_cache)/elapsed:.2f} 帧/s（{len(body_cache)} 帧共 {elapsed:.1f}s，"
          f"同步协议：请求-响应逐帧串行）")
    if same_table:
        print(f"逐类 IoU（可观测域）: " + " ".join(f"{k} {v:.4f}" for k, v in ious.items()))
        print(f"mIoU({len(ious)} 类) {miou:.4f} | 两个车道线类 {lane} | masked 输出格数/帧 "
              f"{statistics.mean([x[1] for x in per_frame]):.0f}")
    else:
        print("逐类 IoU 跳过：分片类别表与代码的 10 类不一致（用 BEV_ANY_CLASSES=1 只量延迟时必然如此）")
        miou = None
    if logf:
        logf.flush(); time.sleep(0.3)
        txt = open(log_path, encoding="utf-8", errors="replace").read()
    elif os.environ.get("BEV_LOG"):
        txt = open(os.environ["BEV_LOG"], encoding="utf-8", errors="replace").read()
    else:
        txt = ""
    prof = {}
    for line in txt.splitlines():
        if "PROF" in line:
            for kv in line.split("PROF", 1)[1].split():
                k, _, v = kv.partition("=")
                try:                       # PROF 行里现在还有 pas=client/server 这类非数值字段
                    prof.setdefault(k, []).append(float(v))
                except ValueError:
                    pass
    if prof:
        # GPU 路径只有一行 `gpu_total=..`，CPU 路径是 decode/pillar/.../total；两者都要能汇总
        ktot = "total" if "total" in prof else ("gpu_total" if "gpu_total" in prof else None)
        tot = statistics.median(prof[ktot]) if ktot else float("nan")
        print(f"\n服务端耗时拆分（中位数，{len(prof[ktot]) if ktot else 0} 次；"
              f"服务端 total 中位 {tot:.0f} ms，p95 {pct(prof[ktot], .95) if ktot else float('nan'):.0f}）")
        for k in ["decode", "pillar", "prep", "forward", "post", "occ_gate", "h2d_kb", "d2h_kb", "transfers"]:
            if k in prof:
                med = statistics.median(prof[k])
                unit = "" if k in ("h2d_kb", "d2h_kb", "transfers") else " ms"
                tail = "" if k in ("h2d_kb", "d2h_kb", "transfers") else f"  {100*med/tot:5.1f}%"
                print(f"  {k:<9} {med:8.1f}{unit}{tail}")
        print(f"  （端到端 - 服务端 = HTTP/本地回环开销 "
              f"{statistics.mean(rtt) - tot:.0f} ms/次）")
    else:
        print("\n（没有 PROF 行：服务不是本脚本起的，或没有设 BEV_PROFILE=1；"
              "打已在跑的服务时可在服务端日志里找 'PROF' 行）")
    if proc:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()
        logf.close()
    res = dict(label=a.label, frames=len(body_cache), rtt_p50=pct(rtt, .5), rtt_p95=pct(rtt, .95),
               server_total_p50=(statistics.median(prof[ktot]) if (prof and ktot) else None),
               breakdown={k: statistics.median(v) for k, v in prof.items() if v},
               miou=(round(miou, 4) if miou is not None else None),
               iou=(ious if miou is not None else None))
    out_json = os.path.join(HERE, "_smoke", f"latency-{a.label or a.port}.json")
    json.dump(res, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("结果已存", out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())








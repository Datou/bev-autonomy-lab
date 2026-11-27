# bev_common.py — 训练与推理共用的预处理 + 模型定义（唯一真源）。
# 训练脚本和本地推理服务都必须 import 这里的实现：方向表顺序、pillar 化、特征构造、
# 网络结构只要有一处不一致，app 里的表现就会莫名其妙，而训练阶段完全看不出来。
import json, os, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

G, N, HALF = 0.25, 256, 32.0
# 类别表（10 类）。`classes.json` 是训练、评测与服务共用的唯一真源，
# 下面的 verify_class_table() 在 import 时自动比对，不一致就抛异常。
# 历史教训：类别表分散维护时，训练照跑、loss 照降，但标签含义已经错位，结果会静默失效。
# 第 10 类这次把 lane_line 按**路权**拆开（用户拍板："虚线可以跨越，实线不可以"）：
#   lane_dashed(5) = 可跨越的虚线（laneLines 的 kind="divider"）
#   lane_solid(6)  = 不可跨越的实线（kind="edge" / "median"）
# 依据是渲染网格本身（scene.js 里 divider 画成一段段短块、edge/median 画成连续长条），
# 是几何真值；合并成一类会把"能不能压过去"这条规划必需的信息抹掉。
# 旧的 9 类/6 类分片与新表**不兼容**（5 号位的含义变了），train-*.py 会在加载时直接报错。
CLS_NAMES = ["masked", "free", "vehicle", "motorcycle", "pedestrian",
             "lane_dashed", "lane_solid", "traffic_light", "structure", "vegetation"]
# 占据头只有 2 类：free / occupied；unknown(0) 不是网络的输出，而是"没有激光证据"这个状态，
# 由 occupancy_from_range() 的几何结果门控得到（见 occupancy_from_range / BEVNet 的注释）。
OCC_NAMES = ["free", "occupied"]
OCC_UNKNOWN, OCC_FREE, OCC_OCCUPIED = 0, 1, 2


class ClassTableDrift(RuntimeError):
    """sensors.js 与 bev_common.CLS_NAMES 的类别表不一致。"""


def class_table_path():
    """类别表路径，默认使用本目录中的 classes.json。"""
    p = os.environ.get("BEV_CLASS_TABLE")
    if p:
        return os.path.abspath(p)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "classes.json")


_JS_ARR_RE = re.compile(r"(?:export\s+)?const\s+CLASS_NAME\s*=\s*\[(.*?)\]", re.S)
_JS_STR_RE = re.compile(r"""["']([^"']*)["']""")


def parse_js_class_names(text):
    """从 sensors.js 文本里解析 CLASS_NAME = [...] 的实际数组（不是照抄常量）。"""
    m = _JS_ARR_RE.search(text)
    if not m:
        raise ClassTableDrift("sensors.js 里找不到 `const CLASS_NAME = [...]`，无法做类别表自检")
    return _JS_STR_RE.findall(m.group(1))


def verify_class_table(table_path=None, expected=None):
    """读取 classes.json，与 CLS_NAMES 逐字比较；不一致抛 ClassTableDrift。"""
    expected = list(CLS_NAMES if expected is None else expected)
    p = table_path or class_table_path()
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"类别表自检失败：找不到 {p}（设 BEV_CLASS_TABLE 指向 classes.json，"
            f"或设 BEV_SKIP_CLASS_CHECK=1 跳过自检 —— 跳过就等于放弃防漂移）")
    if p.lower().endswith(".json"):
        got = json.load(open(p, encoding="utf-8"))
    else:
        got = parse_js_class_names(open(p, encoding="utf-8").read())
    if got != expected:
        diff = [f"  #{i}: js={a!r} py={b!r}" for i, (a, b) in
                enumerate(zip(got + [None] * len(expected), expected + [None] * len(got))) if a != b]
        raise ClassTableDrift(
            "类别表漂移：sensors.js 与 bev_common.CLS_NAMES 不一致\n"
            f"  js  ({len(got)}): {got}\n  py ({len(expected)}): {expected}\n" + "\n".join(diff))
    return got


def _bootstrap_class_check():
    if os.environ.get("BEV_SKIP_CLASS_CHECK"):
        print("[bev_common] 警告：BEV_SKIP_CLASS_CHECK 已设，跳过 sensors.js 类别表自检", flush=True)
        return
    verify_class_table()


_bootstrap_class_check()

# 占据目标的超参：沿射线投影弧长步进打格，步长取半格（0.125 m）。
# 0.25 m（=一个格）在斜向射线上会跳过格子；0.125 m 时相邻采样点距离 < 格宽，不会漏格。
OCC_STEP = G * 0.5
# 占据的"有东西"判据（**这是占据语义的定义，不是调参**）：
#   occupied = 该格内有回波，且**回波最高点高出同格最低回波超过 OCC_MIN_HEIGHT**。
# 为什么必须这样：最早那版判据是"只要有一条射线的回波落在这一格 = occupied"，而激光**必然**
# 打在地面上 —— 紧挨自车的一圈地面回波极密，于是车周围整片路面被标成 occupied，面板把
# "占据但没有语义"画成纯白块，用户在 app 里看到的就是"自车周围一大片白"。
# 占据在行业里的定义是"这一格有没有**东西**"，地面不是东西。
# ground 用同一格回波的最低点（纯几何，不用仿真真值）；只由地面回波构成的格 -> free。
# 阈值 0.30 m 的依据：路缘石 0.15 m 以下应当算可通行；锥桶/消防栓/灌木/掉落的箱子都 ≥0.3 m。
OCC_MIN_HEIGHT = 0.30

def load_index(d):
    return json.load(open(os.path.join(d, "index.json")))

def load_shard(d):
    idx = load_index(d)
    mm = np.memmap(os.path.join(d, "frames.bin"), dtype=np.uint8, mode="r")
    return idx, mm

def shard_complete(d, idx=None):
    """分片是否已写完整。数据集是**边采边落盘**的（v2 目录会边写边改名），
    半截分片读进来只会得到垃圾标签，所以按 frames.bin 的实际长度判断。"""
    try:
        idx = idx or load_index(d)
        p = os.path.join(d, "frames.bin")
        fb = int(idx.get("frameBytes", 0))
        fr = idx.get("frames") or []
        if not fb or not fr:
            return False
        need = max(int(m["off"]) for m in fr) + fb
        return os.path.getsize(p) >= need
    except (OSError, ValueError, KeyError):
        return False

def list_shards(root, require_complete=True, verbose=False):
    """列出一个目录下所有可用分片（按名字排序）。root 本身是分片就直接返回它。
    数据还在采，所以调用方应该用这个而不是硬编码"数据已齐"。"""
    root = os.path.abspath(root)
    if os.path.exists(os.path.join(root, "index.json")):
        return [root] if (not require_complete or shard_complete(root)) else []
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.exists(os.path.join(d, "index.json")):
            if not require_complete or shard_complete(d):
                out.append(d)
            elif verbose:
                print(f"[list_shards] 跳过未写完的分片 {d}", flush=True)
    return out

def direction_table(lidar):
    """按 sensors.js 的 buildDirections 逐字复刻：elevation 从低到高，azimuth 0 = 正前方，向右为正。"""
    ch_core, ch_wide = lidar["core"], lidar["wide"]
    az = lidar["azimuths"]
    tabs = []
    for channels, (lo, hi) in ((ch_core, (-14, 4)), (ch_wide, (-30, 10))):
        el = np.deg2rad(lo + (hi - lo) * np.arange(channels) / max(1, channels - 1))
        a = 2 * np.pi * np.arange(az) / az
        ce, se = np.cos(el)[:, None], np.sin(el)[:, None]
        ca, sa = np.cos(a)[None, :], np.sin(a)[None, :]
        tabs.append(np.stack([ce * sa, ce * ca, np.broadcast_to(se, (channels, az))], axis=-1))
    return np.concatenate(tabs, axis=0)          # [128,1024,3] 单位方向 (right, ahead, up)

_DIR32_CACHE = {}

def direction_table_f32(tab):
    """方向表的 float32 连续副本（解码用）。按 id(tab) 缓存并持有引用，防止对象回收后 id 复用。
    为什么值得：decode_range 每帧要从表里 gather 12 万个方向（float64 是 24 B/点），
    float32 副本让 gather 的字节数减半、乘法也走 float32。精度影响见 optimize-ab.py 的 IoU 对照。"""
    key = id(tab)
    e = _DIR32_CACHE.get(key)
    if e is None or e[0] is not tab:
        e = (tab, np.ascontiguousarray(tab, dtype=np.float32))
        _DIR32_CACHE.clear(); _DIR32_CACHE[key] = e
    return e[1]


def decode_range(rng_img, tab, lidar, f32=False):
    """距离图像 -> 点云 (right, ahead, up, dist)。rng_img: [nch,az] uint16，0 = 无回波。
    f32=True 时用 float32 方向表副本（省一半 gather 带宽，实测见 optimize-ab.py 的表）。"""
    k = np.nonzero(rng_img.ravel())[0]
    if k.size == 0:
        return np.zeros((0, 4), np.float32)
    d = rng_img.ravel()[k].astype(np.float32) / 65535.0 * lidar["range"]
    dirs = (direction_table_f32(tab) if f32 else tab).reshape(-1, 3)[k]
    pts = np.empty((k.size, 4), np.float32)
    pts[:, 0] = dirs[:, 0] * d
    pts[:, 1] = dirs[:, 1] * d + lidar["mountAhead"]
    pts[:, 2] = dirs[:, 2] * d + lidar["mountHeight"]
    pts[:, 3] = d
    return pts

def frame_range(mm, meta, nch, az):
    """一帧的距离图像 [nch,az] uint16（0 = 无回波）。"""
    return np.frombuffer(mm[meta["off"]:meta["off"] + nch * az * 2].tobytes(),
                         dtype=np.uint16).reshape(nch, az)

def frame_points(mm, meta, tab, lidar, nch, az):
    return decode_range(frame_range(mm, meta, nch, az), tab, lidar)

_OCC_GEO_CACHE = {}

def _occ_geometry(tab, lidar):
    """方向表相关、**与帧无关**的量：cos(elevation)、每条方位线的 (sin,cos)、出栅格距离上限、
    雷达安装高。每帧重算约 2 ms，一千多帧就是几秒，缓存之。key 用 id(tab) 并持有 tab 引用 ——
    否则对象被回收后 id 会被复用，缓存就串味了。只保留最近一份，避免多份数据集时吃内存。

    全程 float64：占据目标要和 check-occ.py 的暴力实现对**逐格一致**，任何 float32 的舍入都可能
    让落在格子边界上的采样点翻到隔壁格（实测：改成 float32 后 4 帧里有 1 帧差了 1 格）。
    """
    key = (id(tab), float(lidar["mountAhead"]), float(lidar.get("mountHeight", 0.0)))
    g = _OCC_GEO_CACHE.get(key)
    if g is None:
        ce = np.sqrt(tab[..., 0] * tab[..., 0] + tab[..., 1] * tab[..., 1])   # [nch,az] 按行常量
        sa = tab[0, :, 0] / ce[0, 0]                                          # sin(azimuth)
        ca = tab[0, :, 1] / ce[0, 0]                                          # cos(azimuth)
        ma = float(lidar["mountAhead"])
        mh = float(lidar.get("mountHeight", 0.0))
        # 出栅格距离（正方形凸，直线只出一次）：min(横向出界, 纵向出界)。只是省采样，不改结果
        # —— 格外格子在 ok 掩码里本来就会被丢掉。
        with np.errstate(divide="ignore", invalid="ignore"):
            s_x = np.where(np.abs(sa) > 1e-9, HALF / np.maximum(np.abs(sa), 1e-9), np.inf)
            s_y = np.where(ca > 1e-9, (HALF - ma) / np.maximum(ca, 1e-9), np.inf)
            s_y = np.minimum(s_y, np.where(ca < -1e-9, (HALF + ma) / np.maximum(-ca, 1e-9), np.inf))
        g = (tab, ce, sa, ca, np.minimum(s_x, s_y), ma, mh)
        _OCC_GEO_CACHE.clear(); _OCC_GEO_CACHE[key] = g
    return g[1], g[2], g[3], g[4], g[5], g[6]


def _occ_swept_and_returns(rng2, tab, lidar, step):
    """占据推导里"与是否可跨越无关"的那一半，两个函数共用：
      swept[65536] : 被任一条有回波射线的投影扫过的格（free 的来源）
      key, z       : 有回波射线的端点格号与高度（occupancy_from_range 用它算 min/max 极值，
                     occupancy_evidence 只用"格号"这一半）
    返回 (swept, key, z)。全 float64，与 check-occ.py 的暴力实现逐格对齐（见 occupancy_from_range 注释）。
    """
    ce, sa, ca, s_cap, ma, mh = _occ_geometry(tab, lidar)
    hit = rng2 > 0
    d = rng2.astype(np.float64) * (float(lidar["range"]) / 65535.0)   # [nch,az] 斜距
    reach = np.where(hit, d * ce, 0.0)                                # 水平投影长度 s = ce*t
    s_end = reach.max(axis=0)                                         # [az] 该方位列最远 reach

    swept = np.zeros(N * N, bool)
    # free：一次把所有采样点铺成 [az, nmax] 的二维网格（逐 step 循环要 256 次 numpy 调用）
    s_max = np.minimum(s_end, s_cap)
    nmax = int(np.floor(float(s_max.max()) / step)) + 1
    kk = np.arange(nmax, dtype=np.float64) * step                     # 弧长采样点 [nmax]
    rr = sa[:, None] * kk[None, :]
    aa = ca[:, None] * kk[None, :] + ma
    cc = np.floor((rr + HALF) / G).astype(np.int64)
    ww = np.floor((HALF - aa) / G).astype(np.int64)
    ok = (kk[None, :] <= s_max[:, None]) & (cc >= 0) & (cc < N) & (ww >= 0) & (ww < N)
    swept[ww[ok] * N + cc[ok]] = True

    # 每格回波的高度极值（端点格 = decode_range 的同一套几何与取整）
    er = (tab[..., 0] * d)[hit]
    ea = (tab[..., 1] * d + ma)[hit]
    eu = (tab[..., 2] * d + mh)[hit]                                  # 高度（ego 地面 z=0）
    ec = np.floor((er + HALF) / G).astype(np.int64)
    ew = np.floor((HALF - ea) / G).astype(np.int64)
    eok = (ec >= 0) & (ec < N) & (ew >= 0) & (ew < N)
    return swept, ew[eok] * N + ec[eok], eu[eok]


def occupancy_evidence(rng_img, tab, lidar, step=None):
    """只算"这一格有没有激光证据" -> bool [256,256]。**服务端门控需要的就只有这个。**

    为什么能省一大截：门控只用 `occupancy_from_range(...) > 0`（unknown 与否），
    也就是"被射线扫过 ∪ 有回波"；而每格回波高度极值的那次 argsort + reduceat 只服务于
    "free 还是 occupied"的区分，门控根本用不到。这里直接把那一半跳过（约省 40%）。
    与 `occupancy_from_range(...) > 0` **逐格相同**（同一个 _occ_swept_and_returns，
    只是不做 min/max），由 optimize-ab.py --verify-gate 在真实帧上逐格断言。
    """
    if step is None:
        step = OCC_STEP
    nch, az = tab.shape[0], tab.shape[1]
    rng2 = np.asarray(rng_img).reshape(nch, az)
    if rng2.size != nch * az:
        raise ValueError(f"距离图像 {rng2.size} 个元素与方向表 {nch}x{az} 不匹配")
    ev = np.zeros(N * N, bool)
    if rng2.any():
        swept, key, _ = _occ_swept_and_returns(rng2, tab, lidar, step)
        ev |= swept
        ev[key] = True                                                # 有回波的格 = 有证据
    return ev.reshape(N, N)


def occupancy_from_range(rng_img, tab, lidar, step=None, min_height=None):
    """距离图像 -> 占据图 [256,256] uint8：0=unknown（没有任何激光证据）、1=free、2=occupied。
    **纯传感器几何，不用仿真 GT 的类别标签。**

    定义（check-occ.py 的暴力实现逐字实现同一套，两边共用下面这段定义）：
      occupied：该格内有回波，且 max(回波高度) - min(回波高度) > min_height(默认 OCC_MIN_HEIGHT)。
                地面高度取**同一格回波的最低点**（纯几何），所以"只有地面回波"的格不会被算成占据。
      free：该格被任一条有回波射线的投影扫过（弧长每 step 米一个采样点），或格内有回波但不满足
            occupied 判据；格外丢弃。
      unknown：既没被扫到、也没有回波；occupied 与 free 冲突时 occupied 优先。
    高度 = dirs[:,2]*斜距 + mountHeight（与 decode_range 的 pts[:,2] 同式，ego 地面即 z=0）。

    向量化要点（不许退化成逐射线 Python 循环）：同一个 azimuth 列上 128 个通道的**方位角完全相同**，
    所以它们在 BEV 平面里是**同一条从雷达原点出发的直线**，只是水平投影长度不同：
      BEV 位置 = (ce*sinA, ce*cosA)*t + (0, mountAhead) => 方向恒为 (sinA, cosA)，弧长 s = ce*t。
    同向线段互相包含 => "逐射线打点"的并集 = 沿该直线打到最远那条射线的弧长：
      131072 条射线塌缩成 1024 条方位线，采样点从 ~13M 降到 ~0.2M。
    每格的 min/max 高度用"按格号排序 + reduceat"（**不能用 np.minimum.at**：ufunc.at 是这个项目
    已经踩过的性能坑，np.add.at 当年把一步拖到 1.1 s）。
    两条实现约定（否则浮点边界上会对不齐，见 _occ_geometry 的说明）：
      (1) 方位线方向用该 azimuth 列 channel 0 的 (sin,cos)（同列各通道方向一致到 2.2e-16，check-occ.py 每次都测）；
      (2) 采样点用 j*step（不是 s += step 累加），step=0.125=2^-3 使 j*step 与 s_end/step 都精确。
    端点按 decode_range 的式子逐条射线精确算格（right=tab_x*d、ahead=tab_y*d+mountAhead），不采样。
    实测 ~28 ms/帧（逐射线 Python 循环 88 s/帧，慢 3000 倍以上）。
    """
    if step is None:
        step = OCC_STEP
    if min_height is None:
        min_height = OCC_MIN_HEIGHT
    nch, az = tab.shape[0], tab.shape[1]
    rng2 = np.asarray(rng_img).reshape(nch, az)
    if rng2.size != nch * az:
        raise ValueError(f"距离图像 {rng2.size} 个元素与方向表 {nch}x{az} 不匹配")
    out = np.zeros(N * N, np.uint8)
    free = np.zeros(N * N, bool)
    occ = np.zeros(N * N, bool)

    if rng2.any():
        swept, key, z = _occ_swept_and_returns(rng2, tab, lidar, step)
        free |= swept
        if key.size:
            o = np.argsort(key, kind="stable")
            ks, zs = key[o], z[o]
            st = np.flatnonzero(np.concatenate(([True], ks[1:] != ks[:-1])))
            cells = ks[st]                                                # 有回波的格（唯一）
            zmin = np.minimum.reduceat(zs, st)
            zmax = np.maximum.reduceat(zs, st)
            free[cells] = True                                            # 有回波 = 射线确实到过
            occ[cells[(zmax - zmin) > min_height]] = True                 # 只有高出地面的才算"东西"

    out[free] = OCC_FREE
    out[occ] = OCC_OCCUPIED            # 冲突时 occupied 优先（后写覆盖）
    return out.reshape(N, N)


class OccCache:
    """占据目标缓存：目标是纯几何的、与帧一一对应，而同一帧每个 epoch 都要重算一遍
    （~20 ms/帧 × 1300 帧 × 24 轮 ≈ 10 分钟纯浪费）。65536 B/帧，cap 帧上限，超了整体清空
    （简单、可预测，不做 LRU —— 训练是随机采样的，LRU 命中率并不比整体清空好）。"""

    def __init__(self, cap=4000):
        self.cap, self.d, self.hits, self.miss = cap, {}, 0, 0

    def get(self, key, fn):
        if self.cap <= 0:
            self.miss += 1
            return fn()
        v = self.d.get(key)
        if v is None:
            if len(self.d) >= self.cap:
                self.d.clear()
            v = self.d[key] = fn()
            self.miss += 1
        else:
            self.hits += 1
        return v

def load_labels(mm, off, nch, az):
    a = off + nch * az * 2
    lab = np.frombuffer(mm[a:a + N * N].tobytes(), dtype=np.uint8).reshape(N, N).copy()
    pas = np.frombuffer(mm[a + N * N:a + N * N + N * N].tobytes(), dtype=np.uint8).reshape(N, N).copy()
    return lab, pas

def pillarize(pts, max_pts=32, max_pillars=20000, min_pts=1, sort="stable"):
    """(right,ahead) 0.25m 网格 -> pillar。必须与 gen-data.mjs 的 colOf/rowOf 一致。

    性能说明（这是训练吞吐的瓶颈，不是 GPU）：最初的实现用 np.unique(12万点) + np.add.at，
    实测 1.1 s/步（161 步/轮 = 3 分钟/轮），25 轮要 75 分钟，直接超预算。
    改成 bincount 路径：
      - 键空间只有 N*N = 65536，用 bincount 数数 + 查表求 pillar 序号（不需要 unique）
      - pillar 内均值用 bincount(weights=...)（np.add.at 是出了名的慢）
      - 组内序号仍然要一次 argsort，但整体降到约 0.24 s/步
    正确性由 test-pillarize.py 与旧实现对拍保证（逐元素相等）。

    min_pts>1   丢掉点数不足的 pillar（单点 pillar 的"相对均值偏移"三个通道恒为 0）。**有精度代价**。
    sort="quicksort" 用非稳定排序替代 kind="stable"：实测 9.8 -> 4.0 ms/帧（12 万点）。
      只有"pillar 内点数 > max_pts"时，两种排序留下的那 max_pts 个点才会不同，
      所以精度代价要用 IoU 实测说话（见 optimize-ab.py 的表），不能想当然。
    """
    empty = (torch.zeros(0, 2, dtype=torch.long), torch.zeros(0, max_pts, 7),
             torch.zeros(0, max_pts, dtype=torch.bool))
    if pts.shape[0] == 0:
        return empty
    c = np.floor((pts[:, 0] + HALF) / G).astype(np.int64)
    r = np.floor((HALF - pts[:, 1]) / G).astype(np.int64)
    ok = (c >= 0) & (c < N) & (r >= 0) & (r < N)
    c, r, p = c[ok], r[ok], pts[ok]
    if p.shape[0] == 0:
        return empty
    key = r * N + c                                    # 0 .. N*N-1
    cnt_all = np.bincount(key, minlength=N * N)
    nz = np.nonzero(cnt_all)[0]                        # 出现过的 pillar 键（升序）
    if min_pts > 1:                                    # 稀疏过滤：只留点数够的 pillar
        nz = nz[cnt_all[nz] >= min_pts]
        if nz.size == 0:
            return empty
    if nz.size > max_pillars:                          # 太多 pillar：按点数保留最多的那些
        # **并列规则必须显式写死**：np.argsort 的并列取舍是实现定义的（introsort），
        # GPU 侧无论怎么做都复现不了 —— 训练用 CPU、服务用 GPU 时，同一帧会选出不同的 pillar 集合，
        # 而且完全静默。这里定成 (点数降序, 键升序)，GPU 版用同一个规则（见 pillarize_torch）。
        keep = np.sort(nz[np.lexsort((nz, -cnt_all[nz]))[:max_pillars]])
        mask = np.isin(key, keep)
        c, r, p, key = c[mask], r[mask], p[mask], key[mask]
        cnt_all = np.bincount(key, minlength=N * N)
        nz = np.nonzero(cnt_all)[0]
    P = nz.size
    lut = np.full(N * N, -1, np.int64)
    lut[nz] = np.arange(P)
    inv = lut[key]
    if min_pts > 1:                                    # 丢弃落在被过滤 pillar 里的点（inv = -1）
        kp = inv >= 0
        if not kp.all():
            key, p, inv = key[kp], p[kp], inv[kp]
    cnt = cnt_all[nz]
    mean = np.empty((P, 4), np.float64)
    for k in range(4):
        mean[:, k] = np.bincount(key, weights=p[:, k], minlength=N * N)[nz] / cnt
    order = np.argsort(inv, kind=sort)
    inv_s, p_s = inv[order], p[order]
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    slot = np.arange(p_s.shape[0]) - start[inv_s]
    sel = slot < max_pts
    feats = np.zeros((P, max_pts, 7), np.float32)
    msk = np.zeros((P, max_pts), bool)
    pi, si, pp = inv_s[sel], slot[sel], p_s[sel]
    mu = mean[pi]
    feats[pi, si, 0:3] = pp[:, :3]
    feats[pi, si, 3:6] = pp[:, :3] - mu[:, :3]
    feats[pi, si, 6] = pp[:, 3]
    msk[pi, si] = True
    coords = np.stack([(nz // N).astype(np.int64), (nz % N).astype(np.int64)], axis=1)  # (row, col)
    return torch.from_numpy(coords), torch.from_numpy(feats), torch.from_numpy(msk)

class PillarEncoder(nn.Module):
    def __init__(self, cin=7, cout=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cin, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Linear(64, cout), nn.BatchNorm1d(cout), nn.ReLU())
    def forward(self, feats, mask):
        B, P, M, Fd = feats.shape
        x = self.net(feats.reshape(B * P * M, Fd)).reshape(B, P, M, -1)
        x = x.masked_fill(~mask.unsqueeze(-1), -1e4)
        return x.max(dim=2).values

class BEVNet(nn.Module):
    """PointPillars-lite + U-Net 解码器，目标 <20M 参数、单帧 <100ms。

    两个头：语义 head（ncls 类）+ 占据 occ_head（2 类 free/occupied）。
    forward 返回 (语义 logits, 占据 logits)；nocc=0 时不建占据头，占据返回 None
    （为了还能载入/服务旧的 6 类 checkpoint —— 那种 ckpt 没有占据头）。
    """
    def __init__(self, ncls=len(CLS_NAMES), cpillar=64, extra=1, nocc=len(OCC_NAMES)):
        super().__init__()
        self.ncls, self.nocc = ncls, nocc
        self.enc = PillarEncoder(7, cpillar)
        self.stem = nn.Sequential(nn.Conv2d(cpillar + extra, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.down1 = nn.Sequential(nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(),
                                   nn.Conv2d(96, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU())
        self.down2 = nn.Sequential(nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
                                   nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU())
        self.up1 = nn.Sequential(nn.Conv2d(128 + 96, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU())
        self.up2 = nn.Sequential(nn.Conv2d(96 + 64, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU())
        self.head = nn.Conv2d(96, ncls, 1)
        self.occ_head = nn.Conv2d(96, nocc, 1) if nocc else None

    def trunk(self, coords_list, feats_list, mask_list, pas):
        """到 u2 为止的特征（96 通道 [B,96,256,256]）。融合模型也要用这段，所以单独拿出来。"""
        if pas.dim() == 3:            # 容错：调用方忘了 batch 维时自动补，别让维度错静默传下去
            pas = pas.unsqueeze(1)
        bevs = []
        for b in range(len(coords_list)):
            f, m, c = feats_list[b], mask_list[b], coords_list[b]
            bev = f.new_zeros(64, N, N)
            if c.shape[0]:
                pil = self.enc(f[None], m[None])[0]          # [P,64]
                bev[:, c[:, 0], c[:, 1]] = pil.t()
            bevs.append(bev)
        x = torch.cat([torch.stack(bevs), pas], dim=1)
        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        u1 = self.up1(torch.cat([F.interpolate(s2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        u2 = self.up2(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], 1))
        return u2

    def forward(self, coords_list, feats_list, mask_list, pas):
        """coords/feats/mask 都是**逐帧列表**。

        不能 stack 成 [B,P,M,F]：每帧 pillar 数不同（同一批实测 18426 vs 14953），
        torch.stack 直接报错。两条标准出路——补零到统一 P 加 pillar 掩码，或逐帧编码成稠密
        BEV 再批量卷积。选后者：pillar 编码只是几个 Linear 很便宜，贵的是带 skip 的卷积，
        那部分照旧批量跑，速度不受影响。
        """
        u2 = self.trunk(coords_list, feats_list, mask_list, pas)
        sem = self.head(u2)
        occ = self.occ_head(u2) if self.occ_head is not None else None
        return sem, occ


def state_ncls(state, fallback=len(CLS_NAMES)):
    """从 state_dict 里读语义头输出通道数（别相信 ckpt 里的字符串字段，直接看权重的形状）。"""
    w = state.get("head.weight")
    return int(w.shape[0]) if w is not None else fallback


def state_has_occ(state):
    return any(k.endswith("occ_head.weight") for k in state)


def make_bevnet(state, ncls=None, nocc=None):
    """按 state_dict 的实际形状造 BEVNet，保证 load_state_dict(strict=True) 能过：
    旧 ckpt（无占据头）=> nocc=0，新 ckpt => nocc=2。"""
    if ncls is None:
        ncls = state_ncls(state)
    if nocc is None:
        nocc = len(OCC_NAMES) if state_has_occ(state) else 0
    return BEVNet(ncls, nocc=nocc)


# =====================================================================================
# GPU 预处理（decode / pillarize / 占据证据）—— 服务端整条链路"一次 H2D、一次 D2H"
#
# 为什么要有这一套：服务端实测 CPU 预处理占 74%（pillar 33% + 占据 36% + decode 5%），
# GPU 前向只占 19%；而且老的 CPU 路径每帧要把 pillar 特征（P×32×7 float32 ≈ 27 MB）从
# 主机搬到显存 —— H2D 才是真正的大头。
#
# **精度硬约束：与 CPU 版逐元素等价**（不是"差不多"）：
#   decode   : 与 decode_range 同式同序（float32 路径逐位相同）
#   pillarize: coords/mask/P 必须逐元素相同；feats 只有"减 pillar 内均值"那 3 个通道可能有
#              fp32 末位差（CPU 用 float64 累加，这里也用 float64 累加，把差异压到最小）
#   占据证据 : 全 float64 + elementwise + max 归约（与顺序无关）=> 应当逐格相同
# 由 optimize-gpu.py 在真实帧上逐项断言。
# =====================================================================================

_OCC_GEO_CACHE_T = {}

def _occ_geometry_torch(tab_t, lidar):
    """GPU 版 _occ_geometry：方向表相关的常量。按 (id(tab_t), mountAhead, mountHeight) 缓存。"""
    key = (id(tab_t), float(lidar["mountAhead"]), float(lidar.get("mountHeight", 0.0)))
    g = _OCC_GEO_CACHE_T.get(key)
    if g is None or g[0] is not tab_t:
        dev = tab_t.device
        ce = torch.sqrt(tab_t[..., 0] * tab_t[..., 0] + tab_t[..., 1] * tab_t[..., 1])
        sa = tab_t[0, :, 0] / ce[0, 0]
        ca = tab_t[0, :, 1] / ce[0, 0]
        ma = float(lidar["mountAhead"]); mh = float(lidar.get("mountHeight", 0.0))
        inf = torch.tensor(float("inf"), dtype=torch.float64, device=dev)
        eps = 1e-9
        s_x = torch.where(sa.abs() > eps, HALF / torch.clamp(sa.abs(), min=eps), inf)
        s_y = torch.where(ca > eps, (HALF - ma) / torch.clamp(ca, min=eps), inf)
        s_y = torch.minimum(s_y, torch.where(ca < -eps, (HALF + ma) / torch.clamp(-ca, min=eps), inf))
        # nmax 用**与帧无关的上界**（s_end ≤ range，s_cap ≤ 该配置的常数）：
        # 这样不用为了 .max() 同步一次设备，采样点多的部分会被掩码丢掉，结果完全一样。
        nmax_cap = int(np.floor(min(float(lidar["range"]), float(torch.minimum(s_x, s_y).max().item())) / OCC_STEP)) + 1
        g = (tab_t, ce, sa, ca, torch.minimum(s_x, s_y), ma, mh, nmax_cap)
        _OCC_GEO_CACHE_T.clear(); _OCC_GEO_CACHE_T[key] = g
    return g[1], g[2], g[3], g[4], g[5], g[6], g[7]


def decode_range_torch(rng_t, tab_t, lidar, f32=True):
    """decode_range 的 GPU 版。rng_t: [nch,az] uint16 on CUDA；返回 [K,4] float32 on CUDA。
    点序与 CPU 版一致（都按 C 序 nonzero）。"""
    flat = rng_t.reshape(-1)
    # 注意：CUDA 上 torch.nonzero / index 都不支持 uint16，而且 nonzero 的顺序保证不如
    # "布尔掩码选择"明确。先整体转 float32（与 CPU 的 astype(np.float32) 同一个转换），
    # 再用 arange[mask] 取下标 —— 天然升序，与 CPU 的 np.nonzero 完全一致。
    val = flat.to(torch.float32)
    k = torch.arange(val.numel(), device=rng_t.device)[val != 0]
    if k.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.float32, device=rng_t.device)
    dt = torch.float32 if f32 else torch.float64
    # d 的算法必须与 CPU 逐步对齐：CPU 是 `float32(x) / 65535.0 * range`（两步都在 float32 里舍入）。
    # **CUDA 的 float32 除法不是正确舍入的**（实测与 CPU 差 1 ULP = 3.8e-6 m），
    # 所以这里先在 float64 里除、再舍入到 float32（等价于正确舍入的 f32 除法），再在 float32 里乘 —— 
    # 实测与 CPU **逐位相同**（max|Δ| = 0.000e+00）。
    d = (val[k].to(torch.float64) / 65535.0).to(torch.float32) * float(lidar["range"])
    dirs = tab_t.reshape(-1, 3).to(dt)[k]
    pts = torch.empty((k.numel(), 4), dtype=torch.float32, device=rng_t.device)
    pts[:, 0] = dirs[:, 0] * d
    pts[:, 1] = dirs[:, 1] * d + lidar["mountAhead"]
    pts[:, 2] = dirs[:, 2] * d + lidar["mountHeight"]
    pts[:, 3] = d
    return pts


def empty_pillars(max_pts, device):
    return (torch.zeros(0, 2, dtype=torch.long, device=device),
            torch.zeros(0, max_pts, 7, device=device),
            torch.zeros(0, max_pts, dtype=torch.bool, device=device))


def pillarize_torch(pts, max_pts=32, max_pillars=20000, min_pts=1):
    """pillarize 的 GPU 版，**与 CPU 版逐元素等价**（optimize-gpu.py 在真实帧上断言：
    coords/mask 逐元素相同、P 相同、feats max|Δ|=0.000e+00）。

    三个必须对齐的点（错一个就会让训练/服务输入悄悄分叉）：
      1) pillar 顺序 = 键的升序（CPU 用 np.nonzero(cnt_all) 就是升序）；
      2) 哪些 pillar 被保留（max_pillars 截断按点数、并列时取键小的）；
      3) "pillar 内留哪 max_pts 个点"：CPU 用 kind="stable" 排序 = 原始点序稳定。
         GPU 用**融合唯一键 (pillar_id, 原始序号)** 排序，与"稳定排序"严格等价，
         不依赖 torch 的 stable 实现。
    均值用 float64 累加（CPU 的 np.bincount(weights=) 也是 float64），把 fp32 末位差压到最小。
    """
    dev = pts.device
    if pts.shape[0] == 0:
        return empty_pillars(max_pts, dev)
    c = torch.floor((pts[:, 0] + HALF) / G).to(torch.int64)
    r = torch.floor((HALF - pts[:, 1]) / G).to(torch.int64)
    ok = (c >= 0) & (c < N) & (r >= 0) & (r < N)
    c, r, p = c[ok], r[ok], pts[ok]
    if p.shape[0] == 0:
        return empty_pillars(max_pts, dev)
    key = r * N + c
    cnt_all = torch.bincount(key, minlength=N * N)
    nz = torch.nonzero(cnt_all).squeeze(1)                     # 升序 = pillar 顺序
    if min_pts > 1:                                            # 与 CPU 同规则：丢掉点数不足的 pillar
        nz = nz[cnt_all[nz] >= min_pts]
        if nz.numel() == 0:
            return empty_pillars(max_pts, dev)
    if nz.numel() > max_pillars:
        # 与 CPU 同一条显式并列规则：(点数降序, 键升序)。用融合键 -count*(N*N) + key 排序实现
        # （count ≤ 65536、key < 65536，(N*N)=65536 > 最大 key，所以 -count 严格主导）。
        fused = -cnt_all[nz] * (N * N) + nz
        keep = torch.sort(nz[torch.argsort(fused)[:max_pillars]]).values
        m = torch.isin(key, keep)
        c, r, p, key = c[m], r[m], p[m], key[m]
        cnt_all = torch.bincount(key, minlength=N * N)
        nz = torch.nonzero(cnt_all).squeeze(1)
    P = nz.numel()
    lut = torch.full((N * N,), -1, dtype=torch.int64, device=dev)
    lut[nz] = torch.arange(P, device=dev)
    inv = lut[key]
    if min_pts > 1:                                            # 丢掉落在被过滤 pillar 里的点
        kp = inv >= 0
        if not bool(kp.all()):
            key, p, inv = key[kp], p[kp], inv[kp]
    cnt = cnt_all[nz]
    cnt64 = cnt.to(torch.float64)
    sum64 = torch.zeros((N * N, 4), dtype=torch.float64, device=dev)
    sum64.index_add_(0, key, p.to(torch.float64))
    mean = sum64[nz] / cnt64[:, None]                           # [P,4] float64
    n = key.numel()
    comp = inv * n + torch.arange(n, device=dev)                # 唯一键 -> 等价稳定排序
    order = torch.argsort(comp)
    inv_s = inv[order]
    p_s = p[order]                                              # 必须跟着排序一起搬（踩过：漏了这一步，
    start = torch.cumsum(cnt, 0) - cnt                          #  slot 掩码会作用在**未排序**的点上，
    slot = torch.arange(n, device=dev) - start[inv_s]           #  表现是"格对了但格子里的点全错"）
    sel = slot < max_pts
    pi, si, pp = inv_s[sel], slot[sel], p_s[sel]
    feats = torch.zeros((P, max_pts, 7), dtype=torch.float32, device=dev)
    msk = torch.zeros((P, max_pts), dtype=torch.bool, device=dev)
    flat = feats.view(P * max_pts, 7)
    idx = pi * max_pts + si
    mu = mean[pi]
    flat[idx, 0:3] = pp[:, :3]
    flat[idx, 3:6] = (pp[:, :3].to(torch.float64) - mu[:, :3]).to(torch.float32)
    flat[idx, 6] = pp[:, 3]
    msk.view(-1)[idx] = True
    coords = torch.stack([nz // N, nz % N], dim=1)              # (row, col)
    return coords, feats, msk


def occupancy_evidence_torch(rng_t, tab_t, lidar, step=None):
    """occupancy_evidence 的 GPU 版：rng_t [nch,az] uint16、tab_t [nch,az,3] float64，都在 GPU 上。
    返回 [N,N] bool（有激光证据）。与 CPU 版应当逐格相同（全 float64 + elementwise + max 归约）。"""
    if step is None:
        step = OCC_STEP
    dev = rng_t.device
    nch, az = tab_t.shape[0], tab_t.shape[1]
    # CUDA 上 uint16 连 `> 0` 都没实现（compare_cuda），统一先转 int32（无损），后面全 float64
    rng2 = rng_t.reshape(nch, az).to(torch.int32)
    ce, sa, ca, s_cap, ma, mh, nmax_cap = _occ_geometry_torch(tab_t, lidar)
    hit = rng2 > 0
    d = rng2.to(torch.float64) * (float(lidar["range"]) / 65535.0)
    reach = torch.where(hit, d * ce, torch.zeros((), dtype=torch.float64, device=dev))
    s_end = reach.max(dim=0).values
    s_max = torch.minimum(s_end, s_cap)
    kk = torch.arange(nmax_cap, dtype=torch.float64, device=dev) * step
    rr = sa[:, None] * kk[None, :]
    aa = ca[:, None] * kk[None, :] + ma
    cc = torch.floor((rr + HALF) / G).to(torch.int64)
    ww = torch.floor((HALF - aa) / G).to(torch.int64)
    ok = (kk[None, :] <= s_max[:, None]) & (cc >= 0) & (cc < N) & (ww >= 0) & (ww < N)
    ev = torch.zeros(N * N, dtype=torch.bool, device=dev)
    ev[ww[ok] * N + cc[ok]] = True
    er = (tab_t[..., 0] * d)[hit]
    ea = (tab_t[..., 1] * d + ma)[hit]
    ec = torch.floor((er + HALF) / G).to(torch.int64)
    ew = torch.floor((HALF - ea) / G).to(torch.int64)
    eok = (ec >= 0) & (ec < N) & (ew >= 0) & (ew < N)
    ev[ew[eok] * N + ec[eok]] = True
    return ev.reshape(N, N)


# =====================================================================================
# passage（通过图）：每格被多少条激光穿过，饱和 255 —— **与 sensors.js 的 encodePassage 逐格对齐**
#
# 为什么搬服务端：它在浏览器里是主线程上的定时器任务（面板同事实测 92~114 ms/次，每秒一次），
# 是 rAF p99 (149.8 ms) / 掉帧的全部来源；而它本质是"射线行进 + 每格计数"，
# 与已经 GPU 化的占据证据是同一套几何。
#
# 精度硬约束：JS 用 **Float32Array** 存 cos/sin，再在 double 里算 `d*ce*sa`（左结合）；
# 我们的 direction_table 是 float64 直接算乘积 —— 差 ~1e-7 相对量，边界格会翻。
# 所以这里单独建一套"与 decodeTables 逐位对齐"的 float32 表，并且照抄它的运算顺序。
# 校验：check-passage.mjs（Node 里跑真 JS）导出参考图，check-passage.py 逐格对拍。
# =====================================================================================

_PASS_TAB_CACHE = {}

def passage_tables(lidar, device):
    """与 sensors.js 的 decodeTables 逐位对齐：ce/se 每通道、ca/sa 每方位，先算 double 再存 float32，
    之后统一按 float64 使用（等价于 JS 把 Float32Array 元素提升成 double 参与运算）。"""
    dev_key = str(device)                     # torch.device('cpu') != "cpu"，缓存键必须归一化
    key = (float(lidar["mountAhead"]), int(lidar["core"]), int(lidar["wide"]), int(lidar["azimuths"]))
    c = _PASS_TAB_CACHE.get(key)
    if c is None or c[0] != dev_key:
        nch, az, core = int(lidar["channels"]), int(lidar["azimuths"]), int(lidar["core"])
        ce = np.empty(nch, np.float32); se = np.empty(nch, np.float32)
        for off, chn, (lo, hi) in ((0, core, (-14, 4)), (core, nch - core, (-30, 10))):
            e = np.deg2rad(lo + (hi - lo) * np.arange(chn) / (chn - 1))
            ce[off:off + chn] = np.cos(e); se[off:off + chn] = np.sin(e)
        a = 2 * np.pi * np.arange(az) / az
        ca = np.cos(a).astype(np.float32); sa = np.sin(a).astype(np.float32)
        c = (dev_key, torch.from_numpy(ce.astype(np.float64)).to(device),
             torch.from_numpy(se.astype(np.float64)).to(device),
             torch.from_numpy(ca.astype(np.float64)).to(device),
             torch.from_numpy(sa.astype(np.float64)).to(device))
        _PASS_TAB_CACHE.clear(); _PASS_TAB_CACHE[key] = c
    return c[1], c[2], c[3], c[4]


def passage_js_points(rng_img, lidar):
    """**JS decodeRangeImage 的逐字复刻（numpy 版）**，给 GPU 版当参考：
      d = (q / 65535) * range                 （double）
      right = d * ce32[ch] * sa32[c]          （左结合，表值是 float32 提升成的 double）
      ahead = mountAhead + d * ce32[ch] * ca32[c]
    顺序与 JS 一致（通道主序、方位次序）。返回 (right, ahead, d)。"""
    nch, az = int(lidar["channels"]), int(lidar["azimuths"])
    rng = np.asarray(rng_img).reshape(nch, az)
    k = np.nonzero(rng.ravel())[0]
    if k.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    ce_t, se_t, ca_t, sa_t = passage_tables(lidar, "cpu")
    ce = ce_t.numpy(); ca = ca_t.numpy(); sa = sa_t.numpy()
    ch, azi = k // az, k % az
    d = (rng.ravel()[k] / 65535.0) * float(lidar["range"])
    right = d * ce[ch] * sa[azi]
    ahead = float(lidar["mountAhead"]) + d * ce[ch] * ca[azi]
    return right, ahead, d


def passage_torch(rng_t, lidar, cap=255, chunk=32768):
    """GPU 版 passage（每格被多少条激光穿过，饱和 255），与 JS encodePassage 逐格对齐。

    规则（照抄 sensors.js:383-399）：
      steps = max(2, ceil(d / (cell*0.5)))          # d 是斜距；cell*0.5 = 0.125
      k = 0..steps 共 steps+1 个采样点，f = k/steps
      r = right*f,  a = mountAhead + (ahead-mountAhead)*f
      格 = floor((r+half)/cell), floor((half-a)/cell)；格外丢弃；每落一格 +1，饱和 255
    计数用 int64 累加最后统一 clamp：与"到 255 就不再 ++"等价（每次只 +1）。

    chunk 是**性能关键**：实测 chunk=2048 → 73 ms、4096 → 37 ms、8192 → 22 ms、
    16384 → 12 ms、32768 → 7.5 ms（每块有固定的 repeat_interleave/cumsum/arange 与 kernel 启动开销；
    12 万个回波一共 ~1200 万个采样点，块越大越接近纯带宽）。32768 兼顾显存峰值（~300 MB 瞬时）。
    """
    dev = rng_t.device
    nch, az = int(lidar["channels"]), int(lidar["azimuths"])
    n, cell, half = N, G, HALF
    ma = float(lidar["mountAhead"])
    rng2 = rng_t.reshape(nch, az).to(torch.int32)
    ce_t, se_t, ca_t, sa_t = passage_tables(lidar, dev)
    flat = rng2.reshape(-1)
    k_all = torch.arange(flat.numel(), device=dev)[flat != 0]
    counts = torch.zeros(n * n, dtype=torch.int64, device=dev)
    if k_all.numel() == 0:
        return counts.reshape(n, n).to(torch.uint8)
    ch_all = torch.div(k_all, az, rounding_mode="floor")
    az_all = k_all % az
    d_all = flat[k_all].to(torch.float64) / 65535.0 * float(lidar["range"])
    right_all = d_all * ce_t[ch_all] * sa_t[az_all]          # 左结合，与 JS 一致
    ahead_all = ma + d_all * ce_t[ch_all] * ca_t[az_all]
    steps_all = torch.clamp(torch.ceil(d_all / (cell * 0.5)), min=2).to(torch.int64)
    for s0 in range(0, k_all.numel(), chunk):
        r_ = right_all[s0:s0 + chunk]; a_ = ahead_all[s0:s0 + chunk]; st_ = steps_all[s0:s0 + chunk]
        ns = st_ + 1
        total = int(ns.sum().item())
        if total == 0:
            continue
        ray = torch.repeat_interleave(torch.arange(ns.numel(), device=dev), ns)
        start = torch.cumsum(ns, 0) - ns
        kk = torch.arange(total, device=dev) - start[ray]
        f = kk.to(torch.float64) / st_[ray].to(torch.float64)     # JS: k/steps（double 除法）
        rr = r_[ray] * f
        aa = ma + (a_[ray] - ma) * f
        # 格号用 int32 算（0..65535 放得下），bincount 再转 int64：省一半索引带宽，结果不变
        cc = torch.floor((rr + half) / cell).to(torch.int32)
        ww = torch.floor((half - aa) / cell).to(torch.int32)
        ok = (cc >= 0) & (cc < n) & (ww >= 0) & (ww < n)
        counts += torch.bincount((ww[ok] * n + cc[ok]).to(torch.int64), minlength=n * n)
    return torch.clamp(counts, max=cap).reshape(n, n).to(torch.uint8)


if __name__ == "__main__":
    # 自检入口：python bev_common.py --check-classes [--sensors-js PATH]
    # 非零退出码 = 类别表漂移（训练脚本 import 时也会跑同一段代码）。
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-classes", action="store_true")
    ap.add_argument("--sensors-js", default=None)
    a = ap.parse_args()
    if a.check_classes:
        p = a.sensors_js or sensors_js_path()
        got = verify_class_table(p)
        print(f"类别表一致 OK  {os.path.abspath(p)}")
        print(f"  {len(got)} 类: {got}")
        print(f"  py CLS_NAMES: {CLS_NAMES}")
    else:
        ap.print_help()

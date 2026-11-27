# optimize-ab.py — 效率优化的 A/B 台架：每个优化项一行，给出**延迟 + 逐类 IoU 绝对变化**。
#
# 为什么单开一个工具：check-latency.py 只测一个配置，优化项有七八个，需要一张可比较的表，
# 而且必须用**同一批帧、同一个 ckpt、同一套 IoU 口径**，否则数字没有意义。
#
# 用法：
#   python optimize-ab.py --ckpt model/bev10.pt --frames 200            # 跑默认矩阵（train 帧池）
#   python optimize-ab.py --ckpt model/bev10.pt --dir data/v4 --prefix te- tt-   # 测试集对比
#   python optimize-ab.py --verify-gate --frames 60                     # 只验门控等价性
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bev_common import (CLS_NAMES, N, load_shard, list_shards, direction_table,
                        occupancy_from_range, occupancy_evidence, decode_range, pillarize)

RANGE_BYTES, PAS_BYTES = 128 * 1024 * 2, N * N
FRAME_BYTES = RANGE_BYTES + 2 * PAS_BYTES

# 每个变体：名字 -> 传给服务的环境变量。base 必须排第一（其余项都跟它比）。
VARIANTS = [
    ("base(GPU)", {}),
    ("gpu_off(CPU)", {"BEV_GPU_PREP": "0"}),
    ("gpu_off+occ_off", {"BEV_GPU_PREP": "0", "BEV_OCC_FAST": "0"}),
    ("az512+GPU", {"BEV_AZ": "512"}),
    ("pillar_pts16+GPU", {"BEV_PILLAR_PTS": "16"}),
    ("pillar_quick+CPU", {"BEV_GPU_PREP": "0", "BEV_PILLAR_SORT": "quicksort"}),
    ("cudnn_bench+GPU", {"BEV_CUDNN_BENCH": "1"}),
]


def frames_of(spec, prefixes, need):
    root = spec if os.path.isdir(spec) else os.path.join(HERE, spec)
    shards = [root] if os.path.exists(os.path.join(root, "index.json")) else list_shards(root)
    if prefixes:
        shards = [d for d in shards if os.path.basename(d).startswith(tuple(prefixes))]
    out = [d for d in shards if load_shard(d)[0].get("classes") == CLS_NAMES]
    if not out:
        raise SystemExit(f"没有类别表匹配的分片：{spec} {prefixes}")
    return out


def verify_gate(shards, n_frames):
    """门控等价性：occupancy_evidence 必须与 occupancy_from_range(...) > 0 逐格相同。
    这是 BEV_OCC_FAST 默认开的依据 —— 不是"差不多"，是逐格相同。"""
    print("=== 门控等价性（occupancy_evidence vs occupancy_from_range > 0）===")
    tot = diff = 0
    for sh in shards:
        idx, mm = load_shard(sh)
        lidar = idx["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
        tab = direction_table(lidar)
        for m in idx["frames"][:max(0, n_frames)]:
            rng = np.frombuffer(mm[m["off"]:m["off"] + nch * az * 2].tobytes(),
                                dtype=np.uint16).reshape(nch, az)
            ev = occupancy_evidence(rng, tab, lidar)
            full = occupancy_from_range(rng, tab, lidar) > 0
            d = int((ev != full).sum())
            tot += ev.size; diff += d
            if d:
                print(f"  !! {os.path.basename(sh)} off={m['off']} 不一致 {d} 格")
            n_frames -= 1
            if n_frames <= 0:
                break
        if n_frames <= 0:
            break
    print(f"  逐格比较 {tot} 格，不一致 {diff} 格 -> {'PASS' if diff == 0 else 'FAIL'}")
    return diff == 0


def bench_pillar(shards, n_frames=40):
    """pillarize 的几种写法直接对拍（不等价就报出来，等价才比时间）。"""
    print("\n=== pillarize 变体：耗时与逐元素等价性 ===")
    idx, mm = load_shard(shards[0])
    lidar = idx["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    sam = []
    for m in idx["frames"][:n_frames]:
        rng = np.frombuffer(mm[m["off"]:m["off"] + nch * az * 2].tobytes(),
                            dtype=np.uint16).reshape(nch, az)
        sam.append(decode_range(rng, tab, lidar))
    def run(fn, n=6):
        fn(); ts = []
        for _ in range(n):
            t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
        return statistics.mean(ts) * 1e3
    base = [pillarize(p) for p in sam]
    print(f"  基线 max_pts=32            {run(lambda: [pillarize(p) for p in sam]):7.1f} ms/{len(sam)} 帧")
    for name, kw in [("max_pts=16", dict(max_pts=16)), ("min_pts=2", dict(min_pts=2)),
                     ("max_pts=16+min_pts=2", dict(max_pts=16, min_pts=2))]:
        var = [pillarize(p, **kw) for p in sam]
        same = sum(int((a[0].shape == b[0].shape and a[1].shape == b[1].shape and
                        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])))
                   for a, b in zip(base, var))
        print(f"  {name:22s} {run(lambda: [pillarize(p, **kw) for p in sam]):7.1f} ms/{len(sam)} 帧"
              f" | 与基线逐元素相同 {same}/{len(sam)}（不同 = 有精度代价）")


def run_variant(ckpt, spec, prefixes, frames, name, env_extra, port, label_suffix="", rep=0):
    a = [sys.executable, "check-latency.py", "--ckpt", ckpt, "--port", str(port),
         "--dir", spec, "--frames", str(frames), "--label", f"{name}{label_suffix}-r{rep}"]
    for k, v in env_extra.items():
        a += ["--env", f"{k}={v}"]
    log = os.path.join(HERE, "_smoke", f"ab-{name}{label_suffix}-r{rep}.log")
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run(a, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    p = os.path.join(HERE, "_smoke", f"latency-{name}{label_suffix}-r{rep}.json")
    if not os.path.exists(p):
        print(f"  !! {name} 没产出结果，见 {log}")
        return None
    return json.load(open(p, encoding="utf-8"))


def micro(shards, n_frames=40, reps=7):
    """在进程内直接对拍三个 CPU 环节（避开 HTTP/系统噪声），取中位数。
    端到端 A/B 的方差来自机器上别的进程，这里才是"这一项到底省了多少"的可靠答案。"""
    idx, mm = load_shard(shards[0])
    lidar = idx["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    rngs, pts = [], []
    for m in idx["frames"][:n_frames]:
        r = np.frombuffer(mm[m["off"]:m["off"] + nch * az * 2].tobytes(),
                          dtype=np.uint16).reshape(nch, az)
        rngs.append(r); pts.append(decode_range(r, tab, lidar))

    def med(fn):
        fn(); ts = []
        for _ in range(reps):
            t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1e3)
        return statistics.median(ts), statistics.median(ts) / len(rngs)

    print(f"\n=== 进程内微基准（{len(rngs)} 帧/次，中位数 {reps} 次；单位 ms/次 = ms/{len(rngs)}帧）===")
    rows = [
        ("decode_range f64", lambda: [decode_range(r, tab, lidar) for r in rngs]),
        ("decode_range f32", lambda: [decode_range(r, tab, lidar, f32=True) for r in rngs]),
        ("pillarize max_pts=32", lambda: [pillarize(p) for p in pts]),
        ("pillarize sort=quick", lambda: [pillarize(p, sort="quicksort") for p in pts]),
        ("pillarize max_pts=16", lambda: [pillarize(p, max_pts=16) for p in pts]),
        ("pillarize min_pts=2", lambda: [pillarize(p, min_pts=2) for p in pts]),
        ("occupancy_from_range(3 态)", lambda: [occupancy_from_range(r, tab, lidar) for r in rngs]),
        ("occupancy_evidence(门控用)", lambda: [occupancy_evidence(r, tab, lidar) for r in rngs]),
    ]
    out = {}
    for name, fn in rows:
        tot, per = med(fn)
        out[name] = per
        print(f"  {name:28s} {tot:8.1f} ms/次  = {per:6.2f} ms/帧")
    a = out["occupancy_from_range(3 态)"]; b = out["occupancy_evidence(门控用)"]
    print(f"  -> 门控省 {(a-b):.2f} ms/帧（{100*(a-b)/a:.0f}%），零精度代价（逐格相同，见 --verify-gate）")
    a = out["pillarize max_pts=32"]
    print(f"  -> pillar max_pts=16 省 {a-out['pillarize max_pts=16']:.2f} ms/帧；"
          f"min_pts=2 省 {a-out['pillarize min_pts=2']:.2f} ms/帧（两者都有精度代价，见 A/B 表）")
    a = out["decode_range f64"]; b = out["decode_range f32"]
    print(f"  -> decode float32 变化 {b-a:+.2f} ms/帧（负 = 更快）")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/bev10.pt")
    ap.add_argument("--dir", default="data/v4")
    ap.add_argument("--prefix", nargs="*", default=None, help="只挑这些前缀的分片（如 te- tt-）")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--verify-gate", action="store_true")
    ap.add_argument("--pillar-bench", action="store_true")
    ap.add_argument("--micro", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="只跑这些变体名")
    ap.add_argument("--reps", type=int, default=1, help="交错重复轮数，取中位数（抗机器噪声）")
    a = ap.parse_args()
    os.environ["BEV_LATENCY_PREFIX"] = ",".join(a.prefix or [])
    shards = frames_of(a.dir, a.prefix, a.frames)
    tag = "-" + ("".join(p.strip("-") for p in a.prefix)) if a.prefix else ""
    print(f"帧来源：{len(shards)} 个分片 {[os.path.basename(s) for s in shards][:6]}"
          f"{' ...' if len(shards) > 6 else ''}")
    if a.verify_gate:
        ok = verify_gate(shards, a.frames)
        return 0 if ok else 1
    if a.micro:
        micro(shards, min(a.frames, 40))
        return 0
    if a.pillar_bench:
        bench_pillar(shards)
    base = None
    rows = []
    port = 8900
    # 交错重复 N 轮：机器上别的进程会让单次测量漂 ±10%，交错取中位数才是可比的
    for rep in range(a.reps):
        for name, env in VARIANTS:
            if a.only and name not in a.only:
                continue
            port += 1
            res = run_variant(a.ckpt, a.dir, a.prefix, a.frames, name, env, port, tag, rep)
            if res is None:
                continue
            rows.append((name, env, res))
    if not rows:
        print("没有结果"); return 1
    # 每个变体取中位数
    agg = {}
    for name, env, r in rows:
        agg.setdefault(name, []).append(r)
    med_rows = []
    for name, env in VARIANTS:
        if name not in agg:
            continue
        rs = agg[name]
        m = dict(frames=rs[0]["frames"], label=name,
                 server_total_p50=statistics.median([x["server_total_p50"] for x in rs
                                                     if x["server_total_p50"] is not None]),
                 rtt_p50=statistics.median([x["rtt_p50"] for x in rs]),
                 rtt_p95=statistics.median([x["rtt_p95"] for x in rs]),
                 miou=(statistics.median([x["miou"] for x in rs]) if rs[0]["miou"] is not None else None),
                 iou=rs[0]["iou"])
        med_rows.append((name, env, m, len(rs)))
    rows = med_rows
    base = next((r for n, _, r, _ in rows if n.startswith("base")), (rows[0][2] if rows else None))
    if base is None:
        print("没有 base，无法比较"); return 1
    print(f"\n{'='*112}")
    print(f"效率优化 A/B（ckpt={os.path.basename(a.ckpt)}，{base['frames']} 帧，"
          f"帧池={'/'.join(a.prefix) if a.prefix else '全部'}，每变体 {a.reps} 轮取中位数，"
          f"base 服务端 total p50 {base['server_total_p50']:.0f} ms）")
    print(f"{'='*112}")
    hdr = (f"{'变体':<20}{'total p50':>10}{'RTT p50':>9}{'RTT p95':>9}{'吞吐':>8}"
           f"{'mIoU':>8}{'ΔmIoU':>9}{'Δdashed':>9}{'Δsolid':>9}{'Δvehicle':>9}")
    print(hdr); print("-" * len(hdr))
    nan = float("nan")
    for name, env, r, nrep in rows:
        b = r.get("iou") or {}
        bb = base.get("iou") or {}
        d = lambda k: (b.get(k, 0) - bb.get(k, 0)) if b else nan
        fps = 1000.0 / r["rtt_p50"] if r["rtt_p50"] else nan
        dmiou = (r["miou"] - base["miou"]) if (r.get("miou") is not None and base.get("miou") is not None) else nan
        print(f"{name:<20}{r['server_total_p50']:>10.1f}{r['rtt_p50']:>9.1f}{r['rtt_p95']:>9.1f}{fps:>8.2f}"
              f"{(r['miou'] if r.get('miou') is not None else nan):>8.4f}"
              f"{dmiou:>9.4f}{d('lane_dashed'):>9.4f}{d('lane_solid'):>9.4f}{d('vehicle'):>9.4f}")
    print("\n（吞吐 = 1/RTT p50，同步协议下的等效上限；Δ 列是相对 base 的**绝对** IoU 变化）")
    out = os.path.join(HERE, "_smoke", f"ab-summary{tag}.json")
    json.dump({n: r for n, _, r, _ in rows}, open(out, "w"), ensure_ascii=False, indent=1)
    print("结果已存", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())







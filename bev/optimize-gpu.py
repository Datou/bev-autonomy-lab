# optimize-gpu.py — GPU 预处理与 CPU 实现的**逐元素对拍**台架。
#
# 这是"能不能把预处理搬到 GPU"的准入测试：等价性不过关，性能再好也不能上。
#   decode_range_torch    vs decode_range            : 点集逐元素、逐位比较
#   pillarize_torch       vs pillarize               : coords/mask 必须逐元素相同、P 相同；
#                                                      feats 报 max|Δ|（fp32 末位噪声要给数字）
#   occupancy_evidence_torch vs occupancy_evidence   : 门控掩码必须逐格相同
# 用法：
#   python optimize-gpu.py --frames 24                 # 对拍（默认 data/v4 全部）
#   python optimize-gpu.py --frames 24 --prefix te- tt-
#   python optimize-gpu.py --bench --frames 30         # 只比 CPU/GPU 各环节耗时
import argparse, os, statistics, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bev_common import (CLS_NAMES, N, G, HALF, OCC_STEP, load_shard, list_shards, direction_table,
                        decode_range, pillarize, occupancy_evidence, decode_range_torch,
                        pillarize_torch, occupancy_evidence_torch)


def shards_of(spec, prefixes):
    root = spec if os.path.isdir(spec) else os.path.join(HERE, spec)
    ss = [root] if os.path.exists(os.path.join(root, "index.json")) else list_shards(root)
    if prefixes:
        ss = [d for d in ss if os.path.basename(d).startswith(tuple(prefixes))]
    ss = [d for d in ss if load_shard(d)[0].get("classes") == CLS_NAMES]
    if not ss:
        raise SystemExit(f"没有类别表匹配的分片：{spec} {prefixes}")
    return ss


def frames(ss, n):
    for sh in ss:
        idx, mm = load_shard(sh)
        nch, az = idx["lidar"]["channels"], idx["lidar"]["azimuths"]
        for m in idx["frames"]:
            yield sh, idx, mm, m, nch, az
            n -= 1
            if n <= 0:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/v4")
    ap.add_argument("--prefix", nargs="*", default=None)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    ss = shards_of(a.dir, a.prefix)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备 {dev} | 分片 {len(ss)} 个 | 对拍 {a.frames} 帧")
    if dev != "cuda":
        raise SystemExit("没有 CUDA，无法对拍")

    n_dec = n_coord = n_mask = n_p = n_gate = 0
    fmax = 0.0
    fmax_ch = [0.0] * 7
    n_pt = 0
    worst = None
    t = {k: [] for k in ("cpu_decode", "gpu_decode", "cpu_pillar", "gpu_pillar", "cpu_occ", "gpu_occ")}
    for sh, idx, mm, m, nch, az in frames(ss, a.frames):
        rng = np.frombuffer(mm[m["off"]:m["off"] + nch * az * 2].tobytes(),
                            dtype=np.uint16).reshape(nch, az)
        lidar = idx["lidar"]
        tab = direction_table(lidar)
        tab_t = torch.from_numpy(np.ascontiguousarray(tab)).to(dev)                 # float64 表（占据用）
        rng_t = torch.from_numpy(np.ascontiguousarray(rng)).to(dev)

        # ---- decode ----
        t0 = time.perf_counter(); pc = decode_range(rng, tab, lidar, f32=True); t["cpu_decode"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); pg = decode_range_torch(rng_t, tab_t, lidar, f32=True).cpu().numpy(); t["gpu_decode"].append(time.perf_counter() - t0)
        if pc.shape == pg.shape and np.array_equal(pc, pg):
            n_dec += 1
        else:
            print(f"  !! decode 不一致 {os.path.basename(sh)} off={m['off']} shape {pc.shape}/{pg.shape}")

        # ---- pillarize ----
        t0 = time.perf_counter(); cc, fc, mc = pillarize(pc); t["cpu_pillar"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        pts_t = torch.from_numpy(np.ascontiguousarray(pc)).to(dev)
        cg, fg, mg = pillarize_torch(pts_t)
        cg, fg, mg = cg.cpu(), fg.cpu(), mg.cpu()
        torch.cuda.synchronize()
        t["gpu_pillar"].append(time.perf_counter() - t0)
        ok_c = torch.equal(cc, cg)
        ok_m = torch.equal(mc, mg)
        ok_p = cc.shape[0] == cg.shape[0]
        d = (fc - fg).abs().max().item() if fc.numel() else 0.0
        fmax = max(fmax, d)
        if fc.shape == fg.shape:
            for ch in range(7):
                fmax_ch[ch] = max(fmax_ch[ch], (fc[:, :, ch] - fg[:, :, ch]).abs().max().item())
            n_pt += fc[:, :, 6].numel()
        n_coord += int(ok_c); n_mask += int(ok_m); n_p += int(ok_p)
        if not (ok_c and ok_m and ok_p):
            worst = (os.path.basename(sh), m["off"], cc.shape, cg.shape, ok_c, ok_m)
            print(f"  !! pillar 不一致 {worst}")

        # ---- 占据证据 ----
        t0 = time.perf_counter(); ec = occupancy_evidence(rng, tab, lidar); t["cpu_occ"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); eg = occupancy_evidence_torch(rng_t, tab_t, lidar).cpu().numpy(); t["gpu_occ"].append(time.perf_counter() - t0)
        if np.array_equal(ec, eg):
            n_gate += 1
        else:
            print(f"  !! 占据证据不一致 {os.path.basename(sh)} off={m['off']} 差 {int((ec != eg).sum())} 格")

    n = a.frames
    print(f"\n=== 等价性（{n} 帧真实数据）===")
    print(f"  decode_range     逐位相同 {n_dec}/{n}          {'PASS' if n_dec == n else 'FAIL'}")
    print(f"  pillarize coords 逐元素相同 {n_coord}/{n}      {'PASS' if n_coord == n else 'FAIL'}")
    print(f"  pillarize mask   逐元素相同 {n_mask}/{n}       {'PASS' if n_mask == n else 'FAIL'}")
    print(f"  pillar 数 P      相同 {n_p}/{n}                {'PASS' if n_p == n else 'FAIL'}")
    print(f"  feats max|Δ|     {fmax:.3e}（逐通道: " +
          " ".join(f"{v:.1e}" for v in fmax_ch) + "）")
    print(f"  occupancy_evidence 逐格相同 {n_gate}/{n}       {'PASS' if n_gate == n else 'FAIL'}")
    ok = (n_dec == n and n_coord == n and n_mask == n and n_p == n and n_gate == n)
    print("PASS" if ok else "FAIL")
    if a.bench:
        print(f"\n=== 各环节 CPU vs GPU（{n} 帧，中位数）===")
        for k in ("decode", "pillar", "occ"):
            c = statistics.median(t[f"cpu_{k}"]) * 1e3
            g = statistics.median(t[f"gpu_{k}"]) * 1e3
            print(f"  {k:8s} CPU {c:7.2f} ms/帧 | GPU {g:7.2f} ms/帧（含回读） | 变化 {g-c:+.2f} ms")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())




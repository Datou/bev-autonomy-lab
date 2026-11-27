# test-pillarize.py — 新旧 pillar 实现对拍：必须逐元素完全相等，否则训练数据就被换了。
import time, sys
import numpy as np
import torch
from bev_common import (G, N, HALF, load_shard, direction_table, frame_points, pillarize)

def pillarize_ref(pts, max_pts=32, max_pillars=20000):
    """优化前的实现（原样保留，仅用于对拍）。"""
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
    uniq, inv = np.unique(r * N + c, return_inverse=True)
    if uniq.size > max_pillars:
        cnt = np.bincount(inv)
        keep = np.argsort(-cnt)[:max_pillars]
        m = np.isin(inv, keep)
        c, r, p, inv = c[m], r[m], p[m], inv[m]
        uniq, inv = np.unique(r * N + c, return_inverse=True)
    P = uniq.size
    sums = np.zeros((P, 4), np.float64)
    np.add.at(sums, inv, p)
    mean = sums / np.bincount(inv)[:, None]
    order = np.argsort(inv, kind="stable")
    inv_s, p_s = inv[order], p[order]
    start = np.searchsorted(inv_s, np.arange(P))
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
    coords = np.stack([(uniq // N).astype(np.int64), (uniq % N).astype(np.int64)], axis=1)
    return torch.from_numpy(coords), torch.from_numpy(feats), torch.from_numpy(msk)

idx, mm = load_shard("data/train")
lidar = idx["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
tab = direction_table(lidar)
frames = idx["frames"][:5]
t_new = t_ref = 0.0
bad = 0
for m in frames:
    pts = frame_points(mm, m, tab, lidar, nch, az)
    s = time.perf_counter(); a = pillarize_ref(pts); t_ref += time.perf_counter() - s
    s = time.perf_counter(); b = pillarize(pts);     t_new += time.perf_counter() - s
    same = (a[0].shape == b[0].shape and torch.equal(a[0], b[0])
            and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
    if not same:
        bad += 1
        print(f"  不一致! pts={pts.shape[0]} ref/coords={tuple(a[0].shape)} new/coords={tuple(b[0].shape)}")
        if a[0].shape == b[0].shape:
            print("   coords 相等:", torch.equal(a[0], b[0]), " feats 最大差:", float((a[1]-b[1]).abs().max()))
print(f"{len(frames)} 帧对拍: 不一致 {bad} 帧")
print(f"耗时: 旧 {1000*t_ref/len(frames):.0f} ms/帧 | 新 {1000*t_new/len(frames):.0f} ms/帧 | 加速 {t_ref/max(1e-9,t_new):.1f}x")
print(f"每步(8 帧)预处理: 旧 {8000*t_ref/len(frames):.0f} ms -> 新 {8000*t_new/len(frames):.0f} ms")
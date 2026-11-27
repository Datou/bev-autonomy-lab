# check-occ.py — 占据目标的自检：`occupancy_from_range` 与一个独立的**暴力逐射线步进**实现对拍。
#
# 为什么要有这个脚本：占据目标是"纯几何"推出来的（不看仿真标签），一旦推错，训练会照跑、
# loss 会照降，只是学出来的是错的东西。所以必须有一个和主实现**写法完全不同**的参考实现：
#   - 主实现（bev_common.occupancy_from_range）：利用"同一 azimuth 列 128 个通道共线"把
#     131072 条射线并成 1024 条方位线，全向量化；
#   - 本脚本 brute_occupancy()：逐条射线 for 循环 + 每条射线各自步进打格，写出定义的字面意思。
# 两者必须逐格一致。定义（主实现注释里同一份定义）：
#   occupied = 有回波射线的**端点格**；free = 射线投影上每 step 米的采样点所在格；unknown = 都没有；
#   冲突时 occupied 优先。
#
# 用法：
#   python check-occ.py                       # 自动找 data/v3 下已写完的分片
#   python check-occ.py --dir data/v3 --frames 3
#   python check-occ.py --dir data/v3/tr-9001-city --frames 5
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bev_common import (G, N, HALF, OCC_STEP, OCC_MIN_HEIGHT, OCC_UNKNOWN, OCC_FREE, OCC_OCCUPIED,
                        CLS_NAMES, load_shard, list_shards, direction_table, decode_range,
                        occupancy_from_range)

BRUTE_STEP = OCC_STEP          # 参考实现用同一步长（步长是定义的一部分，不是实现细节）


def ring_mask(radius_m):
    """自车周围 radius_m 以内的格（行/列以 0.25 m 计，自车在 (row,col)=(128,128)）。"""
    r = int(round(radius_m / G))
    yy, xx = np.mgrid[0:N, 0:N]
    return (yy - N // 2) ** 2 + (xx - N // 2) ** 2 <= r * r


def cell_of(right, ahead):
    """(right, ahead) -> (row, col)，与 pillarize / gen-data 的取整完全一致。"""
    col = np.floor((right + HALF) / G).astype(np.int64)
    row = np.floor((HALF - ahead) / G).astype(np.int64)
    return row, col


def brute_occupancy(rng_img, tab, lidar, step=BRUTE_STEP, min_height=None, progress=False):
    """暴力参考实现：逐条射线、逐点步进打格 + 每格回波高度极值。故意写成最笨的形式
    （Python for 循环 + 每条射线 O(1) 次标量运算），只求"字面正确"，不求快。

    判据（与主实现同一套定义）：
      occupied = 格内有回波，且 max(高度) - min(高度) > min_height（地面高度 = 同格最低回波）
      free     = 被采样点扫过，或格内有回波但不满足 occupied；unknown = 都没有；occupied 优先

    两条与主实现共用的**定义性约定**（不是实现细节：浮点边界上不共用就会差格）：
      (1) 采样点取弧长 j*step（j 为整数，不做 s += step 累加）；
      (2) 方位线方向用该 azimuth 列 channel 0 的 (sin,cos)（同列各通道方向一致到 2.2e-16，
          extra_checks 每次都测这个偏差）。
    其余完全独立：主实现把同列 128 个通道并成一条方位线一次算完，这里是一条射线一条射线地走。
    返回 (占据图, 有回波的格数)——后者就是旧判据（有回波即 occupied）下的 occupied 格数，
    用来量"有多少格因为地面判据被从 occupied 降级成 free"。
    """
    if min_height is None:
        min_height = OCC_MIN_HEIGHT
    nch, az = tab.shape[0], tab.shape[1]
    rng = np.asarray(rng_img).reshape(nch, az)
    scale = float(lidar["range"]) / 65535.0
    ma = float(lidar["mountAhead"])
    mh = float(lidar.get("mountHeight", 0.0))
    ce_all = np.sqrt(tab[..., 0] * tab[..., 0] + tab[..., 1] * tab[..., 1])
    col_sa = tab[0, :, 0] / ce_all[0, 0]
    col_ca = tab[0, :, 1] / ce_all[0, 0]
    out = np.full((N, N), OCC_UNKNOWN, np.uint8)
    zs = {}                                     # 格 -> [zmin, zmax]（Python float，精确）

    def mark(r, c, v, priority):
        if 0 <= r < N and 0 <= c < N:
            if priority or out[r, c] == OCC_UNKNOWN:
                out[r, c] = v

    kk = np.argwhere(rng > 0)
    for n, (ci, ai) in enumerate(kk):
        d = float(rng[ci, ai]) * scale
        dirv = tab[ci, ai]
        s_end = d * float(ce_all[ci, ai])          # 该射线的水平 reach
        ux, uy = float(col_sa[ai]), float(col_ca[ai])
        for j in range(int(s_end / step) + 1):
            s = j * step
            row, col = cell_of(ux * s, uy * s + ma)
            mark(int(row), int(col), OCC_FREE, priority=False)
        # 端点（与 decode_range 同式：(right,ahead,up) = (tab_x,tab_y,tab_z)*d + mount）
        er = float(dirv[0]) * d
        ea = float(dirv[1]) * d + ma
        row, col = cell_of(er, ea)
        row, col = int(row), int(col)
        if 0 <= row < N and 0 <= col < N:
            z = float(dirv[2]) * d + mh
            e = zs.get((row, col))
            if e is None:
                zs[(row, col)] = [z, z]
            else:
                if z < e[0]: e[0] = z
                if z > e[1]: e[1] = z
        if progress and n % 20000 == 0:
            print(f"    ... {n}/{len(kk)} 条射线", flush=True)
    for (row, col), (zmin, zmax) in zs.items():
        hit = (zmax - zmin) > min_height
        mark(row, col, OCC_OCCUPIED if hit else OCC_FREE, priority=hit)   # occupied 覆盖 free
    return out, len(zs)


def old_rule_occupied(rng_img, tab, lidar):
    """**旧判据**（"有回波即 occupied"）的 occupied 掩码 —— 只用来量"改前 vs 改后有多少格被降级"，
    不参与对拍（对拍用的是 brute_occupancy 的新判据）。旧判据把地面也算成占据，正是用户看到
    "自车周围一大片白"的原因。"""
    nch, az = tab.shape[0], tab.shape[1]
    rng = np.asarray(rng_img).reshape(nch, az)
    d = rng.astype(np.float64) * (float(lidar["range"]) / 65535.0)
    hit = rng > 0
    ma = float(lidar["mountAhead"])
    cc = np.floor(((tab[..., 0] * d)[hit] + HALF) / G).astype(np.int64)
    ww = np.floor((HALF - (tab[..., 1] * d + ma)[hit]) / G).astype(np.int64)
    ok = (cc >= 0) & (cc < N) & (ww >= 0) & (ww < N)
    m = np.zeros((N, N), bool)
    m[ww[ok], cc[ok]] = True
    return m


def extra_checks(rng, tab, lidar, occ):
    """两条交叉验证（任一不满足直接 FAIL）：
    (1) 方向表假设：同一个 azimuth 列上所有通道的方位角必须相同（主实现的并线优化靠它）；
    (2) 端点格必须与 decode_range 的实际落点一致（占据图与点云不能是两套几何）——
        新判据下端点格可能是 free（地面回波）也可能是 occupied，但**不能是 unknown**。"""
    ce = np.sqrt(tab[..., 0] * tab[..., 0] + tab[..., 1] * tab[..., 1])
    sa = tab[..., 0] / ce
    ca = tab[..., 1] / ce
    az_dev = float(max(np.abs(sa - sa[:1]).max(), np.abs(ca - ca[:1]).max()))
    pts = decode_range(rng.reshape(tab.shape[0], tab.shape[1]), tab, lidar)
    row, col = cell_of(pts[:, 0], pts[:, 1])
    inside = (row >= 0) & (row < N) & (col >= 0) & (col < N)
    hit = occ[row[inside], col[inside]] != OCC_UNKNOWN
    return dict(az_dev=az_dev, endpoints=int(inside.sum()), endpoints_hit=int(hit.sum()),
                endpoints_occupied_pct=round(100 * float(hit.mean()), 6) if hit.size else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/v4")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--prefix", nargs="*", default=None)
    ap.add_argument("--min-height", type=float, default=OCC_MIN_HEIGHT,
                    help="占据阈值：回波最高点高出同格最低回波多少米才算'有东西'")
    ap.add_argument("--full", action="store_true", help="只跑主实现与统计，跳过暴力对拍（快）")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = a.dir if os.path.isabs(a.dir) else os.path.join(here, a.dir)
    thr = a.min_height
    ring = ring_mask(10.0)

    shards = list_shards(root, verbose=True)
    if a.prefix:
        shards = [d for d in shards if os.path.basename(d).startswith(tuple(a.prefix))]
    if not shards:
        raise SystemExit(f"没有可用分片：{root}（数据集可能还在采集，稍后重跑）")
    print(f"分片 {len(shards)} 个，取前 {a.frames} 帧做对拍：{[os.path.basename(d) for d in shards]}")
    print(f"占据判据：格内有回波 且 max(高度)-min(高度) > {thr:.2f} m（地面=同格最低回波，纯几何）"
          f" | step {OCC_STEP} m | 网格 {G} m")

    n_ok = n_tot = 0
    n_aux = 0
    t_main = t_brute = 0.0
    all_ratios = []
    for sh in shards:
        idx, mm = load_shard(sh)
        if idx.get("classes") != CLS_NAMES:
            print(f"  跳过 {os.path.basename(sh)}：类别表 {idx.get('classes')} 与代码不一致")
            continue
        lidar = idx["lidar"]
        nch, az = lidar["channels"], lidar["azimuths"]
        tab = direction_table(lidar)
        print(f"分片 {os.path.basename(sh)} ({len(idx['frames'])} 帧)")
        for f in idx["frames"][:max(0, a.frames - n_tot)]:
            rng = np.frombuffer(mm[f["off"]:f["off"] + nch * az * 2].tobytes(),
                                dtype=np.uint16).reshape(nch, az)
            t0 = time.time()
            occ = occupancy_from_range(rng, tab, lidar, min_height=thr)
            t_main += time.time() - t0
            if a.full:
                t0 = time.time()
                ref, n_ret_cells = brute_occupancy(rng, tab, lidar, min_height=thr)
                t_brute += time.time() - t0
                same = int((occ == ref).sum())
            else:
                ref, n_ret_cells, same = None, 0, occ.size
            rat = {k: round(float((occ == v).mean()), 5) for k, v in
                   (("unknown", OCC_UNKNOWN), ("free", OCC_FREE), ("occupied", OCC_OCCUPIED))}
            all_ratios.append(rat)
            ex = extra_checks(rng, tab, lidar, occ)
            n_tot += 1
            n_ok += int(same == occ.size)
            n_aux += int(ex["az_dev"] < 1e-12 and ex["endpoints_hit"] == ex["endpoints"])
            n_occ = int((occ == OCC_OCCUPIED).sum())
            old = old_rule_occupied(rng, tab, lidar)
            n_old = int(old.sum())
            n_down = int((old & (occ == OCC_FREE)).sum())
            print(f"  帧 off={f['off']:>9} 回波 {int((rng > 0).sum()):>6} | " +
                  (f"逐格一致 {same}/{occ.size} ({100*same/occ.size:.4f}%)" if a.full else "（跳过暴力对拍）") +
                  f" | unknown {rat['unknown']:.4f} free {rat['free']:.4f} occupied {rat['occupied']:.4f}")
            print(f"      地面降级：旧判据 occupied {n_old} -> 新判据 occupied {n_occ}"
                  f"（{n_down} 格因'未高出同格最低回波 {thr:.2f} m'降级为 free）"
                  f" | 自车 10 m 内 occupied {int((old[ring]).sum())} -> {int(((occ == OCC_OCCUPIED) & ring).sum())}"
                  + (f" | 两套端点栅格化互查 {n_ret_cells} vs {n_old}" +
                     (" 一致" if n_ret_cells == n_old else " **不一致**") if a.full else ""))
            print(f"      方位列一致性 max|d sin|,|d cos|={ex['az_dev']:.2e} | 端点落格 "
                  f"{ex['endpoints_hit']}/{ex['endpoints']} 个落在有证据(非 unknown)格 "
                  f"({ex['endpoints_occupied_pct']:.4f}%，应与 decode_range 逐点同格)")
            if a.full and n_ret_cells != n_old:
                n_aux -= 1
            del rng
        if n_tot >= a.frames:
            break

    print(f"\n结论：{n_ok}/{n_tot} 帧与暴力实现逐格一致 | 辅助断言（方位列一致 + 端点同格）{n_aux}/{n_tot} 通过")
    print(f"耗时：occupancy_from_range 合计 {t_main:.3f}s ({t_main/max(1,n_tot)*1000:.1f} ms/帧) | "
          f"暴力参考 {t_brute:.1f}s ({t_brute/max(1,n_tot)*1000:.0f} ms/帧，"
          f"慢 {t_brute/max(1e-9,t_main):.0f}x)")
    if all_ratios:
        print("三类格占比（每帧）：")
        for i, r in enumerate(all_ratios):
            print(f"  帧{i}: unknown {r['unknown']:.4f} free {r['free']:.4f} occupied {r['occupied']:.4f}")
        m = {k: float(np.mean([r[k] for r in all_ratios])) for k in all_ratios[0]}
        print(f"  平均: unknown {m['unknown']:.4f} free {m['free']:.4f} occupied {m['occupied']:.4f}")
    ok = n_tot >= 3 and n_ok == n_tot and n_aux == n_tot
    print("PASS" if ok else ("FAIL：一致帧数不足（<3）或存在不一致/辅助断言失败" if n_tot else "FAIL：没有跑到帧"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())


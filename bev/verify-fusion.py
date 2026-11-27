# verify-fusion.py — 验证"同 tick 双模态"数据：格式、图像有效性、跨模态一致性。
#
# 跨模态一致性的正确判据（"回波落点处梯度均值"那一版是错的：53% 的回波落在平整地面上，
# 平表面在图像里本来就没梯度，均值被平表面淹没）：
#   用**深度边缘**。同一方位、相邻通道的两点若距离跳变 > 2m，那是物体轮廓；把它们投到图像上，
#   连线处的图像梯度应显著高于"连续表面"对照组。这是 LiDAR-相机标定校验的标准做法。
import json, sys
import numpy as np
from PIL import Image
from bev_common import N, direction_table, decode_range

d = sys.argv[1] if len(sys.argv) > 1 else "data/fusion-probe"
idx = json.load(open(d + "/index.json"))
lidar = idx["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
cam = idx["camera"]; tab = direction_table(lidar)
FLAT = tab.reshape(-1, 3)
mm = np.memmap(d + "/frames.bin", dtype=np.uint8, mode="r")
print(f"{d}: {len(idx['frames'])} 帧 | 相机 {cam['w']}x{cam['h']} fov {cam['fov']}°")
f = (cam["h"] / 2) / np.tan(np.deg2rad(cam["fov"]) / 2)
cx, cy = cam["w"] / 2, cam["h"] / 2
print(f"焦距 {f:.1f} px | 主点 ({cx:.0f},{cy:.0f})")

edge_g, flat_g, edge_n, flat_n = [], [], 0, 0
top_b, bot_b = [], []
for fr in idx["frames"][:8]:
    off = fr["off"]
    rng = np.frombuffer(mm[off:off + nch * az * 2].tobytes(), dtype=np.uint16).reshape(nch, az)
    pts = decode_range(rng, tab, lidar)                      # 稀疏命中点 (right,ahead,up,d)
    k = np.nonzero(rng.ravel())[0]
    ch, az_i = k // az, k % az
    img = np.asarray(Image.open(d + "/" + fr["img"]).convert("L"), dtype=np.float32)
    gx = np.zeros_like(img); gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    grad = np.hypot(gx, gy)
    top_b.append(img[: cam["h"] // 3].mean()); bot_b.append(img[-cam["h"] // 3:].mean())
    pr = pts[:, 0] + 0.3; pa = pts[:, 1] - 0.15; pu = pts[:, 2] - 1.27   # 相机在 ego 帧 (-0.3, +0.15, 1.27)
    X = cx + f * pr / np.where(pa > 0.1, pa, np.nan)          # right 为正 -> 图像 x 增大
    Y = cy - f * pu / np.where(pa > 0.1, pa, np.nan)
    d2 = pts[:, 3]
    order = np.lexsort((ch, az_i))
    s_az, s_ch, s_i = az_i[order], ch[order], order
    pair = (s_az[1:] == s_az[:-1]) & (np.abs(s_ch[1:] - s_ch[:-1]) == 1)
    i0, i1 = s_i[:-1][pair], s_i[1:][pair]
    for a0, a1 in zip(i0, i1):
        x0, y0, x1, y1 = X[a0], Y[a0], X[a1], Y[a1]
        if not (np.isfinite(x0) and np.isfinite(y0) and np.isfinite(x1) and np.isfinite(y1)):
            continue
        if not (0 <= x0 < cam["w"] and 0 <= x1 < cam["w"] and 0 <= y0 < cam["h"] and 0 <= y1 < cam["h"]):
            continue
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        if n > 80:
            continue
        xs = np.linspace(x0, x1, n).astype(int).clip(1, cam["w"] - 2)
        ys = np.linspace(y0, y1, n).astype(int).clip(1, cam["h"] - 2)
        g = float(grad[ys, xs].max())
        jump = abs(d2[a1] - d2[a0])
        if jump > 2.0:
            edge_g.append(g); edge_n += 1
        elif jump < 0.2:
            flat_g.append(g); flat_n += 1
print(f"\n朝向自检（天空应在上、路面在下）：上 1/3 平均亮度 {np.mean(top_b):.1f}，下 1/3 {np.mean(bot_b):.1f}")
if edge_g:
    e, fl = np.array(edge_g), np.array(flat_g)
    print("\n跨模态一致性（深度边缘 vs 连续表面，图像梯度沿连线最大值）:")
    print(f"  深度跳变 >2m（物体轮廓） {edge_n:6d} 对: 均值 {e.mean():6.2f} 中位数 {np.median(e):6.2f}")
    print(f"  连续表面    <0.2m        {flat_n:6d} 对: 均值 {fl.mean():6.2f} 中位数 {np.median(fl):6.2f}")
    print(f"  比值 {e.mean()/max(1e-6, fl.mean()):.2f}x")
    print(f"  深度边缘处梯度 > 连续表面 90 分位的比例: {100*(e > np.percentile(fl, 90)).mean():.1f}%")
else:
    print("  没有可用的深度边缘对")
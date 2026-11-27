# check-light-selector.py — 换个"选哪盏灯亮"的判据：
#   旧规则：argmax(1 - P(off))，即让网络自己说哪盏亮 -> 全灭组 55% 误上色（网络给每盏都打了不低的亮分）。
#   新规则：用**图像本身**选（亮灯亮度/饱和度远高于灭灯），再让 CNN 只负责颜色；
#           并且要求绝对亮度超过阈值才认为"有灯亮着"，否则报"判不出"。
# 亮灯的渲染色是 #f0836b / #f4cb69 / #afdf92，灭灯是 #34483e —— 亮度差是数量级的，这一条本来就是物理事实。
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from light_common import LIGHT_LABELS, LIGHT_CROP, load_light
idx = json.load(open(os.path.join(HERE, "data", "lights", "index.json")))
N, CROP, frames = idx["count"], idx["crop"], idx["frames"]
X = np.memmap(os.path.join(HERE, "data", "lights", "crops.bin"), dtype=np.uint8, mode="r", shape=(N, CROP, CROP, 3))
y = np.array([LIGHT_LABELS.index(f["label"]) for f in frames])
seed = np.array([f["seed"] for f in frames])
te = np.where(np.isin(seed, [9003, 9004, 9005, 9006]))[0]
xa = np.asarray(X[te]).astype(np.float32)
x = torch.from_numpy(xa / 255).permute(0, 3, 1, 2).contiguous()
net, _ = load_light(os.path.join(HERE, "model", "light.pt"), "cpu")
with torch.no_grad():
    P = torch.cat([net(x[i:i+512]).softmax(1) for i in range(0, x.shape[0], 512)]).numpy()
yt = y[te]
# 窗口中心 8x8 的亮度 + 饱和度（避开边缘的背景像素）
c = CROP // 2; core = xa[:, c-4:c+4, c-4:c+4, :]
lum = core.mean(axis=(1, 2, 3))
mx = core.max(axis=3); mn = core.min(axis=3)
sat = ((mx - mn) / np.maximum(mx, 1e-3)).mean(axis=(1, 2))
score = lum * (0.3 + sat)                       # 亮 + 有色
print("亮灯样本 score 分布: p05 %.1f p50 %.1f | 灭灯样本: p50 %.1f p95 %.1f" % (
    np.percentile(score[yt != 3], 5), np.percentile(score[yt != 3], 50),
    np.percentile(score[yt == 3], 50), np.percentile(score[yt == 3], 95)))
key = np.array([f"{frames[i]['seed']}|{frames[i]['node']}|{frames[i]['t']}|{frames[i]['px']}|{frames[i]['py']}" for i in te])
groups = {}
for j, k in enumerate(key): groups.setdefault(k, []).append(j)

for gate in [0, 20, 30, 40, 50, 60]:
    cross = miss = ok = nLit = alloff = fp = 0
    for k, js in groups.items():
        pick = max(js, key=lambda j: score[j])
        if score[pick] < gate: pick = None
        lit = [j for j in js if yt[j] != 3]
        if lit:
            nLit += 1
            if pick is None: miss += 1
            elif int(P[pick].argmax()) == yt[lit[0]]: ok += 1
            else: cross += 1
        else:
            alloff += 1; fp += (pick is not None)
    print(f"亮度门禁 {gate:2d}: 亮灯组 {nLit} 判对 {ok} ({ok/max(1,nLit):.4f}) 跨色 {cross} 漏检 {miss} | "
          f"全灭组 {alloff} 误上色 {fp} ({fp/max(1,alloff):.3f})")
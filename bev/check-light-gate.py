# check-light-gate.py — 55% 的"全灭组误上色"能不能用**几何门禁**压掉：
# 灯头是刚性三灯堆叠，如果亮着那盏不在框内/太小，另外两盏多半也不满足 -> 要求"三个灯位都裁到"。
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
x = torch.from_numpy(np.asarray(X[te]).astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous()
net, _ = load_light(os.path.join(HERE, "model", "light.pt"), "cpu")
with torch.no_grad():
    P = torch.cat([net(x[i:i+512]).softmax(1) for i in range(0, x.shape[0], 512)]).numpy()
yt = y[te]
key = np.array([f"{frames[i]['seed']}|{frames[i]['node']}|{frames[i]['t']}|{frames[i]['px']}|{frames[i]['py']}" for i in te])
groups = {}
for j, k in enumerate(key): groups.setdefault(k, []).append(j)

for need in [1, 3]:
    for th in [0.5, 0.6]:
        cross = miss = ok = nLit = alloff = fp = skipped = 0
        for k, js in groups.items():
            if len(js) < need: skipped += 1; continue
            s = sorted(((1 - P[j, 3], j) for j in js), reverse=True)
            pick = s[0][1] if s[0][0] >= th else None
            lit = [j for j in js if yt[j] != 3]
            if lit:
                nLit += 1
                if pick is None: miss += 1
                elif int(P[pick].argmax()) == yt[lit[0]]: ok += 1
                else: cross += 1
            else:
                alloff += 1; fp += (pick is not None)
        print(f"要求裁到 {need} 个灯位, 阈值 {th}: 亮灯组 {nLit} 判对 {ok} ({ok/max(1,nLit):.4f}) 跨色 {cross} 漏检 {miss} | "
              f"全灭组 {alloff} 误上色 {fp} ({fp/max(1,alloff):.3f}) | 因门禁跳过 {skipped} 组")
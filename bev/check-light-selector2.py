# 用"最亮像素/最大饱和度"选哪盏灯亮，再用 CNN 判它的颜色。
# 上一版用 8x8 均值 -> 灯只有 ~5 个像素，被背景淹没 -> 亮/灭分不开。灯是自发光的，最亮像素才是判据。
import json, os, sys
import numpy as np, torch
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from light_common import LIGHT_LABELS, LIGHT_CROP, load_light
idx = json.load(open(os.path.join(HERE, "data", "lights", "index.json")))
N, CROP, frames = idx["count"], idx["crop"], idx["frames"]
seen = set(); keep = []
for i, f in enumerate(frames):
    k = (f["seed"], f["node"], f["approach"], f["idx"], f["t"], f["px"], f["py"])
    if k in seen: continue
    seen.add(k); keep.append(i)
keep = np.array(keep); F = [frames[k] for k in keep]
X = np.memmap(os.path.join(HERE, "data", "lights", "crops.bin"), dtype=np.uint8, mode="r", shape=(N, CROP, CROP, 3))
y = np.array([LIGHT_LABELS.index(f["label"]) for f in F]); seed = np.array([f["seed"] for f in F])
te = np.where(np.isin(seed, [9003, 9004, 9005, 9006]))[0]
xa = np.asarray(X[keep[te]]).astype(np.float32)
x = torch.from_numpy(xa / 255).permute(0, 3, 1, 2).contiguous()
net, _ = load_light(os.path.join(HERE, "model", "light.pt"), "cpu")
with torch.no_grad():
    P = torch.cat([net(x[i:i+512]).softmax(1) for i in range(0, x.shape[0], 512)]).numpy()
yt = y[te]; Ft = [F[i] for i in te]
lum = xa.mean(3); mx = xa.max(3); mn = xa.min(3)
sat = (mx - mn) / np.maximum(mx, 1e-3)
feat = {
    "最亮像素": lum.max(axis=(1, 2)),
    "最亮像素x饱和度": (lum * sat).max(axis=(1, 2)),
    "前5亮像素均值": np.sort(lum.reshape(len(te), -1), axis=1)[:, -5:].mean(1),
    "CNN的1-P(off)": 1 - P[:, 3],
}
key = [f"{f['seed']}|{f['node']}|{f['approach']}|{f['t']}|{round(f['dist']/4)}" for f in Ft]
groups = defaultdict(list)
for j, k in enumerate(key): groups[k].append(j)
print(f"测试集 {len(te)} 张 / {len(groups)} 组")
print(f"亮灯样本 vs 灭灯样本的特征分布（中位数）:")
for n, v in feat.items():
    print(f"  {n:>16s}: 亮 p05 {np.percentile(v[yt!=3],5):7.1f}  p50 {np.percentile(v[yt!=3],50):7.1f} | 灭 p50 {np.percentile(v[yt==3],50):7.1f}  p95 {np.percentile(v[yt==3],95):7.1f}")
print()
for n, v in feat.items():
    for gate in [0.0, 0.25, 0.35, 0.45]:
        ok = cross = miss = bad = 0; nlit = 0
        for k, js in groups.items():
            pick = max(js, key=lambda j: v[j])
            if v[pick] < gate: pick = None
            litc = [j for j in js if yt[j] != 3]
            if not litc: continue
            nlit += 1; truth = yt[litc[0]]
            if pick is None: miss += 1
            elif int(P[pick].argmax()) == truth: ok += 1
            else: cross += 1
        print(f"{n:>16s} 门禁 {gate:.2f}: 判对 {ok}/{nlit} = {ok/max(1,nlit):.4f}  跨色 {cross}  漏检 {miss}")
    print()
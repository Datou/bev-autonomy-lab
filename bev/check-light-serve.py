# check-light-serve.py — 端到端核对 /light 端点：用真实数据集里的裁剪打服务，和标签比。
# 为什么要单独核一遍：训练脚本里准确率是**在进程内**算的，端点这条路多了一个 wire 格式
# （字节数、float32 顺序、crop 行序）—— 那正是"看着能跑但结论是错的"最容易藏身的地方。
import json, os, sys, time, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from light_common import LIGHT_LABELS, LIGHT_CROP

HOST = os.environ.get("LIGHT_URL", "http://127.0.0.1:8765")
D = os.path.join(HERE, "data", "lights")
idx = json.load(open(os.path.join(D, "index.json")))
N, CROP, frames = idx["count"], idx["crop"], idx["frames"]
assert CROP == LIGHT_CROP, f"数据集 crop {CROP} != 模型 {LIGHT_CROP}"
X = np.memmap(os.path.join(D, "crops.bin"), dtype=np.uint8, mode="r", shape=(N, CROP, CROP, 3))
lab = np.array([LIGHT_LABELS.index(f["label"]) for f in frames])
te = np.where(np.isin(np.array([f["seed"] for f in frames]), [9003, 9004, 9005, 9006]))[0]
rng = np.random.default_rng(7); sel = rng.choice(te, size=min(600, len(te)), replace=False)

h = json.load(urllib.request.urlopen(HOST + "/health", timeout=10))
print("health.light =", json.dumps(h.get("light"), ensure_ascii=False))
if "err" in (h.get("light") or {}): print("灯色模型没加载，后面没意义"); sys.exit(1)

pred = np.zeros(len(sel), dtype=int); lat = []
for i in range(0, len(sel), 24):
    b = sel[i:i + 24]
    body = np.ascontiguousarray(X[b]).tobytes()
    req = urllib.request.Request(f"{HOST}/light?n={len(b)}", data=body, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=20) as r:
        out = r.read()
    lat.append((time.time() - t0) * 1000)
    if len(out) != len(b) * 4 * 4: print(f"返回长度 {len(out)} != {len(b)*16}"); sys.exit(1)
    p = np.frombuffer(out, dtype="<f4").reshape(len(b), 4)
    pred[i:i + len(b)] = p.argmax(1)
yl = lab[sel]
acc = float((pred == yl).mean()); lit = yl != 3
print(f"端点核对：n={len(sel)}  总准确率 {acc:.4f}  亮灯召回 {float((pred[lit] == yl[lit]).mean()):.4f}"
      f"（训练脚本给的基准：0.6997 / 0.9888）")
print(f"往返延迟 p50 {np.percentile(lat,50):.1f} ms  p95 {np.percentile(lat,95):.1f} ms（每批 24 张）")
print("各类命中：", {LIGHT_LABELS[i]: int(((pred == i) & (yl == i)).sum()) for i in range(4)},
      " 真值分布：", {LIGHT_LABELS[i]: int((yl == i).sum()) for i in range(4)})
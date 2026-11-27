# train-light.py — 灯头RGB裁剪分类器（当前3类：red / amber / green；兼容旧off数据）
#
# 数据集来自信号灯场景采集器：在**有信号灯路口的进口道**上采样位姿与相位，
# 按精确投影裁出 24x24 的灯位窗口。标签是解析真值 signalState(node, t, approach).color ——
# 零人工标注，且与渲染用的是同一个函数（唯一真源）。
#
# 【划分方式很重要】按 **seed** 划分，不是按裁剪随机划分：同一个 seed 里的裁剪来自同一批路口、
# 同一套光照与材质，随机划分会让测试集与训练集共享这些因素 —— 那是"测试只证明代码跑过"的典型。
# 训练用 9001/9002（数据量大），测试用 9003-9006（完全没见过的世界）。
#
# 同时报一个**手工 hue 阈值基线**：这个任务的信号本身就是颜色，如果 CNN 打不过一个阈值，
# 那就直说 —— 不要用一个复杂模型掩盖"任务本来就简单"或"任务根本没学会"。
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("LIGHT_DIR", "data/lights_head"))
ap.add_argument("--train-seeds", default="9001,9002")
ap.add_argument("--test-seeds", default="9003-9006", help="development/validation seeds; final acceptance is eval-light.py on a separate split")
ap.add_argument("--out", default="model/light_head.pt")
ap.add_argument("--epochs", type=int, default=int(os.environ.get("LIGHT_EPOCHS", "12")))
ap.add_argument("--seed", type=int, default=20261102)
args = ap.parse_args()
D = os.path.join(HERE, args.data)
OUT = os.path.join(HERE, args.out)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.random.seed(args.seed); torch.manual_seed(args.seed)
torch.set_num_threads(4)
def seed_list(text):
    if "-" in text:
        first, last = map(int, text.split("-")); return list(range(first, last + 1))
    return [int(x) for x in text.split(",")]
sys.path.insert(0, HERE)
# 网络结构与类别表的**唯一真源**在 light_common.py（服务端 import 同一份）——
# 训练脚本自己再写一遍就是分叉，而分叉的后果是"训练照跑、上线全错"。
from light_common import LightNet as Net
# 类别表由**数据本身**决定（按固定顺序），不再写死：v1 是 4 类（含 off）、v2 是 3 类。
_CANON = ["red", "amber", "green", "off"]
LAB = sorted({f["label"] for f in json.load(open(os.path.join(D, "index.json")))["frames"]},
             key=_CANON.index)
if not LAB: raise SystemExit("数据集是空的")
TRAIN_SEEDS = seed_list(args.train_seeds)
TEST_SEEDS = seed_list(args.test_seeds)
if set(TRAIN_SEEDS) & set(TEST_SEEDS): raise SystemExit("train/validation seeds overlap")
EPOCHS = args.epochs
DEV = "cuda" if torch.cuda.is_available() else "cpu"

idx = json.load(open(os.path.join(D, "index.json")))
CROP, N, frames = idx["crop"], idx["count"], idx["frames"]
X = np.memmap(os.path.join(D, "crops.bin"), dtype=np.uint8, mode="r", shape=(N, CROP, CROP, 3))
y = np.array([LAB.index(f["label"]) for f in frames], dtype=np.int64)
seed = np.array([f["seed"] for f in frames])
# v1 存的是 diam（灯位直径），v2 存的是 lampPx（同一含义）；两个数据集都能跑。
diam = np.array([f.get("diam", f.get("lampPx", 0)) for f in frames], dtype=np.float32)
tr = np.isin(seed, TRAIN_SEEDS); te = np.isin(seed, TEST_SEEDS)
if not tr.any() or not te.any(): raise SystemExit("empty train/validation split")
print(f"数据 {N} 张 (crop {CROP}) | 训练 {tr.sum()} | 测试 {te.sum()} | 设备 {DEV}")

def to_t(mask):
    a = np.asarray(X[mask]).astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()

Xtr, ytr = to_t(tr), torch.from_numpy(y[tr])
Xte, yte = to_t(te), torch.from_numpy(y[te])
NC = len(LAB)
OFF = LAB.index("off") if "off" in LAB else None
print("训练集类别分布:", {LAB[i2]: int((y[tr] == i2).sum()) for i2 in range(NC)})
print("测试集类别分布:", {LAB[i2]: int((y[te] == i2).sum()) for i2 in range(NC)})
if OFF is None:
    print(f"注：本数据集是**灯头**裁剪（一张裁剪 = 一个灯头），所以逐裁剪口径**就是**灯头级口径。")

net = Net(nc=NC).to(DEV)
nparam = sum(p.numel() for p in net.parameters())
print(f"参数量 {nparam/1000:.1f}k")
cnt = np.bincount(y[tr], minlength=NC).astype(np.float32)
w = torch.tensor((cnt.sum() / (NC * np.maximum(cnt, 1))), dtype=torch.float32, device=DEV)
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

def augment(xb):
    # 平移 ±2 像素 + 亮度 ±20%。**不做上下翻转**：三个灯位是竖直排列的，
    # 上下翻转会把红灯变成绿灯（这正是"看起来合理但标签错了"的那种坑）。
    if np.random.rand() < 0.5:
        dx, dy = np.random.randint(-2, 3), np.random.randint(-2, 3)
        xb = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))
    if np.random.rand() < 0.5:
        xb = (xb * float(np.random.uniform(0.8, 1.2))).clamp(0, 1)
    return xb

t0 = time.time()
for ep in range(1, EPOCHS + 1):
    net.train(); perm = torch.randperm(Xtr.shape[0])
    tot = cor = 0; ls = 0.0
    for i2 in range(0, Xtr.shape[0], 256):
        b = perm[i2:i2 + 256]
        xb, yb = augment(Xtr[b].to(DEV)), ytr[b].to(DEV)
        opt.zero_grad()
        out = net(xb); loss = F.cross_entropy(out, yb, weight=w)
        loss.backward(); opt.step()
        ls += loss.item() * len(b); tot += len(b); cor += (out.argmax(1) == yb).sum().item()
    sched.step()
    print(f"epoch {ep:2d}  loss {ls/tot:.4f}  训练准确率 {cor/tot:.4f}  ({time.time()-t0:.0f}s)")

@torch.no_grad()
def predict(x):
    net.eval(); out = []
    for i2 in range(0, x.shape[0], 512): out.append(net(x[i2:i2+512].to(DEV)).softmax(1).cpu())
    return torch.cat(out).numpy()

P = predict(Xte); pred = P.argmax(1); yt = y[te]
acc = float((pred == yt).mean())
print(f"\n== 测试集（未见过的 world）准确率 {acc:.4f} ==")
conf = np.zeros((NC, NC), dtype=int)
for a, b in zip(yt, pred): conf[a, b] += 1
print("混淆矩阵（行=真值，列=预测）   " + "  ".join(f"{l:>7s}" for l in LAB))
for i2, l in enumerate(LAB):
    print(f"  {l:>7s} " + "  ".join(f"{conf[i2, j]:7d}" for j in range(NC)))
per = {}
for i2, l in enumerate(LAB):
    tp = conf[i2, i2]; fp = conf[:, i2].sum() - tp; fn = conf[i2, :].sum() - tp
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-9, p + r)
    per[l] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "n": int(conf[i2].sum())}
    print(f"  {l:>7s}  P {p:.3f}  R {r:.3f}  F1 {f1:.3f}  (n={conf[i2].sum()})")
# 【安全相关的唯一硬指标】红/绿互认 —— 这是"闯红灯"风险，必须单独数
cross = 0
if "red" in LAB and "green" in LAB:
    ri, gi = LAB.index("red"), LAB.index("green")
    cross = int(conf[ri, gi] + conf[gi, ri])
    print(f"★ 红<->绿互认（闯红灯级错误）: {cross} / {int(conf[ri].sum() + conf[gi].sum())}")

by = {}
for lo, hi, name in [(0, 5, "<5px"), (5, 8, "5-8px"), (8, 12, "8-12px"), (12, 99, ">=12px")]:
    m = (diam[te] >= lo) & (diam[te] < hi)
    if m.sum(): by[name] = {"n": int(m.sum()), "acc": round(float((pred[m] == yt[m]).mean()), 4)}
print("按灯位像素直径分档:", json.dumps(by, ensure_ascii=False))

torch.save({"state": net.state_dict(), "labels": LAB, "crop": CROP, "ncls": NC,
            "model": "light-head-cnn-v2", "params": nparam,
            "asset_mode": next(iter({f.get("asset_mode", "legacy") for f in frames})) if len({f.get("asset_mode", "legacy") for f in frames}) == 1 else "mixed",
            "training": {"data": D, "train_seeds": TRAIN_SEEDS, "validation_seeds": TEST_SEEDS,
                         "epochs": EPOCHS, "seed": args.seed,
                         "dataset_sha256": hashlib.sha256(open(os.path.join(D, "crops.bin"), "rb").read()).hexdigest()}}, OUT)

flat = np.asarray(X[te]).reshape(-1, 3).astype(np.float32)
nt = int(te.sum())
mx = flat.max(1); mn = flat.min(1)
d = np.maximum(mx - mn, 1e-6)
r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
hue = np.where(mx == mn, 0, hue)
sat = ((mx - mn) / np.maximum(mx, 1e-6)).reshape(nt, -1)
hue = hue.reshape(nt, -1)
k = sat.argmax(1); bestSat = sat[np.arange(nt), k]; bestHue = hue[np.arange(nt), k]
base = np.full(nt, NC, dtype=np.int64)          # NC = "说不出颜色"
on = bestSat > 0.25
base[on & ((bestHue < 20) | (bestHue >= 330))] = LAB.index("red")
base[on & (bestHue >= 20) & (bestHue < 70)] = LAB.index("amber")
base[on & (bestHue >= 70) & (bestHue < 170)] = LAB.index("green")
bacc = float((base == yt).mean())
print(f"\n基线（最大饱和度像素的色调阈值）: 准确率 {bacc:.4f}   vs CNN {acc:.4f}   差 {(acc-bacc)*100:+.1f} 点")

json.dump({"data": os.path.basename(D), "labels": LAB, "train_seeds": TRAIN_SEEDS, "test_seeds": TEST_SEEDS,
           "count": int(N), "crop": CROP, "params": nparam, "acc": round(acc, 4), "baseline_acc": round(bacc, 4),
           "cross_red_green": cross, "per_class": per, "by_diam": by, "confusion": conf.tolist()},
          open(os.path.splitext(OUT)[0] + ".test.json", "w"), indent=1, ensure_ascii=False)
print("已保存 " + OUT + " 与对应验证报告")


# check-light-scale.py — 数据集是 512x288 渲的；面板的 CAMERA 渲染更小，灯会更小。
# 直接量"把裁剪按面板分辨率缩小再放大回来"之后的准确率掉多少 —— 这决定集成时要不要单独渲一版 512x288。
import json, os, sys
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "lights"); OUT = os.path.join(HERE, "model")
ck = torch.load(os.path.join(OUT, "light.pt"), map_location="cpu", weights_only=False)
CROP = ck["crop"]
sys.path.insert(0, HERE)
from light_common import LightNet as Net, LIGHT_LABELS as LAB
net = Net(); net.load_state_dict(ck["state"]); net.eval()

idx = json.load(open(os.path.join(D, "index.json")))
N, frames = idx["count"], idx["frames"]
X = np.memmap(os.path.join(D, "crops.bin"), dtype=np.uint8, mode="r", shape=(N, CROP, CROP, 3))
y = np.array([LAB.index(f["label"]) for f in frames]); seed = np.array([f["seed"] for f in frames])
te = np.isin(seed, [9003, 9004, 9005, 9006]); teIdx = np.where(te)[0]
x = torch.from_numpy(np.asarray(X[te]).astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous()
yt = y[te]

@torch.no_grad()
def run(xin):
    p = []
    for i in range(0, xin.shape[0], 512): p.append(net(xin[i:i+512]).softmax(1))
    P = torch.cat(p).numpy(); return P, P.argmax(1)

def report(tag, P, pred):
    lit = yt != 3
    litRec = float((pred[lit] == yt[lit]).mean())
    # 灯头级
    key = np.array([f"{frames[i]['seed']}|{frames[i]['node']}|{frames[i]['t']}|{frames[i]['px']}|{frames[i]['py']}" for i in teIdx])
    ls = 1.0 - P[:, 3]; hit = tot = 0
    for k in np.unique(key):
        m = key == k; idxs = teIdx[m]
        tl = [int(y[i]) for i in idxs if y[i] != 3]
        if not tl: continue
        tot += 1; hit += (int(pred[m][int(np.argmax(ls[m]))]) == tl[0])
    print(f"{tag}: 单张总准确率 {float((pred == yt).mean()):.4f} | 亮灯召回 {litRec:.4f} | 灯头级 {hit}/{tot} = {hit/max(1,tot):.4f}")
    return {"acc": round(float((pred == yt).mean()), 4), "litRecall": round(litRec, 4), "headAcc": round(hit / max(1, tot), 4), "headN": tot}

out = {}
P, pred = run(x); out["native512"] = report("数据集原生 512x288        ", P, pred)
for tag, w in [("面板 300px (0.586x)      ", 300), ("面板 384px (0.75x)       ", 384), ("面板 256px (0.5x)        ", 256)]:
    s = w / 512.0
    small = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False, recompute_scale_factor=True)
    back = F.interpolate(small, size=(CROP, CROP), mode="bilinear", align_corners=False)
    P2, pred2 = run(back); out[f"panel{w}"] = report(tag, P2, pred2)
print("结论: " + json.dumps({k: v["litRecall"] for k, v in out.items()}, ensure_ascii=False))
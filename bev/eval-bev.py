# eval-bev.py — 在任意分片上评测已训练的模型（含带噪集，用于量 sim-to-real 差量）。
# 指标实现直接从 train-bev.py 里 import（importlib 按路径加载），避免两份指标代码分叉。
import argparse, importlib.util, json, os, sys
import numpy as np
import torch
from bev_common import CLS_NAMES, N, direction_table, load_shard, frame_points, load_labels, pillarize, make_bevnet
from scipy import ndimage

def load_tb():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train-bev.py")
    spec = importlib.util.spec_from_file_location("trainbev", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/bev.pt")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tb = load_tb()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    lidar = ck["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    # make_bevnet 按 ckpt 的实际形状建（含/不含占据头），strict 载入才能过；原来写死 BEVNet(10)、
    # 无占据头，新旧 ckpt 都载不进来。类别表不一致时直接拒绝，不按下标硬算。
    if ck.get("classes") != CLS_NAMES:
        raise SystemExit(f"ckpt 类别表与代码不一致：{a.ckpt}\n  ckpt {ck.get('classes')}\n  代码 {CLS_NAMES}")
    model = make_bevnet(ck["state"]).to(dev).eval(); model.load_state_dict(ck["state"])
    # 容差统计看车辆与建筑（按名字取下标：6 类表时代写死的 (2, 4) 在 10 类表下是 vehicle/pedestrian）
    VEH, STRUCT = CLS_NAMES.index("vehicle"), CLS_NAMES.index("structure")
    for d in a.data:
        if not os.path.exists(os.path.join(d, "index.json")):
            print(f"{d}: 缺 index.json"); continue
        idx, mm = load_shard(d)
        items = [(m, mm) for m in idx["frames"]]
        agg = {c: [0, 0, 0, 0] for c in range(1, len(CLS_NAMES))}
        tolstat = {(c, t): [0, 0] for c in (VEH, STRUCT) for t in (1, 2)}
        gtc = lambda c, g: (g == c)
        obj = None; hall_mask = hall_occ = n = 0
        with torch.no_grad():
            for i in range(0, len(items), a.bs):
                coords, feats, masks, pas, labs = [], [], [], [], []
                for m, mp in items[i:i + a.bs]:
                    pts = frame_points(mp, m, tab, lidar, nch, az)
                    c, f, mk = pillarize(pts)
                    lab, p = load_labels(mp, m["off"], nch, az)
                    coords.append(c.to(dev)); feats.append(f.to(dev)); masks.append(mk.to(dev))
                    pas.append(torch.from_numpy(p.astype(np.float32) / 8.0)[None])
                    labs.append(torch.from_numpy(lab.astype(np.int64)))
                pred = model(coords, feats, masks, torch.stack(pas).to(dev))[0].argmax(1)   # forward 返回 (sem, occ)
                for b in range(pred.shape[0]):
                    pr = pred[b].cpu().numpy(); gt = labs[b].numpy()
                    # 关键：指标只在**可观测域**上算（gt > 0）。
                    # 之前我在全部格上算，而 masked 格的 GT 恒为 0 —— 于是模型在建筑内部预测
                    # "建筑"（物理上完全正确，里面确实是建筑）被全体记成假阳性，structure 的
                    # precision 掉到 0.0156、IoU 0.0156。这违反了我自己写下的规则。
                    obs = gt > 0
                    for c in range(1, len(CLS_NAMES)):
                        p, g = (pr == c) & obs, gt == c
                        agg[c][0] += int((p & g).sum()); agg[c][1] += int((p | g).sum())
                        agg[c][2] += int(g.sum()); agg[c][3] += int(p.sum())
                    mv = gt == 0
                    hall_mask += int(mv.sum()); hall_occ += int(((pr > 1) & mv).sum())
                    # 容差统计：判断某个类是不是"预测对了但偏了 1-2 格"
                    for c in (VEH, STRUCT):
                        pm = (pr == c) & (gt > 0)
                        if pm.any():
                            for tol in (1, 2):
                                dm = ndimage.binary_dilation(pm, iterations=tol)
                                tolstat[(c, tol)][0] += int((dm & gtc(c, gt)).sum())
                                tolstat[(c, tol)][1] += int((dm | gtc(c, gt)).sum())
                    # 实例指标同样只认可观测域里的预测（与推理服务的门控一致，见 train-bev 同处注释）
                    om = tb.object_metrics((pr == VEH) & obs, gt == VEH)
                    if om:
                        if obj is None: obj = {k: 0 for k in ("tp", "fp", "fn", "gt_objects", "pred_objects")}
                        for k in obj: obj[k] += om[k]
                    n += 1
        ious = {}
        for c in range(1, len(CLS_NAMES)):
            inter, union, g, p = agg[c]
            ious[CLS_NAMES[c]] = round(inter / max(1, union), 4)
        pr_rec = {}
        for c in range(1, len(CLS_NAMES)):
            inter, union, g, p = agg[c]
            pr_rec[CLS_NAMES[c]] = {"gt_cells": g, "pred_cells": p,
                                    "precision": round(inter / max(1, p), 4),
                                    "recall": round(inter / max(1, g), 4)}
        iou_tol = {f"{CLS_NAMES[c]}±{t}": round(tolstat[(c, t)][0] / max(1, tolstat[(c, t)][1]), 4)
                   for c in (VEH, STRUCT) for t in (1, 2)}
        res = {"shard": d, "frames": n, "miou": round(sum(ious.values()) / len(ious), 4), "iou": ious,
               "per_class": pr_rec, "iou_tolerant": iou_tol,
               "hallucination_rate": round(hall_occ / max(1, hall_mask), 5),
               "gt_cells": {CLS_NAMES[c]: agg[c][2] for c in range(1, len(CLS_NAMES))}}
        if obj:
            tp, fp, fn = obj["tp"], obj["fp"], obj["fn"]
            p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
            res["vehicle_object"] = dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4), recall=round(r, 4),
                                         f1=round(2 * p * r / max(1e-9, p + r), 4),
                                         gt_objects=obj["gt_objects"], pred_objects=obj["pred_objects"])
        print(json.dumps(res, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
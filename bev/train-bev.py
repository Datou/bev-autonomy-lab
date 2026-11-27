# train-bev.py — BEV 语义感知训练（LiDAR point-pillar）+ 占据头（多任务）。
# 预处理与模型都在 bev_common.py：推理服务 import 的是同一份，架构不可能分叉。
#
# 两个任务：
#   语义：9 类 CE（class_weights 平衡稀有类），只在可观测域上有意义；
#   占据：2 类（free/occupied）CE，目标 occupancy_from_range() 完全由激光几何推出来
#         （不看仿真 GT 标签）。unknown 格不参与损失 —— "没证据"不是网络该猜的东西，
#         推理时由几何结果直接门控成 0。
# λ（LAMBDA_OCC）= 1.0：冒烟实测（64 帧 / 3 轮 / bs 8，占据目标用 min_height=0.30 m 的新判据、
#   occupied 类权重 9.10）首轮 loss 2.36（其中占据 CE 0.53）、末轮 0.93（占据 CE 0.14）——
#   占据项约占总损失的 20%，与语义项同量级，所以取 1.0，不做额外缩放。
#   λ 与 occupied 权重都会写进 checkpoint 的 "occ" 字段，复现与后续调参都有据可查。
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from bev_common import (G, N, HALF, CLS_NAMES, OCC_NAMES, OCC_STEP, OCC_MIN_HEIGHT, OCC_FREE, OCC_OCCUPIED,
                        load_shard, direction_table, decode_range, load_labels, frame_range,
                        frame_points, pillarize, occupancy_from_range, list_shards, BEVNet, OccCache,
                        decode_range_torch, pillarize_torch)

LAMBDA_OCC = 1.0
OBJECT_CLASSES = (2, 3, 4)          # vehicle / motorcycle / pedestrian：实例级指标只算这三类
OCC_CLASSES = (OCC_FREE, OCC_OCCUPIED)

def spread(items, k=200):
    """在整个列表上**均匀间隔**取 k 个（确定性）。不能取前 k 个：列表按分片名排序，前 200 帧在 v4 上
    全是 hw-9601 + pd-*，类别权重因此偏向高速/行人场景（vehicle 11.39 vs 全量 7.45）。"""
    if len(items) <= k:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, k).round().astype(int)]

def class_weights(pairs, nch, az, ncls, cap=50.0):
    """pairs = [(meta, memmap)] 必须成对传：偏移量相对各自分片，
    拿 A 分片的 memmap 读 B 分片的 off 会静默读到垃圾（类别权重是稀有类能否学会的关键）。"""
    cnt = np.zeros(ncls, np.float64)
    for m, mm in spread(pairs):
        lab, _ = load_labels(mm, m["off"], nch, az)
        cnt += np.bincount(lab.ravel(), minlength=ncls)
    obs = cnt[1:].sum()
    w = np.ones(ncls, np.float64)
    for c in range(1, ncls):
        w[c] = math.sqrt(obs / max(1.0, cnt[c] * (ncls - 1)))
    w = np.clip(w, 0.2, cap); w[0] = 0.0
    return torch.tensor(w, dtype=torch.float32), cnt

def components(mask, min_cells=8):
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n == 0: return []
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    objs = ndimage.find_objects(lab)
    return [(int(sizes[i]), objs[i]) for i in range(n) if sizes[i] >= min_cells]

def object_metrics(pred_v, gt_v, min_cells=8, iou_thr=0.3):
    """车辆级指标：连通域 + IoU 匹配。格级 IoU 会被空类别淹没，必须看实例级。"""
    pc, gc = components(pred_v, min_cells), components(gt_v, min_cells)
    used, tp = set(), 0
    for _, pb in pc:
        best, bj = 0.0, -1
        for j, (_, gb) in enumerate(gc):
            if j in used: continue
            y0 = max(pb[0].start, gb[0].start); y1 = min(pb[0].stop, gb[0].stop)
            x0 = max(pb[1].start, gb[1].start); x1 = min(pb[1].stop, gb[1].stop)
            if y1 <= y0 or x1 <= x0: continue
            inter = int((pred_v[y0:y1, x0:x1] & gt_v[y0:y1, x0:x1]).sum())
            union = int(pred_v[pb].sum()) + int(gt_v[gb].sum()) - inter
            iou = inter / max(1, union)
            if iou > best: best, bj = iou, j
        if best >= iou_thr: tp += 1; used.add(bj)
    fp, fn = len(pc) - tp, len(gc) - tp
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4), recall=round(r, 4),
                f1=round(2 * p * r / max(1e-9, p + r), 4), gt_objects=len(gc), pred_objects=len(pc))

OBJECT_KEYS = ("tp", "fp", "fn", "gt_objects", "pred_objects")

def object_counts(pred, gt, classes=OBJECT_CLASSES, min_cells=8, iou_thr=0.3):
    """逐类实例级计数（vehicle/motorcycle/pedestrian）。返回 {类名: {tp,fp,fn,gt_objects,pred_objects}}，
    调用方按帧累加后再合成 P/R/F1 —— 逐帧平均会被"没有该类目标的帧"稀释。"""
    out = {}
    for c in classes:
        out[CLS_NAMES[c]] = object_metrics(pred == c, gt == c, min_cells, iou_thr)
    return out

def object_report(acc):
    """把逐类累加计数合成 P/R/F1。gt 与 pred 都是 0 的类照样报（precision/recall=0）——
    稀有类没被预测出来这件事必须看得见，不能被吞掉。"""
    res = {}
    for name, a in acc.items():
        tp, fp, fn = a["tp"], a["fp"], a["fn"]
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
        res[name] = dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4), recall=round(r, 4),
                         f1=round(2 * p * r / max(1e-9, p + r), 4),
                         gt_objects=a["gt_objects"], pred_objects=a["pred_objects"])
    return res

def occ_confusion(pred_occ, gt_occ):
    """占据混淆矩阵（2x2，行=预测 free/occupied，列=真值 free/occupied），可逐帧累加。
    只在 gt_occ != unknown 的格上算（unknown 不是网络输出，见 bev_common 的说明）。
    走 bincount 路径：65536 格的逐点 np.add.at 是历史性能坑，别退回去。"""
    m = gt_occ > 0
    if not m.any():
        return np.zeros((2, 2), np.int64)
    k = (pred_occ[m].astype(np.int64) - 1) * 2 + (gt_occ[m].astype(np.int64) - 1)
    return np.bincount(k, minlength=4).reshape(2, 2).astype(np.int64)

def occ_report(conf):
    """占据指标：free/occupied 的 IoU / precision / recall + mIoU（在"有激光证据"的格上）。"""
    conf = np.asarray(conf, np.int64)
    out, ious = {"confusion": conf.tolist(), "observed_px": int(conf.sum())}, []
    for i, name in enumerate(OCC_NAMES):
        tp = int(conf[i, i]); fp = int(conf[i].sum() - tp); fn = int(conf[:, i].sum() - tp)
        iou = tp / max(1, tp + fp + fn)
        ious.append(iou)
        out[name] = dict(tp=tp, fp=fp, fn=fn, iou=round(iou, 4),
                         precision=round(tp / max(1, tp + fp), 4), recall=round(tp / max(1, tp + fn), 4),
                         gt_px=int(conf[:, i].sum()))
    out["miou"] = round(sum(ious) / len(ious), 4)
    return out

def occ_pos_weight(pairs, nch, az, tab, lidar, cache, cap=10.0):
    """占据的 free/occupied 极度不平衡（实测 occupied 只占可观测域的 2~4%），不加权的话网络
    "全预测 free"就能拿到 96%+ 的像素准确率，occupied recall=0 —— 而"能不能把认不出的东西
    显示成占据"完全取决于 occupied。权重沿用语义那套 sqrt 平衡：w_pos = sqrt(n_neg/n_pos)，封顶 cap。
    返回 (w_pos, n_pos, n_neg)。副作用：顺手把这 200 帧的占据目标算进缓存，第一轮训练直接命中。
    取样同 class_weights（spread：均匀间隔，不取前 200 帧）。"""
    pos = neg = 0
    for m, mm in spread(pairs):
        o = cache.get((mm.filename, m["off"]),
                      lambda mm=mm, m=m: occupancy_from_range(frame_range(mm, m, nch, az), tab, lidar))
        pos += int((o == OCC_OCCUPIED).sum()); neg += int((o == OCC_FREE).sum())
    return min(cap, math.sqrt(max(1.0, float(neg)) / max(1.0, float(pos)))), pos, neg

def main():
    ap = argparse.ArgumentParser()
    # 数据集是**边采边落盘**的（data/v3 正在一个个分片写），所以这里给的是目录 + 名字前缀，
    # 运行时动态发现"已经写完"的分片，绝不硬编码"数据已齐"。
    ap.add_argument("--train", nargs="+", default=["data/v3"], help="分片目录（可给多个）")
    ap.add_argument("--val", default="data/v3")
    ap.add_argument("--test", default="data/v3")
    ap.add_argument("--test2", default="data/v3")
    ap.add_argument("--train-prefix", nargs="+", default=["tr-", "pd-", "hw-"])
    # 评测前缀**不能**与训练前缀重叠：hw-（只有 hw-9601 一个分片）和 pd- 原来同时出现在训练与
    # 验证/测试默认值里，v4 上 val 165 帧中 90 帧、test 144 帧中 90 帧就是训练帧。下面另有硬断言。
    # 代价：默认评测不再覆盖高速场景，需要单独采一个 held-out 的 hw- 分片再显式传进来。
    ap.add_argument("--val-prefix", nargs="+", default=["va-"])
    ap.add_argument("--test-prefix", nargs="+", default=["te-"])
    ap.add_argument("--test2-prefix", nargs="+", default=["tt-"])
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lambda-occ", type=float, default=LAMBDA_OCC, help="占据 CE 的权重 λ")
    ap.add_argument("--occ-pos-weight", default="auto",
                    help="占据头 occupied 类的损失权重：auto=按训练帧实际比例 sqrt 平衡，1.0=不加权")
    ap.add_argument("--occ-cache", type=int, default=4000,
                    help="占据目标帧缓存条数（0=不缓存）。占据目标 ~20ms/帧，同一帧每轮都要重算")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=160)
    ap.add_argument("--test-limit", type=int, default=0, help="0=全部测试帧")
    ap.add_argument("--allow-legacy-classes", action="store_true",
                    help="允许类别表不匹配的分片（旧 6 类数据）——默认禁止：那会静默训出乱七八糟的模型")
    ap.add_argument("--cpu-prep", action="store_true",
                    help="解码 + pillar 化走 CPU（旧路径，A/B 用）。默认有 CUDA 时走 GPU：逐元素相同、快 7.5 倍")
    ap.add_argument("--out", default="model/bev.pt")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备 {dev} {torch.cuda.get_device_name(0) if dev == 'cuda' else ''}", flush=True)

    def resolve(specs, prefixes=None):
        """目录 -> 已写完的分片列表（前缀过滤只在"传进来的是目录"时生效）。"""
        out = []
        for s in specs:
            if os.path.exists(os.path.join(s, "index.json")):
                out.append(s); continue
            ds = list_shards(s, verbose=True)
            if prefixes: ds = [d for d in ds if os.path.basename(d).startswith(tuple(prefixes))]
            out += ds
        return out

    def check_classes(idx, d):
        got = idx.get("classes")
        if got != CLS_NAMES:
            msg = (f"分片类别表与代码不一致：{d}\n  分片 {got}\n  代码 {CLS_NAMES}")
            if not a.allow_legacy_classes:
                raise SystemExit(msg + "\n旧类别表的分片不能拿来训 9 类模型（标签含义不同）；"
                                       "确要硬上请加 --allow-legacy-classes")
            print("警告：" + msg, flush=True)

    def load_items(specs, limit=None, prefixes=None, label=""):
        if isinstance(specs, str): specs = [specs]
        out = []
        for sh in resolve(specs, prefixes):
            idx, mm = load_shard(sh)
            check_classes(idx, sh)
            fs = idx["frames"]
            out += [(m, mm) for m in fs]
            if label: print(f"  [{label}] {sh}: {len(fs)} 帧", flush=True)
        return out[:limit] if limit else out

    pairs = load_items(a.train, a.limit, a.train_prefix, "train")
    if not pairs: raise SystemExit(f"没有训练分片（{a.train} / 前缀 {a.train_prefix}）")
    lidar = load_shard(resolve(a.train, a.train_prefix)[0])[0]["lidar"]
    nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    print(f"训练帧 {len(pairs)} | 每帧 {nch}x{az} 距离图像 + {N}x{N} 标签 + {N}x{N} 占据目标", flush=True)

    w, cnt = class_weights(pairs, nch, az, len(CLS_NAMES))
    obs = cnt[1:].sum()
    print("类别计数:", {CLS_NAMES[i]: int(cnt[i]) for i in range(len(CLS_NAMES))}, flush=True)
    print("观测域内占比:", {CLS_NAMES[i]: f"{100*cnt[i]/max(1,obs):.3f}%" for i in range(1, len(CLS_NAMES))}, flush=True)
    print("损失权重:", {CLS_NAMES[i]: round(float(w[i]), 3) for i in range(len(CLS_NAMES))}, flush=True)
    print(f"λ_occ {a.lambda_occ} | 占据目标：occupancy_from_range(step={OCC_STEP}m, "
          f"min_height={OCC_MIN_HEIGHT}m) 逐帧算", flush=True)
    w = w.to(dev)

    occ_cache = OccCache(cap=a.occ_cache)       # 占据目标缓存（auto 权重那一步会顺手把它填热）
    if str(a.occ_pos_weight).lower() == "auto":
        wpos, npos, nneg = occ_pos_weight(pairs, nch, az, tab, lidar, occ_cache)
    else:
        wpos = float(a.occ_pos_weight); npos = nneg = 0
    wocc = torch.tensor([1.0, wpos], dtype=torch.float32, device=dev)
    print(f"占据权重 w[free,occupied]={[1.0, round(wpos, 3)]}"
          f"（occupied 像素 {npos} / free 像素 {nneg}"
          + ("，auto=sqrt 平衡" if a.occ_pos_weight == "auto" else "，人为指定") + "）", flush=True)

    model = BEVNet(len(CLS_NAMES), nocc=len(OCC_NAMES)).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, len(pairs) // a.bs)
    print(f"参数量 {nparam/1e6:.3f} M | 每轮 {steps_per_epoch} 步", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch)

    # GPU 预处理：decode_range_torch(f32=False，对应 CPU 的 float64 方向表) + pillarize_torch。
    # 训练原来是 CPU 瓶颈（一批 12 帧准备 540~1035 ms，GPU 一步 152 ms）。实测 v4 43 帧
    # coords/mask 0 差异、feats max|Δ| = 0（逐位相同），12 帧一批 310 -> 41 ms。--cpu-prep 退回旧路径。
    tab_t = None if (dev != "cuda" or a.cpu_prep) else torch.from_numpy(np.ascontiguousarray(tab)).to(dev)
    print(f"预处理：{'GPU（decode_range_torch + pillarize_torch）' if tab_t is not None else 'CPU'}", flush=True)

    def batch_of(items):
        coords, feats, masks, pas, labs, occs = [], [], [], [], [], []
        for m, mm in items:
            rng = frame_range(mm, m, nch, az)
            if tab_t is not None:
                rt = torch.from_numpy(rng.view(np.int16).copy()).view(torch.uint16).to(dev)
                c, f, mk = pillarize_torch(decode_range_torch(rt, tab_t, lidar, f32=False))
            else:
                pts = decode_range(rng, tab, lidar)
                c, f, mk = pillarize(pts)
            lab, p = load_labels(mm, m["off"], nch, az)
            coords.append(c.to(dev)); feats.append(f.to(dev)); masks.append(mk.to(dev))
            pas.append(torch.from_numpy(p.astype(np.float32) / 8.0)[None])
            labs.append(torch.from_numpy(lab.astype(np.int64)))
            o = occ_cache.get((mm.filename, m["off"]),
                              lambda rng=rng: occupancy_from_range(rng, tab, lidar))
            occs.append(torch.from_numpy(o.astype(np.int64)))
        return (coords, feats, masks, torch.stack(pas).to(dev), torch.stack(labs).to(dev),
                torch.stack(occs).to(dev))

    def evaluate(items, tag="val"):
        model.eval()
        agg = {c: [0, 0, 0, 0] for c in range(1, len(CLS_NAMES))}
        objacc = {CLS_NAMES[c]: {k: 0 for k in OBJECT_KEYS} for c in OBJECT_CLASSES}
        conf = np.zeros((2, 2), np.int64)
        hall_mask = hall_sem = hall_occ = hall_any = n = 0
        with torch.no_grad():
            for i in range(0, len(items), a.bs):
                ck, ft, mk, ps, lb, oc = batch_of(items[i:i + a.bs])
                sem, occ_logits = model(ck, ft, mk, ps)
                pred = sem.argmax(1)
                occp = (occ_logits.argmax(1) + 1) if occ_logits is not None else None
                for b in range(pred.shape[0]):
                    pr = pred[b].cpu().numpy(); gt = lb[b].cpu().numpy()
                    obs = gt > 0          # 指标只在可观测域上算（见 eval-bev.py 的说明）
                    for c in range(1, len(CLS_NAMES)):
                        p, g = (pr == c) & obs, gt == c
                        agg[c][0] += int((p & g).sum()); agg[c][1] += int((p | g).sum())
                        agg[c][2] += int(g.sum()); agg[c][3] += int(p.sum())
                    mv = gt == 0
                    hall_mask += int(mv.sum())
                    hall_sem += int(((pr > 1) & mv).sum())
                    if occp is not None:
                        ot = oc[b].cpu().numpy()
                        o3 = np.where(ot > 0, occp[b].cpu().numpy(), 0)   # 与推理服务同一套门控
                        conf += occ_confusion(o3, ot)
                        h = (o3 == OCC_OCCUPIED) & mv
                        hall_occ += int(h.sum()); hall_any += int((h | ((pr > 1) & mv)).sum())
                    # 实例指标只认可观测域里的预测：推理服务返回前会把 gt==0（无证据）格置 0，
                    # 不门控的话那些格里的"编造"会被算成假阳性实例（bev10 车辆 F1 实测 0.43 vs 门控后 0.89）。
                    for name, om in object_counts(np.where(gt > 0, pr, 0), gt).items():
                        for k in OBJECT_KEYS: objacc[name][k] += om[k]
                    n += 1
        ious = {}
        for c in range(1, len(CLS_NAMES)):
            inter, union, g, p = agg[c]
            ious[CLS_NAMES[c]] = round(inter / max(1, union), 4)
        m = dict(frames=n, miou=round(sum(ious.values()) / len(ious), 4), iou=ious,
                 # 全息率/幻觉率：masked 格上"编出东西"的比例。三个口径都给，
                 # 语义口径与旧日志可比，占据口径是新的，any 是两者并集。
                 hallucination_rate=round(hall_sem / max(1, hall_mask), 5),
                 hallucination_rate_occ=round(hall_occ / max(1, hall_mask), 5),
                 hallucination_rate_any=round(hall_any / max(1, hall_mask), 5),
                 masked_px=int(hall_mask),
                 occupancy=occ_report(conf), objects=object_report(objacc))
        m["vehicle_object"] = m["objects"]["vehicle"]      # 兼容旧字段名
        return m

    # 训练分片与任何评测分片必须不相交（按真实路径比），否则指标是在训练帧上量的。
    train_set = {os.path.realpath(d) for d in resolve(a.train, a.train_prefix)}
    for name, specs, pre in (("val", a.val, a.val_prefix), ("test", a.test, a.test_prefix),
                             ("test2", a.test2, a.test2_prefix)):
        both = train_set & {os.path.realpath(d) for d in resolve([specs] if isinstance(specs, str) else specs, pre)}
        if both:
            raise SystemExit(f"{name} 与训练集共用分片（数据泄漏）：{sorted(both)}")
    val_items = load_items(a.val, a.val_limit, a.val_prefix)
    test_items = load_items(a.test, a.test_limit, a.test_prefix)
    test2_items = load_items(a.test2, a.test_limit, a.test2_prefix)
    print(f"验证 {len(val_items)} | 测试(自然) {len(test_items)} | 测试(分层) {len(test2_items)}", flush=True)

    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(pairs)); tot = tot_occ = 0.0; nb = 0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            items = [pairs[j] for j in perm[i:i + a.bs]]
            ck, ft, mk, ps, lb, oc = batch_of(items)
            sem, occ_logits = model(ck, ft, mk, ps)
            loss = F.cross_entropy(sem, lb, weight=w)
            l_occ = torch.zeros((), device=dev)
            if occ_logits is not None:
                m = oc > 0                                  # unknown 格不参与占据损失
                if bool(m.any()):
                    l_occ = F.cross_entropy(occ_logits.permute(0, 2, 3, 1)[m], oc[m] - 1, weight=wocc)
                    loss = loss + a.lambda_occ * l_occ
            if not torch.isfinite(loss):
                raise SystemExit(f"loss 非有限值（epoch {ep+1} step {nb}），停下而不是继续污染权重")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += loss.detach().item(); tot_occ += float(l_occ.detach()); nb += 1
        msg = (f"epoch {ep+1}/{a.epochs} loss {tot/max(1,nb):.4f} (occCE {tot_occ/max(1,nb):.4f}) "
               f"{time.time()-t0:.0f}s")
        if val_items and ((ep + 1) % 4 == 0 or ep == a.epochs - 1):
            vm = evaluate(val_items)
            msg += (f" | val mIoU {vm['miou']:.4f} veh {vm['iou']['vehicle']:.4f}"
                    f" occ mIoU {vm['occupancy']['miou']:.4f} pos P/R {vm['occupancy']['occupied']['precision']:.3f}"
                    f"/{vm['occupancy']['occupied']['recall']:.3f}")
            msg += f" | {vm['iou']}"
        print(msg, flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"state": model.state_dict(), "classes": CLS_NAMES, "lidar": lidar,
                "grid": {"n": N, "cell": G, "half": HALF}, "version": 2,
                "occ": {"n": len(OCC_NAMES), "names": OCC_NAMES, "unknown": 0,
                        "step": OCC_STEP, "min_height": OCC_MIN_HEIGHT,
                        "lambda": a.lambda_occ, "pos_weight": float(wpos)}}, a.out)
    print(f"模型已存 {a.out} | 训练 {time.time()-t0:.0f}s | 参数 {nparam/1e6:.3f}M", flush=True)
    print(f"占据目标缓存：命中 {occ_cache.hits} / 未命中 {occ_cache.miss}（cap {a.occ_cache} 帧）", flush=True)
    res = {}
    for tag, items in (("test_natural", test_items), ("test_traffic", test2_items)):
        if items:
            res[tag] = evaluate(items, "test")
            print(f"{tag}:", json.dumps(res[tag], ensure_ascii=False), flush=True)
    if res: json.dump(res, open(a.out + ".test.json", "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
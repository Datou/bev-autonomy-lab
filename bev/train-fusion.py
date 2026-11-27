# train-fusion.py — 相机分支 + "前前融合 vs 晚期融合"的受控对拍。
#
# 相机分支 = LSS/BEVDepth 简化版：图像 -> 小 CNN -> 每像素深度分布(softmax) + 上下文特征
#   -> 外积 -> 按**预计算索引** splat 进 BEV。索引可预计算是因为相机相对 ego 的外参固定，
#   "哪个像素的哪个深度落在哪个 BEV 格"与帧无关（LSS 能跑实时就靠这个）。
#   深度用雷达投影做辅助监督（BEVDepth 的核心结论：显式深度监督大幅提升相机 BEV 质量）。
#
# 对拍矩阵（前四项是本轮要报的核心结果）：
#   lidar  只用雷达（复用已训 model/bev.pt，冻结）
#   camera 只用相机（stage 1 单独训）
#   front  BEV 特征级融合（"前前融合"：同 tick、同外参，在共享 BEV 空间拼特征；stage 2 训）
#   late   输出级晚期融合（两分支各自出语义图再按优先级合并，无需训练）
#   *+skew 把相机 BEV 沿车头方向平移 k 格 = 模拟时间不同步（10 m/s 下 150ms ≈ 6 格 = 1.5 m）
import argparse, importlib.util, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from bev_common import (G, N, HALF, CLS_NAMES, OCC_NAMES, OCC_STEP, OCC_MIN_HEIGHT, OCC_FREE, OCC_OCCUPIED,
                        load_shard, direction_table, decode_range, load_labels, frame_range,
                        pillarize, occupancy_from_range, list_shards, BEVNet, OccCache, make_bevnet)

# 占据 CE 的权重 λ：与 train-bev.py 取同一个值。冒烟日志（新判据）：相机阶段 loss 7.11（深度项 3.27）、
# 融合阶段 4.96（占据项 0.46）—— 占据辅助项与其它辅助项同量级，不需要额外缩放。
LAMBDA_OCC = 1.0

def load_tb():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train-bev.py")
    spec = importlib.util.spec_from_file_location("trainbev", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

IMG_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], np.float32)

def build_frustum(cam, dmin=1.0, dmax=60.0, nd=32, stride=8):
    """预计算 [nd, Hp, Wp] 的 BEV 线性索引 + 有效掩码 + 深度中心（ego 帧，与 colOf/rowOf 一致）。"""
    W, H = cam["w"], cam["h"]
    f = (H / 2) / math.tan(math.radians(cam["fov"]) / 2)
    cx, cy = W / 2, H / 2
    Hp, Wp = H // stride, W // stride
    us = (np.arange(Wp) * stride + stride / 2 - cx) / f
    vs = (np.arange(Hp) * stride + stride / 2 - cy) / f
    depths = np.linspace(dmin, dmax, nd).astype(np.float32)
    uu, vv, dd = np.meshgrid(us, vs, depths, indexing="ij")      # [Wp,Hp,nd]
    # 相机位置取数据集 index.json 里记录的外参（eyeLeft 向左为正 -> right = -eyeLeft）。
    # 原来写死 (-0.3, 0.15, 1.27)，那是旧相机（data/fusion*）；v3/v4 及之后的相机与雷达共址在
    # (0, 0.4, 1.52)，写死的值让投影与深度监督整体错开 0.3/0.25/0.25 m。
    right = uu * dd - cam["eyeLeft"]; ahead = dd + cam["eyeForward"]; up = -vv * dd + cam["eyeHeight"]
    col = np.floor((right + HALF) / G).astype(np.int64)
    row = np.floor((HALF - ahead) / G).astype(np.int64)
    ok = (col >= 0) & (col < N) & (row >= 0) & (row < N)
    idx = np.transpose(np.where(ok, row * N + col, 0), (2, 1, 0)).copy()
    return (torch.from_numpy(idx).long(), torch.from_numpy(np.transpose(ok, (2, 1, 0)).copy()),
            torch.from_numpy(depths), f, cx, cy, Hp, Wp)

def depth_targets(pts, cam, f, cx, cy, nd, stride, Hp, Wp, dmin=1.0, dmax=60.0):
    """雷达点投到图像 -> 每个特征格的深度分箱（取最近的）。返回 [Hp*Wp] 的 long，-1 表示无监督。
    cam = index.json 的 camera 段；外参与 build_frustum 必须是同一份（见那里的注释）。"""
    x = pts[:, 0] + cam["eyeLeft"]; y = pts[:, 2] - cam["eyeHeight"]; z = pts[:, 1] - cam["eyeForward"]     # 相机系
    m = (z > dmin) & (z < dmax)
    x, y, z = x[m], y[m], z[m]
    if x.size == 0:
        return np.full(Hp * Wp, -1, np.int64)
    u = cx + f * x / z; v = cy - f * y / z
    inside = (u >= 0) & (u < Wp * stride) & (v >= 0) & (v < Hp * stride)
    u, v, z = u[inside], v[inside], z[inside]
    cell = (v // stride).astype(np.int64) * Wp + (u // stride).astype(np.int64)
    b = np.clip(((z - dmin) / (dmax - dmin) * (nd - 1)).round().astype(np.int64), 0, nd - 1)
    out = np.full(Hp * Wp, -1, np.int64)
    order = np.argsort(-z)                       # 远的先写，近的覆盖 -> 取最近
    out[cell[order]] = b[order]
    return out

def load_cam(path, W, H):
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return ((a - IMG_MEAN) / IMG_STD).transpose(2, 0, 1)

class FusionNet(nn.Module):
    def __init__(self, ncls=len(CLS_NAMES), cfeat=32, nd=32, stride=8, nocc=len(OCC_NAMES)):
        super().__init__()
        self.cfeat, self.nd, self.stride = cfeat, nd, stride
        self.nocc = nocc
        self.cam_bb = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, cfeat + nd, 3, padding=1, bias=False))
        self.lidar = BEVNet(ncls, nocc=nocc)            # 复用已训结构，权重单独载入并冻结
        self.cam_head = nn.Conv2d(cfeat + 1, ncls, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(cfeat + 64 + 1, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU())
        self.head = nn.Conv2d(96, ncls, 1)
        # 占据头：挂在融合主干特征上（相机也能帮上忙：雷达量程外/稀疏处的占据）。
        # 只在融合阶段被监督（camera-only 阶段占位返回 None，见 forward）；lidar 模式直接用
        # 雷达 ckpt 里已经训好的 self.lidar.occ_head，这样消融矩阵里的 lidar 列是有意义的数字。
        self.occ_head = nn.Conv2d(96, nocc, 1) if nocc else None
        # 残差融合：融合头零初始化，最终 logits = 雷达 logits + 融合头修正。
        # 动机是实测教训：上一版从零训融合头时，它把已经很好的雷达分支拖坏了
        # （mIoU 0.64->0.50，precision 0.76->0.09）。零初始化让融合的**起点精确等于雷达基线**，
        # 之后每一步训练只能在基线上加修正 —— 结构上不可能比单雷达更差。
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.register_buffer("frustum_idx", torch.zeros(nd, 1, 1, dtype=torch.long), persistent=False)
        # 视锥点是否落在 BEV 栅格内（build_frustum 的 ok）。调用方必须与 frustum_idx 一起设置：
        # 栅格外的点在 frustum_idx 里被写成 0，不乘这个掩码的话它们的特征全部堆进第 0 格。
        self.register_buffer("frustum_ok", torch.ones(nd, 1, 1), persistent=False)

    def lift(self, img):
        x = self.cam_bb(img)
        feat, depth = x[:, : self.cfeat], x[:, self.cfeat:]
        w = F.softmax(depth, dim=1)
        assert self.frustum_ok.shape == self.frustum_idx.shape, "frustum_ok 必须与 frustum_idx 一起设置"
        outer = feat.unsqueeze(2) * (w * self.frustum_ok).unsqueeze(1)   # [B,C,nd,Hp,Wp]
        B, C = feat.shape[0], self.cfeat
        bev = torch.zeros(B, C, N * N, device=img.device, dtype=outer.dtype)
        bev.scatter_add_(2, self.frustum_idx.reshape(1, 1, -1).expand(B, C, -1), outer.reshape(B, C, -1))
        return bev.reshape(B, C, N, N), depth

    def lidar_bev(self, coords, feats, mask):
        """逐帧做 pillar 编码再散射成稠密 BEV：每帧 pillar 数不同（18426 vs 14953），
        不能堆成 [B,P,M,F]（torch.stack 会直接报错），PillarEncoder 也不接受列表。"""
        B = len(coords)
        bev = feats[0].new_zeros(B, 64, N, N)
        for b in range(B):
            c = coords[b]
            if c.shape[0]:
                pil = self.lidar.enc(feats[b][None], mask[b][None])[0]     # [P,64]
                bev[b, :, c[:, 0], c[:, 1]] = pil.t()
        return bev

    def lidar_logits(self, lbev, pas):
        """返回 (语义 logits, u2 特征, s0 特征)。占据头要挂在 u2 上，所以特征也返回。"""
        s0 = self.lidar.stem(torch.cat([lbev, pas], 1))
        s1 = self.lidar.down1(s0); s2 = self.lidar.down2(s1)
        u1 = self.lidar.up1(torch.cat([F.interpolate(s2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        u2 = self.lidar.up2(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], 1))
        return self.lidar.head(u2), u2, s0

    def forward(self, img, coords, feats, mask, pas, mode="front", skew=0, skew_lidar=0, shift_cam=0):
        """返回 (语义 logits, depth, 雷达 logits, 相机 logits, 占据 logits)。
        占据 logits 只有在该模式确实有占据头时才非 None：lidar 用雷达 ckpt 的占据头，
        front 用融合占据头，camera-only 阶段不监督占据（没有可信的相机-only 占据头）。

        mode="lidar" 时**不跑相机分支**（img 可以是 None）：服务端在没有相机图的请求上就走这条路，
        拿一张假图去喂相机分支只会让零初始化的残差头在分布外乱修。此时 depth 返回 None。"""
        if mode == "lidar":
            cbev, depth = None, None
        else:
            cbev, depth = self.lift(img)
            if skew:                               # 相机时间不同步（沿车头方向）
                cbev = shift_rows(cbev, int(skew))
            if shift_cam:                          # 相机外参横向偏差
                cbev = shift_cols(cbev, int(shift_cam))
        lbev = self.lidar_bev(coords, feats, mask)
        if skew_lidar:                             # 雷达时间不同步（主导模态的错位才真正考验融合）
            lbev = shift_rows(lbev, int(skew_lidar))
        llogit, lfeat, s0 = self.lidar_logits(lbev, pas)
        if mode == "lidar":
            locc = self.lidar.occ_head(lfeat) if self.lidar.occ_head is not None else None
            return llogit, depth, None, None, locc
        clogit = self.cam_head(torch.cat([cbev, pas], 1))
        if mode == "camera":
            return clogit, depth, None, None, None
        f = self.fuse(torch.cat([cbev, s0, pas], 1))
        fused = llogit + self.head(f)
        occ = self.occ_head(f) if self.occ_head is not None else None
        return fused, depth, llogit, clogit, occ

def shift_rows(x, k):
    """沿"车头方向"平移 BEV 特征图 k 格，空出来的部分补 0。
    用 torch.roll 会环绕（把远处的行搬到近处），会造出假边界污染指标。"""
    if not k:
        return x
    out = torch.zeros_like(x)
    if k > 0:
        out[:, :, k:, :] = x[:, :, :-k, :]
    else:
        out[:, :, :k, :] = x[:, :, -k:, :]
    return out

def shift_cols(x, k):
    """横向平移（模拟外参/装配的横向偏差）。"""
    if not k:
        return x
    out = torch.zeros_like(x)
    if k > 0:
        out[:, :, :, k:] = x[:, :, :, :-k]
    else:
        out[:, :, :, :k] = x[:, :, :, -k:]
    return out

def merge_late(llogit, clogit, prio=None):
    """晚期融合：输出级按类别优先级合并。
    规则：雷达报 free/unknown 而相机报了硬类别 -> 采纳相机；否则以雷达为准。
    这就是"晚期融合"的典型形态：两个分支各自成图，再在结果上凑。
    prio 默认 = 所有硬类别（masked/free 之外的全部）。原来写死 (2,3,4,5)，那是 6 类表的"全部硬类别"；
    10 类表下它只覆盖 vehicle/motorcycle/pedestrian/lane_dashed，structure 等四类永远不被采纳。"""
    if prio is None:
        prio = range(2, len(CLS_NAMES))
    pl, pc = llogit.argmax(1), clogit.argmax(1)
    out = pl.clone()
    for c in prio:
        out[(pc == c) & ((pl == 1) | (pl == 0))] = c
    return out
# ---------------------------------------------------------------- 训练与评测

class FusionData:
    """融合数据集：距离图像 + 标签 + 通过图 + 相机 JPEG。可给任意分片目录（数据还在采，
    所以列表由 list_shards() 在运行时动态发现，且只收已经写完的分片）。"""
    def __init__(self, dirs, debug=False, prefixes=None, limit=None, occ_cache=None):
        self.items = []
        if debug:
            print(f"[debug] cwd={os.getcwd()} dirs={dirs!r}", flush=True)
        specs = dirs if isinstance(dirs, (list, tuple)) else [dirs]
        roots = []
        for s in specs:
            if os.path.exists(os.path.join(s, "index.json")):
                roots.append(s); continue
            ds = list_shards(s, verbose=debug)
            if prefixes: ds = [d for d in ds if os.path.basename(d).startswith(tuple(prefixes))]
            roots += ds
        for d in roots:
            ok = os.path.exists(os.path.join(d, "index.json"))
            if debug:
                print(f"[debug]   {d!r} -> {os.path.join(d, 'index.json')!r} exists={ok}", flush=True)
            if not ok:
                continue
            idx, mm = load_shard(d)
            got = idx.get("classes")
            if got != CLS_NAMES:
                raise SystemExit(f"分片类别表与代码不一致：{d}\n  分片 {got}\n  代码 {CLS_NAMES}\n"
                                 f"（旧类别表的数据不能训 9 类模型）")
            for m in idx["frames"]:
                self.items.append((d, m, mm, idx))
        if not self.items:
            raise SystemExit(f"没有融合分片：{dirs}（数据集可能还在采集）")
        if limit:
            self.items = self.items[:limit]
        self.lidar = self.items[0][3]["lidar"]
        self.cam = self.items[0][3]["camera"]
        self.occ_cache = occ_cache or OccCache(cap=4000)

    def batch(self, sel, dev, fr, tab):
        """fr 里带 nd/stride/Hp/Wp/f/cx/cy（由 build_frustum 产出）。"""
        nd, stride, Hp, Wp = fr["nd"], fr["stride"], fr["Hp"], fr["Wp"]
        f, cx, cy = fr["f"], fr["cx"], fr["cy"]
        import torch as _t
        imgs, coords, feats, masks, pas, labs, dtgt, occt = [], [], [], [], [], [], [], []
        nch, az = self.lidar["channels"], self.lidar["azimuths"]
        for d, m, mm, idx in sel:
            img = load_cam(os.path.join(d, m["img"]), self.cam["w"], self.cam["h"])
            imgs.append(_t.from_numpy(img))
            rng = np.frombuffer(mm[m["off"]:m["off"] + nch * az * 2].tobytes(), dtype=np.uint16).reshape(nch, az)
            pts = decode_range(rng, tab, self.lidar)
            c, fe, mk = pillarize(pts)
            lab, p = load_labels(mm, m["off"], nch, az)
            coords.append(c.to(dev)); feats.append(fe.to(dev)); masks.append(mk.to(dev))
            pas.append(_t.from_numpy(p.astype(np.float32) / 8.0)[None])
            labs.append(_t.from_numpy(lab.astype(np.int64)))
            dtgt.append(_t.from_numpy(depth_targets(pts, self.cam, f, cx, cy, nd, stride, Hp, Wp)))
            o = self.occ_cache.get((mm.filename, m["off"]),
                                   lambda rng=rng: occupancy_from_range(rng, tab, self.lidar))
            occt.append(_t.from_numpy(o.astype(np.int64)))
        return (_t.stack(imgs).to(dev), coords, feats, masks, _t.stack(pas).to(dev),
                _t.stack(labs).to(dev), _t.stack(dtgt).to(dev), _t.stack(occt).to(dev))

def iou_and_objects(pred, gt, tb, want_objects=True):
    acc = {}
    for c in range(1, len(CLS_NAMES)):
        obs = gt > 0
        p, g = (pred == c) & obs, gt == c
        acc[c] = (int((p & g).sum()), int((p | g).sum()), int(g.sum()), int(p.sum()))
    # 与 train-bev 同一口径：实例指标只认可观测域里的预测（推理服务也是这么门控的）
    om = tb.object_counts(np.where(gt > 0, pred, 0), gt) if want_objects else None
    return acc, om

def run_epoch_data(model, data, items, dev, fr, tab, bs, mode, opt=None, w=None, lam_depth=1.0,
                   lam_occ=LAMBDA_OCC, wocc=None, skew=0):
    train = opt is not None
    model.train(train)
    # 雷达分支是冻结的（requires_grad=False），但 model.train() 会把它的 BatchNorm 也切到 train 模式，
    # 运行均值/方差照样被融合数据改写 —— 冻结的基线就不再等于载入的 ckpt。
    model.lidar.eval()
    tot = totd = toto = 0.0; nb = 0
    order = np.random.permutation(len(items)) if train else np.arange(len(items))
    for i in range(0, len(order) - (bs if train else 1) + 1, bs):
        sel = [items[j] for j in order[i:i + bs]]
        if not sel:
            continue
        img, coords, feats, masks, pas, labs, dtgt, occt = data.batch(sel, dev, fr, tab)
        out = model(img, coords, feats, masks, pas, mode=mode, skew=skew)
        logits, depth, occ = out[0], out[1], out[4]
        loss = F.cross_entropy(logits, labs, weight=w)
        # 深度辅助监督（雷达投影），只在有雷达深度的格上算
        dl = depth.permute(0, 2, 3, 1).reshape(-1, depth.shape[1])
        dt = dtgt.reshape(-1)
        m = dt >= 0
        if m.any():
            l2 = F.cross_entropy(dl[m], dt[m])
            loss = loss + lam_depth * l2
            totd += float(l2.detach())
        # 占据辅助监督：unknown 格不参与（与 train-bev.py 同一套口径与 λ）
        locc = torch.zeros((), device=dev)
        if occ is not None:
            mo = occt > 0
            if bool(mo.any()):
                locc = F.cross_entropy(occ.permute(0, 2, 3, 1)[mo], occt[mo] - 1, weight=wocc)
                loss = loss + lam_occ * locc
        if train:
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            opt.step()
        tot += float(loss.detach()); toto += float(locc.detach()); nb += 1
    return tot / max(1, nb), totd / max(1, nb), toto / max(1, nb)

@torch.no_grad()
def evaluate(model, data, items, dev, fr, tab, bs, mode, tb, skew=0, late=False, skew_lidar=0, shift_cam=0):
    model.eval()
    agg = {c: [0, 0, 0, 0] for c in range(1, len(CLS_NAMES))}
    objacc = {CLS_NAMES[c]: {k: 0 for k in tb.OBJECT_KEYS} for c in tb.OBJECT_CLASSES}
    conf = np.zeros((2, 2), np.int64)
    hall_mask = hall_sem = hall_occ = hall_any = n = 0
    for i in range(0, len(items), bs):
        sel = items[i:i + bs]
        img, coords, feats, masks, pas, labs, dtgt, occt = data.batch(sel, dev, fr, tab)
        if late:
            out = model(img, coords, feats, masks, pas, mode="front", skew=skew, skew_lidar=skew_lidar, shift_cam=shift_cam)
            fused, depth, llogit, clogit = out[0], out[1], out[2], out[3]
            occ = out[4]
            pred = merge_late(llogit, clogit)
        else:
            out = model(img, coords, feats, masks, pas, mode=mode, skew=skew, skew_lidar=skew_lidar, shift_cam=shift_cam)
            pred = out[0].argmax(1)
            occ = out[4]
        occp = (occ.argmax(1) + 1) if occ is not None else None
        for b in range(pred.shape[0]):
            pr = pred[b].cpu().numpy(); gt = labs[b].cpu().numpy()
            acc, om = iou_and_objects(pr, gt, tb)
            for c, (inter, union, g, p) in acc.items():
                agg[c][0] += inter; agg[c][1] += union; agg[c][2] += g; agg[c][3] += p
            for name, o in (om or {}).items():
                for k in tb.OBJECT_KEYS: objacc[name][k] += o[k]
            mv = gt == 0
            hall_mask += int(mv.sum()); hall_sem += int(((pr > 1) & mv).sum())
            if occp is not None:
                ot = occt[b].cpu().numpy()
                o3 = np.where(ot > 0, occp[b].cpu().numpy(), 0)    # 与推理服务同一套门控
                conf += tb.occ_confusion(o3, ot)
                h = (o3 == OCC_OCCUPIED) & mv
                hall_occ += int(h.sum()); hall_any += int((h | ((pr > 1) & mv)).sum())
            n += 1
    ious = {}
    for c in range(1, len(CLS_NAMES)):
        inter, union, g, p = agg[c]
        ious[CLS_NAMES[c]] = round(inter / max(1, union), 4)
    res = dict(mode=mode, skew_cells=skew, skew_lidar=skew_lidar, shift_cam=shift_cam, late=late, frames=n,
               miou=round(sum(ious.values()) / len(ious), 4), iou=ious,
               hallucination_rate=round(hall_sem / max(1, hall_mask), 5),
               hallucination_rate_occ=round(hall_occ / max(1, hall_mask), 5),
               hallucination_rate_any=round(hall_any / max(1, hall_mask), 5),
               masked_px=int(hall_mask), occupancy=tb.occ_report(conf), objects=tb.object_report(objacc))
    res["vehicle_object"] = res["objects"]["vehicle"]              # 兼容旧字段名
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--train-prefix", nargs="+", default=["tr-", "pd-", "hw-"])
    # 不含 hw-：它同时在训练前缀里（只有 hw-9601 一个分片），留着就是在训练帧上评测。下面另有硬断言。
    ap.add_argument("--test-prefix", nargs="+", default=["te-", "va-", "tt-"])
    ap.add_argument("--lidar-ckpt", default="model/bev.pt")
    ap.add_argument("--ep-cam", type=int, default=10)
    ap.add_argument("--ep-fuse", type=int, default=10)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lambda-occ", type=float, default=LAMBDA_OCC)
    ap.add_argument("--occ-pos-weight", default="auto",
                    help="占据头 occupied 类的损失权重：auto=sqrt 平衡（与 train-bev.py 同一套），1.0=不加权")
    ap.add_argument("--occ-cache", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="model/fusion.pt")
    ap.add_argument("--init-from", default="", help="先载入已有权重再训练（例如只重训融合阶段）")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tb = load_tb()
    cache = OccCache(cap=a.occ_cache)
    data = FusionData(a.train, debug=True, prefixes=a.train_prefix, limit=a.limit, occ_cache=cache)
    test = FusionData(a.test, debug=True, prefixes=a.test_prefix, occ_cache=cache)
    leak = {os.path.realpath(d) for d, _, _, _ in data.items} & {os.path.realpath(d) for d, _, _, _ in test.items}
    if leak:
        raise SystemExit(f"测试集与训练集共用分片（数据泄漏）：{sorted(leak)}")
    if a.limit:
        test.items = test.items[:max(8, a.limit // 4)]
    print(f"设备 {dev} | 训练帧 {len(data.items)} | 测试帧 {len(test.items)} | 相机 {data.cam['w']}x{data.cam['h']} fov {data.cam['fov']}", flush=True)
    lidar = data.lidar; nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    nd, stride = 32, 8
    fidx, fok, depths, f, cx, cy, Hp, Wp = build_frustum(data.cam, nd=nd, stride=stride)
    fr = dict(nd=nd, stride=stride, f=f, cx=cx, cy=cy, Hp=Hp, Wp=Wp)
    ck = torch.load(a.lidar_ckpt, map_location=dev, weights_only=False)
    if ck.get("classes") != CLS_NAMES:
        raise SystemExit(f"雷达 ckpt 类别表与代码不一致：{a.lidar_ckpt}\n  ckpt {ck.get('classes')}\n"
                         f"  代码 {CLS_NAMES}\n先用 train-bev.py 用同一套类别表重训雷达分支")
    nocc_ck = len(OCC_NAMES) if any(k.endswith("occ_head.weight") for k in ck["state"]) else 0
    nocc = len(OCC_NAMES) if a.lambda_occ > 0 else 0
    model = FusionNet(len(CLS_NAMES), nd=nd, stride=stride, nocc=nocc).to(dev)
    model.frustum_idx = fidx.to(dev)
    model.frustum_ok = fok.to(dev, torch.float32)
    # 雷达分支按 ckpt 的实际形状建（旧 ckpt 没有占据头就用 nocc=0 的等价结构），再 strict 载入。
    # 【必须先 load ckpt】make_bevnet 只按形状**建**网络、权重是随机初始化的；原来这里直接把这份
    # 随机权重拷进 model.lidar，下面的"集成自检"拿随机对随机比，于是恒为 100%（fusion9.pt 的
    # 雷达分支因此是随机的：自带消融里 lidar mIoU 0.0096）。
    ref_net = make_bevnet(ck["state"]).to(dev).eval()
    ref_net.load_state_dict(ck["state"])
    model.lidar.load_state_dict(ref_net.state_dict())
    print(f"雷达 ckpt {a.lidar_ckpt}：{len(ck['classes'])} 类"
          f"{'（含占据头）' if nocc_ck else '（无占据头：lidar 模式的占据指标将跳过）'}", flush=True)
    for p in model.lidar.parameters():
        p.requires_grad_(False)
    print(f"参数量 {sum(p.numel() for p in model.parameters())/1e6:.3f} M（其中雷达分支 {sum(p.numel() for p in model.lidar.parameters())/1e6:.3f} M 已冻结）| λ_occ {a.lambda_occ}", flush=True)

    # 权重：从训练标签统计
    cnt = np.zeros(len(CLS_NAMES), np.int64)
    for d, m, mm, idx in tb.spread(data.items):     # 均匀间隔取样，理由见 train-bev.spread
        lab, _ = load_labels(mm, m["off"], nch, az)
        cnt += np.bincount(lab.ravel(), minlength=len(CLS_NAMES))
    obs = cnt[1:].sum()
    w = np.ones(len(CLS_NAMES), np.float64)
    for c in range(1, len(CLS_NAMES)):
        w[c] = math.sqrt(obs / max(1.0, cnt[c] * (len(CLS_NAMES) - 1)))
    w = torch.tensor(np.clip(w, 0.2, 50.0), dtype=torch.float32, device=dev); w[0] = 0
    if str(a.occ_pos_weight).lower() == "auto":
        # 与 train-bev.py 同一套 sqrt 平衡；这里把 (dir, meta, mm, idx) 折成 helper 要的 (meta, mm)
        wpos, npos, nneg = tb.occ_pos_weight([(m, mm) for _, m, mm, _ in data.items], nch, az, tab, lidar, cache)
    else:
        wpos = float(a.occ_pos_weight); npos = nneg = 0
    wocc = torch.tensor([1.0, wpos], dtype=torch.float32, device=dev)
    print(f"占据权重 w[free,occupied]={[1.0, round(wpos, 3)]}（occupied 像素 {npos} / free 像素 {nneg}）", flush=True)
    print("观测域内占比:", {CLS_NAMES[i]: f"{100*cnt[i]/max(1,obs):.3f}%" for i in range(1, len(CLS_NAMES))}, flush=True)

    # 先验证：融合模型里的雷达分支必须与已训模型逐元素一致。
    # 必须 model.eval()：BatchNorm 在 train 模式下用批统计（2 帧 vs 1 帧不一样），
    # 以前这个自检一直是 99.67% 而不是 100%，就是被 BN 的批统计坑的（不是权重不一致）。
    # 另外 cuDNN 按 batch 形状选卷积算法：batch=2 与 batch=1 的 logits 实测差 ~2e-5（同形状下为 0.0），
    # 边界格的 argmax 偶尔翻 0~3 格。所以同时报 max|Δlogit|，只盯 argmax 一致率会把浮点噪声
    # 误读成"权重不一致"（实测：同一 batch 形状下 65536/65536，max|Δlogit|=0.0）。
    chk = test.items[:2]
    img, coords, feats, masks, pas, labs, dtgt, occt = data.batch(chk, dev, fr, tab)
    model.eval()
    with torch.no_grad():
        out = model(img, coords, feats, masks, pas, mode="lidar")
        mine = out[0].argmax(1)[0].cpu().numpy()
        mine_l = out[0][0].cpu()
        pts = decode_range(np.frombuffer(test.items[0][2][test.items[0][1]["off"]:test.items[0][1]["off"] + nch * az * 2].tobytes(), dtype=np.uint16).reshape(nch, az), tab, lidar)
        c, fe, mk = pillarize(pts)
        lab0, pas0 = load_labels(test.items[0][2], test.items[0][1]["off"], nch, az)
        rl = ref_net([c.to(dev)], [fe.to(dev)], [mk.to(dev)], torch.from_numpy(pas0.astype(np.float32) / 8.0)[None, None].to(dev))[0][0].cpu()
        ref = rl.argmax(0).numpy()
        same = int((mine == ref).sum())
        dmax = float((mine_l - rl).abs().max())
        # 占据目标自检：同一帧的几何占据 vs 批量里的占据目标必须逐格相同（缓存/切片不能串帧）
        geo = occupancy_from_range(
            np.frombuffer(test.items[0][2][test.items[0][1]["off"]:test.items[0][1]["off"] + nch * az * 2].tobytes(),
                          dtype=np.uint16).reshape(nch, az), tab, lidar)
        occ_same = int((geo == occt[0].cpu().numpy()).sum())
    print(f"雷达分支集成自检: 与已训模型一致 {same}/{N*N} ({100*same/(N*N):.2f}%)，"
          f"logits max|Δ| {dmax:.3e}（batch 形状不同时 cuDNN 会有 ~1e-5 噪声）", flush=True)
    print(f"占据目标自检: 与 occupancy_from_range 一致 {occ_same}/{N*N} ({100*occ_same/(N*N):.2f}%)", flush=True)

    t0 = time.time()
    if a.init_from and os.path.exists(a.init_from):
        prev = torch.load(a.init_from, map_location=dev, weights_only=False)
        miss = model.load_state_dict(prev["state"], strict=False)
        print(f"从 {a.init_from} 载入（缺失 {len(miss.missing_keys)} 项）", flush=True)
    if a.ep_cam == 0 and a.ep_fuse == 0 and os.path.exists(a.out):
        prev = torch.load(a.out, map_location=dev, weights_only=False)
        model.load_state_dict(prev["state"])
        print(f"eval-only：已载入 {a.out}（跳过训练）", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    for ep in range(a.ep_cam):
        for p in model.lidar.parameters(): p.requires_grad_(False)
        loss, dl, oc = run_epoch_data(model, data, data.items, dev, fr, tab, a.bs, "camera", opt=opt, w=w,
                                      lam_occ=a.lambda_occ, wocc=wocc)
        msg = f"[相机] epoch {ep+1}/{a.ep_cam} loss {loss:.4f} depth {dl:.4f} {time.time()-t0:.0f}s"
        if (ep + 1) % 5 == 0:
            r = evaluate(model, test, test.items[:60], dev, fr, tab, a.bs, "camera", tb)
            msg += f" | test mIoU {r['miou']:.4f} veh {r['iou']['vehicle']:.4f}"
        print(msg, flush=True)
    cam_state = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(("cam_bb", "cam_head"))}

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    for ep in range(a.ep_fuse):
        loss, dl, oc = run_epoch_data(model, data, data.items, dev, fr, tab, a.bs, "front", opt=opt, w=w,
                                      lam_occ=a.lambda_occ, wocc=wocc)
        msg = f"[融合] epoch {ep+1}/{a.ep_fuse} loss {loss:.4f} (occCE {oc:.4f}) {time.time()-t0:.0f}s"
        if (ep + 1) % 5 == 0:
            r = evaluate(model, test, test.items[:60], dev, fr, tab, a.bs, "front", tb)
            msg += (f" | test mIoU {r['miou']:.4f} veh {r['iou']['vehicle']:.4f}"
                    f" occ mIoU {r['occupancy']['miou']:.4f}")
        print(msg, flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.ep_cam or a.ep_fuse:
        torch.save({"state": model.state_dict(), "cam": cam_state, "classes": CLS_NAMES,
                "lidar": lidar, "camera": data.cam, "grid": {"n": N, "cell": G, "half": HALF},
                "version": 2, "occ": {"n": len(OCC_NAMES), "names": OCC_NAMES, "unknown": 0,
                                      "step": OCC_STEP, "min_height": OCC_MIN_HEIGHT,
                                      "lambda": a.lambda_occ, "pos_weight": float(wpos)},
                    "frustum": {"nd": nd, "stride": stride, "dmin": 1.0, "dmax": 60.0}}, a.out)
    print(f"模型已存 {a.out} | 总耗时 {time.time()-t0:.0f}s | 占据缓存命中 {cache.hits}/未命中 {cache.miss}", flush=True)

    # ---- 消融矩阵 ----
    print("\n=== 消融矩阵（测试集，可观测域口径）===", flush=True)
    res = []
    for name, kw in [("lidar", dict(mode="lidar")), ("camera", dict(mode="camera")),
                     ("front", dict(mode="front")), ("late", dict(mode="front", late=True)),
                     # 相机侧错位（分支弱，影响应很小 —— 这本身就是个结论）
                     ("front+skewC2", dict(mode="front", skew=2)), ("front+skewC6", dict(mode="front", skew=6)),
                     # 雷达侧错位：主导模态的错位，融合与晚期融合都跑一遍
                     ("front+skewL2", dict(mode="front", skew_lidar=2)),
                     ("front+skewL6", dict(mode="front", skew_lidar=6)),
                     ("front+skewL12", dict(mode="front", skew_lidar=12)),
                     ("late+skewL6", dict(mode="front", late=True, skew_lidar=6)),
                     # 相机外参横向偏差（0.5m / 1m）
                     ("front+shiftC2", dict(mode="front", shift_cam=2)),
                     ("front+shiftC4", dict(mode="front", shift_cam=4))]:
        r = evaluate(model, test, test.items, dev, fr, tab, a.bs, tb=tb, **kw)
        res.append(r)
        vo = r.get("vehicle_object", {})
        ob = r["objects"]
        print(f"  {name:14s} mIoU {r['miou']:.4f} | vehicle IoU {r['iou']['vehicle']:.4f} | "
              f"车辆级 P/R/F1 {vo.get('precision',0):.3f}/{vo.get('recall',0):.3f}/{vo.get('f1',0):.3f} | "
              f"occ IoU {r['occupancy']['miou']:.4f}"
              f"(free {r['occupancy']['free']['iou']:.3f}/pos {r['occupancy']['occupied']['iou']:.3f}) | "
              f"moto gt {ob['motorcycle']['gt_objects']} ped gt {ob['pedestrian']['gt_objects']} | "
              f"幻觉(语义) {r['hallucination_rate']:.4f}", flush=True)
    json.dump(res, open(a.out + ".ablation.json", "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
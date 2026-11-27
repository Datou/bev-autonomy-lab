# verify-serve.py — 校验"面板实际会走的推理路径"与"训练时的路径"完全等价。
#
# 面板发的是 JS(encodeRangeImage/encodePassage) 编码出来的字节；服务收到后自己解码、pillar 化、前向。
# 训练时的路径是 Python 直接读数据集分片。两者必须给出逐字节相同的类别图 ——
# 否则模型在 app 里的表现和评测数字对不上，而且极难查（这类不一致是静默的）。
import json, os, sys, time
import numpy as np
import torch, urllib.request
from bev_common import CLS_NAMES, N, direction_table, load_shard, frame_points, load_labels, pillarize, BEVNet

CKPT = "model/bev.pt"
URL = "http://127.0.0.1:8765/bev"
SHARD = "data/test-traffic"
K = 3                      # 抽查前 K 帧

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
lidar = ck["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
tab = direction_table(lidar)
model = BEVNet(len(CLS_NAMES)).eval(); model.load_state_dict(ck["state"])
idx, mm = load_shard(SHARD)

print(f"抽查 {SHARD} 前 {K} 帧：本地(训练路径) vs HTTP 服务")
bad = 0
for m in idx["frames"][:K]:
    # 训练路径
    pts = frame_points(mm, m, tab, lidar, nch, az)
    c, f, mk = pillarize(pts)
    lab, pas = load_labels(mm, m["off"], nch, az)
    with torch.no_grad():
        pred = model([c], [f], [mk], torch.from_numpy(pas.astype(np.float32) / 8.0)[None, None]).argmax(1)[0].numpy()
    pred = pred.astype(np.uint8); pred[pas <= 0] = 0
    # HTTP 路径：把数据集里的原始字节直接发给服务（与面板发的格式完全一致）
    off = m["off"]
    body = mm[off:off + nch * az * 2].tobytes() + mm[off + nch * az * 2 + N * N: off + nch * az * 2 + 2 * N * N].tobytes()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/octet-stream"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = np.frombuffer(r.read(), dtype=np.uint8).reshape(N, N)
    ms = (time.time() - t0) * 1000
    same = int((out == pred).sum()); tot = N * N
    diff = tot - same
    cls_out = {CLS_NAMES[i]: int((out == i).sum()) for i in range(6) if (out == i).any()}
    print(f"  帧 off={off}: HTTP {ms:.0f}ms | 与服务一致 {same}/{tot} (不一致 {diff}) | 输出类别分布 {cls_out}")
    if diff: bad += 1
print("结论:", "HTTP 路径与训练路径逐字节一致 ✓" if bad == 0 else f"有 {bad} 帧不一致 ✗")
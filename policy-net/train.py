"""Behavior cloning from recorded FRONT-FUSION observations, episode-disjoint splits.

Training uses PyTorch; the exported dense network runs in browser JS on CPU.
No simulator import, no truth labels, no map lane nodes. Teacher trajectories
are supervision only. This does not turn imitation error into a safety claim.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

parser = argparse.ArgumentParser()
parser.add_argument("--train", nargs="+", required=True, help="episode .meta.json files")
parser.add_argument("--val", nargs="+", required=True)
parser.add_argument("--test", nargs="+", default=[])
parser.add_argument("--out", required=True)
parser.add_argument("--epochs", type=int, default=120)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()
torch.manual_seed(42)
torch.set_num_threads(4)


def load(paths):
    rows, metadata, ids = [], [], set()
    for name in paths:
        path = Path(name)
        meta = json.loads(path.read_text(encoding="utf8"))
        key = f"{meta['type']}-{meta['seed']}"
        if key in ids:
            raise ValueError(f"duplicate episode: {key}")
        ids.add(key)
        if meta["mode"] != "collect" or meta["teacherRouteHint"] or not meta["replay"]:
            raise ValueError(f"invalid teacher episode: {path}")
        if "front-fusion" not in meta["perception"]:
            raise ValueError("fusion observations required")
        data_path = path.with_name(path.name.replace(".meta.json", ".f32.gz"))
        raw = gzip.decompress(data_path.read_bytes())
        count, dim = meta["samples"], meta["inputs"] + meta["spec"]["outputs"]
        a = np.frombuffer(raw, "<f4").reshape(count, dim).copy()
        if not np.isfinite(a).all():
            raise ValueError(f"non-finite data: {path}")
        meta["sha256"] = hashlib.sha256(raw).hexdigest()
        rows.append(a)
        metadata.append(meta)
    return np.concatenate(rows), metadata, ids


train, train_meta, train_ids = load(args.train)
val, val_meta, val_ids = load(args.val)
test, test_meta, test_ids = load(args.test) if args.test else (None, [], set())
if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
    raise ValueError("train/validation/test episodes overlap")
spec, inputs = train_meta[0]["spec"], train_meta[0]["inputs"]
for m in train_meta + val_meta + test_meta:
    if m["spec"] != spec or m["inputs"] != inputs:
        raise ValueError("input schema mismatch")
net = nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 48)).to(args.device)
optimizer = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=1e-4)
tx = torch.from_numpy(train[:, :inputs]).to(args.device)
ty = torch.from_numpy(train[:, inputs:]).to(args.device)
vx = torch.from_numpy(val[:, :inputs]).to(args.device)
vy = torch.from_numpy(val[:, inputs:]).to(args.device)


def loss_fn(pred, target):
    # Near-term speed and stopping errors matter even in long static queues.
    error = (pred.reshape(-1, 16, 3) - target.reshape(-1, 16, 3)).square()
    return (error * torch.tensor([2., 1., 2.], device=pred.device)).mean()


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
best, best_epoch, history, started = float("inf"), 0, [], time.monotonic()
for epoch in range(1, args.epochs + 1):
    net.train()
    order = torch.randperm(len(tx), device=args.device)
    for batch in order.split(128):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(net(tx[batch]), ty[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2)
        optimizer.step()
    net.eval()
    with torch.inference_mode():
        score = sum(loss_fn(net(x), y).item() * len(x) for x, y in zip(vx.split(256), vy.split(256))) / len(vx)
    history.append({"epoch": epoch, "validation_loss": score})
    if score < best:
        best, best_epoch = score, epoch
        torch.save(net.state_dict(), out / "candidate.pt")
    if epoch == 1 or epoch % 10 == 0:
        print(json.dumps({"epoch": epoch, "val": score, "best_epoch": best_epoch}), flush=True)
    if epoch - best_epoch >= 20:
        break
net.load_state_dict(torch.load(out / "candidate.pt", map_location=args.device, weights_only=True))
net.eval()


def evaluate(a, ablation=None):
    x = torch.from_numpy(a[:, :inputs].copy()).to(args.device)
    if ablation == "no_bev":
        x[:, :5120] = 0
    if ablation == "no_context":
        x[:, 5120:] = 0
    with torch.inference_mode():
        pred = torch.cat([net(batch) for batch in x.split(256)]).cpu().numpy().reshape(-1, 16, 3)
    true = a[:, inputs:].reshape(-1, 16, 3)
    physical = (pred - true) * np.array([20, 40, 20])
    distance = np.linalg.norm(physical[:, 1:, :2], axis=-1)
    stops = true[:, 1, 2] * 20 < .1
    return {"rows": len(a), "ade_m": float(distance.mean()), "fde_m": float(distance[:, -1].mean()),
            "speed_0_2s_mae_mps": float(abs(physical[:, 1, 2]).mean()),
            "teacher_stop_frames": int(stops.sum()),
            "unsafe_move_on_teacher_stop": int((stops & (pred[:, 1, 2] * 20 > .5)).sum())}


layers = []
for layer in net:
    if isinstance(layer, nn.Linear):
        layers.append({"weight": layer.weight.detach().cpu().flatten().tolist(), "bias": layer.bias.detach().cpu().tolist()})
export = {"spec": spec, "name": "bev-policy-bc-v1", "trainingSeeds": sorted(train_ids), "validationSeeds": sorted(val_ids),
          "params": sum(p.numel() for p in net.parameters()), "acceptedForDeployment": False, "layers": layers}
(out / "candidate.json").write_text(json.dumps(export, separators=(",", ":")), encoding="utf8")
# Cross-runtime fixture uses an actual held-out observation, not a synthetic zero vector.
with torch.inference_mode():
    y = net(vx[:1]).cpu().numpy()[0]
(out / "parity.json").write_text(json.dumps({"input": val[0, :inputs].tolist(), "output": y.tolist()}), encoding="utf8")
report = {"params": export["params"], "best_epoch": best_epoch, "seconds": time.monotonic() - started,
          "splits": {key: [{"episode": f"{m['type']}-{m['seed']}", "sha256": m["sha256"], "samples": m["samples"]} for m in metas]
                     for key, metas in [("train", train_meta), ("val", val_meta), ("test", test_meta)]},
          "train": evaluate(train), "val": evaluate(val), "test": evaluate(test) if test is not None else None,
          "test_no_bev": evaluate(test, "no_bev") if test is not None else None,
          "test_no_context": evaluate(test, "no_context") if test is not None else None,
          "history": history, "acceptedForDeployment": False}
(out / "training-report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)

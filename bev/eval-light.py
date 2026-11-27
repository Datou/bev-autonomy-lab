"""Evaluate a frozen light classifier on an independent captured split, optionally through /light."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from light_common import LIGHT_LABELS, load_light, crops_to_tensor, infer_lights


def evaluate(data, checkpoint, confidence=0.985, serve_url=None):
    data, checkpoint = Path(data), Path(checkpoint)
    index = json.loads((data / "index.json").read_text())
    frames, crop, count = index["frames"], index["crop"], index["count"]
    if not count or len(frames) != count:
        raise ValueError("empty or inconsistent dataset")
    raw = (data / "crops.bin").read_bytes()
    if len(raw) != count * crop * crop * 3:
        raise ValueError("dataset byte count mismatch")
    torch.set_num_threads(4)
    net, ckpt = load_light(checkpoint, "cpu")
    if ckpt["labels"] != LIGHT_LABELS:
        raise ValueError("checkpoint class order mismatch")
    y = np.array([LIGHT_LABELS.index(f["label"]) for f in frames])
    x = np.frombuffer(raw, np.uint8).reshape(count, crop, crop, 3)
    batches, server_delta = [], 0.0
    connection = None
    if serve_url:
        u = urlsplit(serve_url)
        connection = http.client.HTTPConnection(u.hostname, u.port, timeout=20)
    try:
        for start in range(0, count, 128):
            body = x[start:start + 128].tobytes()
            n = min(128, count - start)
            probabilities = infer_lights(net, crops_to_tensor(body, n), "cpu")
            if connection:
                connection.request("POST", f"/light?n={n}", body, {"Content-Type": "application/octet-stream"})
                response = connection.getresponse(); served = response.read()
                if response.status != 200 or len(served) != n * 3 * 4:
                    raise RuntimeError(f"/light HTTP {response.status}, {len(served)} bytes")
                served = np.frombuffer(served, "<f4").reshape(n, 3)
                server_delta = max(server_delta, float(np.max(np.abs(probabilities - served))))
                probabilities = served
            batches.append(probabilities)
    finally:
        if connection: connection.close()
    probabilities = np.concatenate(batches)
    predicted = probabilities.argmax(1)
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (y, predicted), 1)
    green = (predicted == 2) & (probabilities[:, 2] >= confidence)
    dangerous = int(((y != 2) & green).sum())
    recall = float(((y == 2) & green).sum() / max(1, (y == 2).sum()))
    accuracy = float((predicted == y).mean())
    report = {
        "data": str(data), "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(), "labels": LIGHT_LABELS, "count": count,
        "seeds": sorted({f["seed"] for f in frames}), "accuracy": accuracy, "confusion": confusion.tolist(),
        "confidence": confidence, "red_to_green": int(confusion[0, 2]), "amber_to_green": int(confusion[1, 2]),
        "unsafe_green_at_threshold": dangerous, "green_recall_at_threshold": recall,
        "accepted_green": int(green.sum()), "server_checked": bool(serve_url), "server_max_probability_delta": server_delta,
        "gate": {"min_accuracy": 0.99, "max_unsafe_green": 0, "min_green_recall": 0.95},
    }
    report["passed"] = accuracy >= 0.99 and dangerous == 0 and recall >= 0.95 and server_delta <= 1e-6
    report["by_pixels"] = {}
    diameters = np.array([f["lampPx"] for f in frames])
    for lo, hi in [(0, 5), (5, 8), (8, 100)]:
        mask = (diameters >= lo) & (diameters < hi)
        if mask.any(): report["by_pixels"][f"{lo}-{hi}"] = {"count": int(mask.sum()), "accuracy": float((predicted[mask] == y[mask]).mean())}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True); parser.add_argument("--ckpt", required=True)
    parser.add_argument("--confidence", type=float, default=0.985)
    parser.add_argument("--serve-url"); parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = evaluate(args.data, args.ckpt, args.confidence, args.serve_url)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report["passed"] else 2)

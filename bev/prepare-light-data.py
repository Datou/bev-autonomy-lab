"""Validate disjoint seeds, assemble trainval, and audit/filter exact RGB duplicates without labels."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()
root = Path(args.root)
loaded, seed_sets = {}, {}
for name in ("train", "val", "test"):
    index = json.loads((root / name / "index.json").read_text())
    raw = (root / name / "crops.bin").read_bytes()
    if index["crop"] != 32 or len(index["frames"]) != index["count"] or len(raw) != index["count"] * 3072:
        raise ValueError(f"invalid dataset: {name}")
    loaded[name] = index, raw
    seed_sets[name] = {f["seed"] for f in index["frames"]}
if any(seed_sets[a] & seed_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
    raise ValueError("train/val/test seed overlap")


def write_split(name, frames, raw):
    directory = root / name
    directory.mkdir(exist_ok=True)
    index = {"crop": 32, "count": len(frames), "frames": frames}
    path = directory / "index.json"
    if path.exists() and json.loads(path.read_text()) != index:
        raise ValueError(f"refusing to overwrite different data: {path}")
    binary = directory / "crops.bin"
    if binary.exists() and binary.read_bytes() != raw:
        raise ValueError(f"refusing to overwrite different data: {binary}")
    path.write_text(json.dumps(index), encoding="utf8")
    binary.write_bytes(raw)


write_split("trainval", loaded["train"][0]["frames"] + loaded["val"][0]["frames"], loaded["train"][1] + loaded["val"][1])
seen, audit = set(), {}
for name, (index, raw) in loaded.items():
    local, kept, chunks = set(), [], []
    for i, frame in enumerate(index["frames"]):
        crop = raw[i * 3072:(i + 1) * 3072]
        key = hashlib.sha256(crop).hexdigest()
        if key not in seen and key not in local:
            kept.append(frame); chunks.append(crop)
        local.add(key)
    seen.update(local)
    audit[name] = {"original": index["count"], "unique": len(local), "novel": len(kept)}
    if name != "train": write_split(name + "-unique", kept, b"".join(chunks))
(root / "rgb-overlap-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
print(json.dumps(audit, indent=2))

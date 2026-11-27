# Small driving policy

This directory contains the standalone behavior-cloning policy core. It consumes the normalized observation tensor produced by a client and exports a browser-readable JSON checkpoint.

The policy is an experimental research model. It is not a deployment-ready autonomous-driving system and no checkpoint is included here as an accepted production model.

## Files

- `encode.js` defines the input whitelist and tensor encoding.
- `train.py` trains the PyTorch MLP from externally collected observation/action rows.
- `network.js` implements the matching JavaScript forward pass and action decoder.
- `export-runtime.mjs` and `check-export.mjs` export and verify browser-runtime weights.

## Training and export

Data is intentionally external to this repository. The training file format is gzip-compressed float32 rows with a JSON schema and episode metadata.

```powershell
python train.py --train path/to/train.meta.json --val path/to/val.meta.json --test path/to/test.meta.json --out out/model
node check-export.mjs out/model/candidate.json out/model/parity.json out/model/js-parity.json
```

The encoder accepts BEV features, vehicle state history, navigation scalars, light classification, perception age, and vehicle footprint. It does not accept simulator objects, absolute pose, teacher debug state, or raw camera pixels.

The decoder enforces physical output bounds and non-decreasing forward distance. Those checks do not replace collision checking, traffic-rule logic, or a safety controller.

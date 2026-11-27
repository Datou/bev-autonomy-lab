# BEV perception stack

This directory contains the released training and serving path for a camera–LiDAR BEV model.

## Components

- `bev_common.py` is the shared preprocessing and network definition used by training, evaluation, and serving.
- `train-bev.py` trains the LiDAR point-pillar semantic and occupancy model.
- `train-fusion.py` trains the camera branch and same-tick front-fusion model.
- `train-light.py` trains the three-class traffic-light head.
- `eval-bev.py` and `eval-light.py` evaluate frozen checkpoints.
- `bev-serve.py` exposes `/bev`, `/bev2`, `/health`, and `/light` for a local client.
- `classes.json` is the checked-in class-table source used to detect label drift.
- `model/` contains trained checkpoints and evaluation metadata.

## Data layout

Training scripts expect externally generated shard directories containing `index.json` and `frames.bin`. A typical command is:

```powershell
python train-bev.py --train data/v5 --val data/v5 --test data/v5 --out model/my-bev.pt
python train-fusion.py --train data/v5/fusion --test data/v5/fusion --lidar-ckpt model/bev-v5mix.pt --out model/my-fusion.pt
```

The datasets and simulator capture tools are intentionally outside this release. Use the model metadata in `model/` to match class order, sensor geometry, and evaluation protocol.

## Serving

```powershell
$env:BEV_CKPT = 'model/fusion-v5.pt'
$env:LIGHT_CKPT = 'model/light_head_kenney.pt'
$env:BEV_PORT = '8765'
python bev-serve.py
```

The service is a local research endpoint. It does not call an external decision API and does not include simulator or Reality View code.

# BEV Autonomy Lab

Camera–LiDAR BEV perception and local driving-policy research code extracted from the Brilliant course project.

This repository is a **secondary development based on the JevPilot autonomous-driving project** by Standard Agents. The released code keeps the project’s BEV/front-fusion training work, evaluation tools, inference service, trained checkpoints, and independent LiDAR geometry PoC. The JEV simulator and the unfinished Reality View pipeline are deliberately excluded.

## Preview

The screenshot shows the current sensor-fusion view with the navigation summary inside the NAVI panel, nearby traffic, and a red traffic light.

![BEV sensor-fusion overview](docs/overview.png)

The animated overview cycles through the closed-loop view, the BEV representation, and the LiDAR point cloud.

![BEV and LiDAR perception overview](docs/perception-overview.gif)

## Contents

- `bev/` contains the shared preprocessing/model definitions, BEV and front-fusion training code, evaluation scripts, HTTP inference service, and checkpoints.
- `policy-net/` contains the small driving-policy encoder, PyTorch training script, and browser-runtime export code. No policy checkpoint is claimed as a deployment-ready model.
- `lidar-poc/` contains the isolated LiDAR collider and visibility tests.

## Checkpoints

The `bev/model/` directory keeps the latest training/runtime checkpoints together with their evaluation metadata. The primary online pair is:

```text
bev/model/fusion-v5.pt
bev/model/light_head_kenney.pt
```

`bev/model/bev-v5mix.pt` is kept as the latest LiDAR initializer for reproducing front-fusion training.

The checkpoints are project artifacts. Their training datasets are not included in this repository. Keep datasets outside Git and pass their directories to the training scripts.

## Quick start

Create a Python environment with PyTorch, NumPy, Pillow, and SciPy. Start the local service from `bev/`:

```powershell
cd bev
$env:BEV_CKPT = 'model/fusion-v5.pt'
$env:LIGHT_CKPT = 'model/light_head_kenney.pt'
$env:BEV_PORT = '8765'
python bev-serve.py
```

The service accepts the documented `/bev2` and `/light` local HTTP protocols. Training and evaluation entry points are `train-bev.py`, `train-fusion.py`, `train-light.py`, `eval-bev.py`, and `eval-light.py`.

## BEV service check

The BEV panel requires the local inference service to be running. Verify the checkpoint and CUDA device before connecting a client:

```powershell
Invoke-WebRequest http://127.0.0.1:8765/health | Select-Object -ExpandProperty Content
```

The response should report `ckpt: model/fusion-v5.pt`, `dev: cuda`, `has_camera: true`, and `bev_disabled: null`. A blank BEV panel means the client cannot reach the service or the service rejected the frame.

## Provenance

The perception and policy code was developed as a secondary development based on JevPilot. The upstream project is available at [standardagents/jevpilot](https://github.com/standardagents/jevpilot). This repository does not include the upstream simulator or its external decision service. See `UPSTREAM.md` for the audited upstream reference and the scope of the extraction.

## Scope and limitations

This release is a research and teaching stack for sensor fusion and local policy learning. It does not provide a complete vehicle-control product, a safety case, or a finished Reality View implementation. The simulator-bound data-capture and closed-loop harness files were left out with the simulator.

Training data, generated logs, and intermediate artifacts are intentionally excluded. The released checkpoints reproduce the recorded model configurations, while full retraining requires compatible datasets and a CUDA-capable PyTorch environment.


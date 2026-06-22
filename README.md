# Piper-XVLA

Florence-2 X-VLA real-robot deployment pipeline for the AgileX Piper arm.

Dual-camera (global + wrist), CAN-bus, domain-conditioned action chunking.

![rollout demo](docs/rollout_demo.gif)

*Sample dual-view from collected dataset: global cam (left) + wrist cam (right).*

## Quick Start — Real Robot Deployment

```bash
# CAN up
sudo ip link set can0 type can bitrate 1000000 && sudo ip link set up can0

# Run (56k model, default params)
bash scripts/run_xvla_deploy.sh

# Override task or params
TASK="pick green" bash scripts/run_xvla_deploy.sh
MAX_DELTA_RAD=0.05 ACTION_SMOOTH=0.4 bash scripts/run_xvla_deploy.sh

# Dry run (no hardware)
DRY_RUN=1 AUTO_START=1 bash scripts/run_xvla_deploy.sh
```

### Tuning Parameters

| Param | Default | Effect |
|-------|---------|--------|
| `MAX_DELTA_RAD` | 0.05 | Per-step joint delta clamp |
| `ACTION_SMOOTH` | 0.5 | EMA smoothing (0=off, higher=smoother) |
| `MAX_DELTA_GRIPPER_M` | 0.004 | Per-step gripper delta clamp |
| `ENSEMBLE_SIZE` | 0 | Temporal ensemble blending (0=off) |
| `ENSEMBLE_WEIGHT` | 0.5 | Ensemble exponential decay |
| `EXEC_HORIZON` | (default chunk) | Set to `--exec-horizon 1` for per-frame re-inference |

### Safety Gates (always active)

- J2 delta stop (0.10 rad/step)
- J2 range guard ([−0.1, 2.0])
- Wrist freeze @ J2 > 1.45
- Stagnation detection
- Ready-state confirmation

## Dataset

`data/single_cube_line4pos_40_10ep/` — 10-episode thinned subset of the 40-ep
single-cube Piper dataset. Supports `--dataset` flag in deploy scripts for
start-guard qpos checking and normalization stats.

Video files are not included (too large). For full dataset, use the complete
version from the training server or re-collect with the scripts below.

## Collection Scripts

```bash
# Interactive 2-cam collection with language tasks
python scripts/collect_smolvla_dataset.py \
  --can-port can0 \
  --global-camera /dev/video6 --wrist-camera /dev/video4

# Two-object random placement (green/blue)
python scripts/record_two_object_language_random.py \
  --can-port can0 \
  --total-episodes 100

# Check hardware readiness
python scripts/check_collection_readiness.py
```

## Piper Schema

| Key | Shape | Note |
|-----|-------|------|
| `observation.state` | (7,) | j1, j2, j3, j4, j5, j6, gripper |
| `action` | (7,) | same order, absolute |
| `observation.images.global_rgb` | (3, 480, 640) | CHW, float32 [0,1] |
| `observation.images.wrist_rgb` | (3, 480, 640) | CHW, float32 [0,1] |

## Dependency

Requires `../piper-smallvla/src` on PYTHONPATH for `piper_smolvla` hardware module.
The deploy wrapper `run_xvla_deploy.sh` sets this up automatically.

## Model Checkpoints

Place downloaded checkpoints under `/home/huatec/models/<step>/pretrained_model/`:

```bash
rsync -avP huatecserver@192.168.3.213:/path/to/checkpoint/pretrained_model/ \
  /home/huatec/models/056000/pretrained_model/
```

## Training

```bash
# On server (4090):
bash scripts/run_xvla_deploy.sh  # uses local inference
bash server_scripts/run_train_5090_domain10_noaug_singlecube40.sh  # server training
```

# piper-xvla

Local scaffold for fine-tuning LeRobot X-VLA on AgileX Piper data.

This repository intentionally does not manage a conda environment. It defines
the Piper schema, dataset checks, dry-run adapters, and a command builder for
server-side `lerobot-train`.

## Locked Piper Schema

- State/action order: `j1, j2, j3, j4, j5, j6, gripper`
- State key: `observation.state`
- Action key: `action`
- Camera keys: `observation.images.global_rgb`,
  `observation.images.wrist_rgb`
- Action mode for X-VLA: `auto`, with `max_action_dim=20`

## Training Command Dry Run

```bash
python scripts/train_xvla.py \
  --dataset /path/to/lerobot_dataset \
  --output outputs/xvla_piper \
  --steps 20000 \
  --batch-size 1
```

By default this only checks the dataset when LeRobot is available and prints the
training command. It does not download models, start training, or touch
hardware.

On the training server, after the LeRobot/X-VLA environment and model cache are
ready:

```bash
python scripts/train_xvla.py \
  --dataset /path/to/lerobot_dataset \
  --output outputs/xvla_piper \
  --steps 20000 \
  --batch-size 1 \
  --start-training \
  --allow-model-download
```

## Why `rename_map` and `empty_cameras`

The Piper dataset keeps readable camera names. X-VLA checkpoints commonly use
policy image keys like `observation.images.image`, `image2`, and `image3`.
The default training plan maps:

```json
{
  "observation.images.global_rgb": "observation.images.image",
  "observation.images.wrist_rgb": "observation.images.image2"
}
```

and sets `policy.empty_cameras=1`, so a two-camera Piper dataset can train
against a three-view X-VLA checkpoint without changing dataset columns.

See `docs/OFFICIAL_XVLA_NOTES.md` for the official-source notes used for this
scaffold.

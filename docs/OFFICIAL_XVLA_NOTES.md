# Official X-VLA Notes Used by This Scaffold

Sources checked on 2026-06-05:

- Hugging Face LeRobot X-VLA docs:
  https://github.com/huggingface/lerobot/blob/main/docs/source/xvla.mdx
- Hugging Face `lerobot/xvla-base` model card:
  https://huggingface.co/lerobot/xvla-base
- Local LeRobot checkout:
  `/home/huatec/third_party/lerobot/src/lerobot/policies/xvla`

## Training Defaults

The official X-VLA guide recommends fine-tuning from `lerobot/xvla-base` with:

- `policy.dtype=bfloat16`
- `policy.action_mode=auto`
- `policy.freeze_vision_encoder=false`
- `policy.freeze_language_encoder=false`
- `policy.train_policy_transformer=true`
- `policy.train_soft_prompts=true`

The local LeRobot `XVLAConfig` also defaults to:

- `n_obs_steps=1`
- `chunk_size=32`
- `n_action_steps=32`
- `max_state_dim=32`
- `max_action_dim=20`

## Piper Action Space

Piper uses a 7D joint-space control vector:

```text
j1, j2, j3, j4, j5, j6, gripper
```

The official `auto` action mode in `action_hub.py` pads the real action
dimension to `max_action_dim` for model compatibility and computes loss only on
the real dimensions. This is why the scaffold keeps Piper actions as 7D and
sets `policy.action_mode=auto`.

## Image Keys

The Piper dataset keeps semantic camera names:

- `observation.images.global_rgb`
- `observation.images.wrist_rgb`

X-VLA checkpoints commonly use:

- `observation.images.image`
- `observation.images.image2`
- `observation.images.image3`

The official rename-map docs say to map source dataset keys to policy keys and
use `policy.empty_cameras` when the dataset has fewer cameras than the
checkpoint expects. This scaffold maps the two real Piper cameras and sets one
empty camera by default.

## Processor Requirements

The X-VLA processor pipeline includes:

- `XVLAImageToFloatProcessorStep`
- `XVLAImageNetNormalizeProcessorStep`
- `XVLAAddDomainIdProcessorStep`

The default domain id for training is `0`.

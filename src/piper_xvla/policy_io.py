"""Policy input/output helpers for X-VLA runtime and dry-run tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import math
import numpy as np

from piper_xvla.collection import image_to_chw_uint8
from piper_xvla.features import build_xvla_rename_map
from piper_xvla.schema import ACTION_DIM, ACTION_KEY, IMAGE_KEYS, STATE_KEY
from piper_xvla.validation import validate_action, validate_state


def move_to_device(data: Any, device: str | Any) -> Any:
    """Recursively move tensors in nested dict/list/tuple to *device*."""
    try:
        import torch

        is_tensor = torch.is_tensor
    except Exception:
        return data

    if is_tensor(data):
        return data.to(device)
    if isinstance(data, dict):
        return {key: move_to_device(value, device) for key, value in data.items()}
    if isinstance(data, list):
        return [move_to_device(item, device) for item in data]
    if isinstance(data, tuple):
        return tuple(move_to_device(item, device) for item in data)
    return data


def _to_chw_float32(image: Any) -> np.ndarray:
    """Convert an image to CHW float32 in [0, 1] range.

    Accepts HWC or CHW, uint8 or float, numpy or torch tensor.
    """
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    arr = np.asarray(image)

    if arr.ndim != 3:
        raise ValueError(f"image must be 3D, got shape {arr.shape}")

    # Convert to CHW
    if arr.shape[0] == 3:
        chw = arr
    elif arr.shape[-1] == 3:
        chw = np.moveaxis(arr, -1, 0)
    else:
        raise ValueError(f"image must have 3 RGB channels, got shape {arr.shape}")

    chw = chw.astype(np.float32, copy=False)

    # Normalize uint8 range [0,255] → [0,1] or if values > 2
    if _looks_uint8(chw):
        chw = chw / 255.0

    return np.ascontiguousarray(chw)


def _looks_uint8(arr: np.ndarray) -> bool:
    if np.issubdtype(arr.dtype, np.integer):
        return True
    # float array whose max exceeds 2 → treated as 0–255 range
    return bool(np.nanmax(arr) > 2.0)


def _ensure_batch_ndim(arr: np.ndarray | Any, target_ndim: int) -> np.ndarray:
    """Prepend batch dim so *arr* has *target_ndim* dimensions."""
    import torch

    if torch.is_tensor(arr):
        arr_np = arr.detach().cpu().numpy()
    else:
        arr_np = np.asarray(arr)

    while arr_np.ndim < target_ndim:
        arr_np = np.expand_dims(arr_np, 0)

    if torch.is_tensor(arr):
        return torch.from_numpy(arr_np).to(arr.device)
    return arr_np


def prepare_xvla_frame(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Prepare a single unbatched frame for the LeRobot X-VLA preprocessor.

    Images are converted to CHW float32 in [0, 1] range.
    State stays as (7,) float32.
    Task stays as a plain string.
    """
    frame: dict[str, Any] = {
        STATE_KEY: np.asarray(validate_state(observation[STATE_KEY]), dtype=np.float32),
    }
    for key in IMAGE_KEYS:
        if key not in observation:
            raise KeyError(f"missing image key: {key}")
        frame[key] = _to_chw_float32(observation[key])
    if "task" in observation:
        frame["task"] = str(observation["task"])
    return frame


def _batch_frame_for_xvla(frame: dict[str, Any]) -> dict[str, Any]:
    """Add batch dimensions so the frame is ready for the XVLA preprocessor.

    Images: (C, H, W) → (1, C, H, W)
    State:  (7,)      → (1, 7)
    Task:   str        → [str]
    """
    batched: dict[str, Any] = {}
    for key, value in frame.items():
        if key in IMAGE_KEYS:
            batched[key] = _ensure_batch_ndim(value, 4)
        elif key == STATE_KEY:
            batched[key] = _ensure_batch_ndim(value, 2)
        elif key == "task" and isinstance(value, str):
            batched[key] = [value]
        else:
            batched[key] = value
    return batched


def image_to_chw_float32(image: Any, *, normalize: bool = False) -> np.ndarray:
    arr = _to_chw_float32(image)
    if normalize:
        pass  # already in [0, 1]
    return arr


def extract_action(
    policy_output: Any,
    *,
    validate_limits: bool = True,
    require_finite: bool = True,
) -> tuple[float, ...]:
    if isinstance(policy_output, Mapping):
        for key in (ACTION_KEY, "action", "actions"):
            if key in policy_output:
                return extract_action(
                    policy_output[key],
                    validate_limits=validate_limits,
                    require_finite=require_finite,
                )
        raise KeyError(f"policy output dict missing action key; available keys={list(policy_output)}")

    arr = to_numpy(policy_output)
    if arr.ndim == 0:
        raise ValueError("policy output must contain a 7D action vector")
    while arr.ndim > 1:
        arr = arr[0]
    if arr.shape[0] < ACTION_DIM:
        raise ValueError(f"policy output must contain at least {ACTION_DIM} values, got {arr.shape}")
    if arr.shape[0] > ACTION_DIM:
        arr = arr[:ACTION_DIM]
    values = tuple(float(value) for value in arr.tolist())
    if require_finite:
        bad = [value for value in values if not math.isfinite(value)]
        if bad:
            raise ValueError(f"policy output contains NaN/Inf values: {bad}")
    if validate_limits:
        return validate_action(values)
    return values


def postprocess_xvla_action(policy_output: Any) -> tuple[float, ...]:
    """Extract a Piper 7D action from XVLA model output.

    Handles:
    - Dict outputs (action / actions key)
    - Tensor of shape (1, 7)           → 7D passthrough
    - Tensor of shape (1, 20)          → first 7D (temporary fallback for 20D pad)
    - Tensor of shape (1, N, 7) or (1, N, 20) → first step
    - NaN / Inf  → raises ValueError
    """
    import torch

    output = policy_output

    # Unwrap dict
    if isinstance(output, Mapping):
        for key in (ACTION_KEY, "action", "actions"):
            if key in output:
                output = output[key]
                break
        else:
            raise KeyError(f"policy output dict missing action key; available keys={list(output)}")

    # Detach torch tensor; convert bfloat16 to float32 before numpy()
    if torch.is_tensor(output):
        output = output.detach().cpu()
        if output.dtype == torch.bfloat16:
            output = output.float()
        output = output.numpy()

    arr = np.asarray(output, dtype=np.float32)

    # Squeeze batch and chunk dims to get the core action vector
    # Common shapes: (1, 7), (1, 20), (1, N, 7), (1, N, 20)
    while arr.ndim > 1:
        arr = arr[0]

    # XVLA with max_action_dim=20 pads to 20D; take first 7D
    if arr.shape[0] >= ACTION_DIM:
        arr = arr[:ACTION_DIM]
    else:
        raise ValueError(f"action vector too short: expected at least {ACTION_DIM}, got {arr.shape[0]}")

    values = tuple(float(v) for v in arr.tolist())
    bad = [v for v in values if not math.isfinite(v)]
    if bad:
        raise ValueError(f"action contains NaN/Inf values: {bad}")
    return values


def select_policy_action(policy: Any, frame: Mapping[str, Any]) -> tuple[float, ...]:
    return select_policy_action_with_options(policy, frame)


def select_policy_action_with_options(
    policy: Any,
    frame: Mapping[str, Any],
    *,
    validate_limits: bool = True,
    require_finite: bool = True,
) -> tuple[float, ...]:
    if hasattr(policy, "select_action"):
        output = policy.select_action(dict(frame))
    elif hasattr(policy, "predict_action_chunk"):
        output = policy.predict_action_chunk(dict(frame))
    elif callable(policy):
        output = policy(dict(frame))
    else:
        raise TypeError("policy must be callable or expose select_action/predict_action_chunk")
    return extract_action(output, validate_limits=validate_limits, require_finite=require_finite)





def _blend_ensemble(buffer: list[Any], weight_power: float) -> Any:
    """Weighted average of overlapping action chunks in *buffer*.

    buffer[j] holds the chunk predicted *j* steps ago, shape ``(n_action_steps, action_dim)``.
    The action at timestep index *j* from buffer[j] is the prediction for the current frame.
    Returns shape ``(action_dim,)``.
    """
    import torch

    blended: torch.Tensor | None = None
    weight_sum = 0.0
    for j, chunk in enumerate(buffer):
        if j >= chunk.shape[0]:
            continue
        w = weight_power ** j
        action = chunk[j]
        if blended is None:
            blended = w * action
        else:
            blended = blended + w * action
        weight_sum += w
    return (blended / weight_sum).unsqueeze(0)  # (1, action_dim)


@dataclass
class ProcessedPolicy:
    """LeRobot policy wrapper that always runs preprocessor and postprocessor.

    Handles batch-dim injection, uint8→float32 conversion, and device placement
    so that single-frame Piper observations work correctly with the XVLA pipeline.
    """

    policy: Any
    preprocessor: Any
    postprocessor: Any
    device: str | None = None
    domain_id: int | None = None
    ensemble_size: int = 0
    ensemble_weight: float = 0.5
    _chunk_buffer: list[Any] | None = None

    def reset(self) -> None:
        self._chunk_buffer = None
        self.policy.reset()

    def select_action(self, frame: Mapping[str, Any]) -> Any:
        try:
            import torch

            inference_context = torch.inference_mode()
            resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        except Exception:
            inference_context = nullcontext()
            resolved_device = "cpu"

        # Ensure float32 images and batch dims before the preprocessor.
        # The LeRobot to_batch_processor and xvla_image_to_float steps do not
        # reliably handle unbatched uint8 numpy arrays.
        clean: dict[str, Any] = {}
        for key, value in frame.items():
            if key in IMAGE_KEYS:
                value = _to_chw_float32(value)
                value = _ensure_batch_ndim(value, 4)
            elif key == STATE_KEY:
                value = _ensure_batch_ndim(
                    np.asarray(validate_state(value), dtype=np.float32), 2
                )
            elif key == "task" and isinstance(value, str):
                value = [value]
            clean[key] = value

        with inference_context:
            processed = self.preprocessor(clean)
            processed = move_to_device(processed, resolved_device)

            if self.ensemble_size > 1:
                new_chunk = self.policy.predict_action_chunk(processed)[0]
                if self._chunk_buffer is None:
                    self._chunk_buffer = []
                self._chunk_buffer.insert(0, new_chunk)
                if len(self._chunk_buffer) > self.ensemble_size:
                    self._chunk_buffer = self._chunk_buffer[: self.ensemble_size]
                action = _blend_ensemble(self._chunk_buffer, self.ensemble_weight)
            else:
                action = self.policy.select_action(processed)

            return self.postprocessor(action)


def load_xvla_policy(
    checkpoint: str | Path,
    *,
    device: str | None = None,
    rename_map: Mapping[str, str] | None = None,
    domain_id: int | None = None,
    ensemble_size: int = 0,
    ensemble_weight: float = 0.5,
) -> ProcessedPolicy:
    """Load an X-VLA checkpoint with its LeRobot pre/post processors."""

    try:
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
    except Exception as exc:
        raise RuntimeError(f"missing LeRobot X-VLA runtime: {exc}") from exc

    checkpoint_path = Path(checkpoint)
    if (checkpoint_path / "pretrained_model").is_dir():
        checkpoint_path = checkpoint_path / "pretrained_model"

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"       [debug] loading XVLAPolicy from {checkpoint_path}...", flush=True)
    policy = XVLAPolicy.from_pretrained(str(checkpoint_path)).to(resolved_device).eval()
    print(f"       [debug] building pre/post processors...", flush=True)
    preprocessor_overrides = {
        "device_processor": {"device": resolved_device},
        "rename_observations_processor": {"rename_map": build_xvla_rename_map(rename_map)},
    }
    if domain_id is not None:
        preprocessor_overrides["xvla_add_domain_id"] = {"domain_id": int(domain_id)}
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(checkpoint_path),
        preprocessor_overrides=preprocessor_overrides,
    )
    print(f"       [debug] processors ready", flush=True)
    return ProcessedPolicy(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=resolved_device,
        domain_id=domain_id,
        ensemble_size=ensemble_size,
        ensemble_weight=ensemble_weight,
    )


def reset_policy_state(policy: Any) -> None:
    """Clear runtime queues/caches for a wrapped or raw LeRobot policy."""
    raw_policy = getattr(policy, "policy", policy)
    reset = getattr(raw_policy, "reset", None)
    if callable(reset):
        reset()


def set_policy_execution_horizon(policy: Any, n_action_steps: int) -> int:
    """Override how many generated actions are executed before replanning.

    X-VLA checkpoints are commonly trained with a long action chunk, but real
    hardware may need a shorter closed-loop horizon. This changes only runtime
    queueing; model weights and checkpoint files are untouched.
    """
    if n_action_steps <= 0:
        raise ValueError("n_action_steps must be positive")

    raw_policy = getattr(policy, "policy", policy)
    config = getattr(raw_policy, "config", None)
    if config is None or not hasattr(config, "n_action_steps"):
        raise AttributeError("policy config does not expose n_action_steps")

    chunk_size = getattr(config, "chunk_size", None)
    if chunk_size is not None and n_action_steps > int(chunk_size):
        raise ValueError(f"n_action_steps ({n_action_steps}) must be <= chunk_size ({chunk_size})")

    config.n_action_steps = int(n_action_steps)
    reset_policy_state(policy)
    return int(config.n_action_steps)


class HoldCurrentPolicy:
    """Test policy: returns the current state as action."""

    def __call__(self, frame: Mapping[str, Any]) -> Any:
        return frame[STATE_KEY]


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()
    elif hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)

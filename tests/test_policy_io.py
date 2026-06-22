import numpy as np
import pytest

from piper_xvla.policy_io import (
    HoldCurrentPolicy,
    ProcessedPolicy,
    extract_action,
    image_to_chw_float32,
    move_to_device,
    postprocess_xvla_action,
    prepare_xvla_frame,
    reset_policy_state,
    select_policy_action,
    select_policy_action_with_options,
    set_policy_execution_horizon,
    _to_chw_float32,
    _ensure_batch_ndim,
)
from piper_xvla.schema import ACTION_DIM, ACTION_KEY, GLOBAL_IMAGE_KEY, STATE_KEY, WRIST_IMAGE_KEY

VALID_VECTOR = (0.0, 1.0, -1.0, 0.5, -0.5, 0.25, 0.03)


def make_observation():
    image_hwc = np.zeros((480, 640, 3), dtype=np.uint8)
    image_chw = np.zeros((3, 480, 640), dtype=np.uint8)
    return {
        STATE_KEY: VALID_VECTOR,
        GLOBAL_IMAGE_KEY: image_hwc,
        WRIST_IMAGE_KEY: image_chw,
        "task": "pick block",
    }


# --- image_to_chw_float32 ---

def test_image_to_chw_float32_accepts_hwc_and_chw():
    hwc = np.zeros((480, 640, 3), dtype=np.uint8)
    chw = np.zeros((3, 480, 640), dtype=np.uint8)
    assert image_to_chw_float32(hwc).shape == (3, 480, 640)
    assert image_to_chw_float32(chw).shape == (3, 480, 640)


# --- _to_chw_float32 ---

def test_to_chw_float32_hwc_uint8():
    hwc = np.full((480, 640, 3), 128, dtype=np.uint8)
    out = _to_chw_float32(hwc)
    assert out.shape == (3, 480, 640)
    assert out.dtype == np.float32
    assert 0.4 < np.nanmean(out) < 0.6  # 128/255 ≈ 0.502


def test_to_chw_float32_chw_uint8():
    chw = np.full((3, 480, 640), 255, dtype=np.uint8)
    out = _to_chw_float32(chw)
    assert out.shape == (3, 480, 640)
    assert np.nanmax(out) <= 1.0


def test_to_chw_float32_already_float():
    img = np.random.rand(3, 480, 640).astype(np.float32)
    out = _to_chw_float32(img)
    assert out.shape == img.shape
    assert out.dtype == np.float32
    # Values already in [0,1] should stay in [0,1]
    assert np.nanmax(out) <= 1.0


def test_to_chw_float32_float_but_uint8_range():
    """Float image with max > 2.0 is treated as 0-255 range and divided by 255."""
    img = np.full((3, 480, 640), 128.0, dtype=np.float32)
    out = _to_chw_float32(img)
    assert 0.4 < np.nanmean(out) < 0.6


def test_to_chw_float32_rejects_2d():
    with pytest.raises(ValueError):
        _to_chw_float32(np.zeros((480, 640)))


# --- _ensure_batch_ndim ---

def test_ensure_batch_ndim_chw_to_bchw():
    img = np.zeros((3, 480, 640), dtype=np.float32)
    out = _ensure_batch_ndim(img, 4)
    assert out.shape == (1, 3, 480, 640)


def test_ensure_batch_ndim_already_batched():
    img = np.zeros((1, 3, 480, 640), dtype=np.float32)
    out = _ensure_batch_ndim(img, 4)
    assert out.shape == (1, 3, 480, 640)


def test_ensure_batch_ndim_state_7_to_1_7():
    s = np.zeros((7,), dtype=np.float32)
    out = _ensure_batch_ndim(s, 2)
    assert out.shape == (1, 7)


def test_ensure_batch_ndim_already_batched_state():
    s = np.zeros((1, 7), dtype=np.float32)
    out = _ensure_batch_ndim(s, 2)
    assert out.shape == (1, 7)


# --- prepare_xvla_frame ---

def test_prepare_xvla_frame_uses_standard_keys_without_batch_dim():
    frame = prepare_xvla_frame(make_observation())
    assert tuple(frame[STATE_KEY].shape) == (7,)
    assert tuple(frame[GLOBAL_IMAGE_KEY].shape) == (3, 480, 640)
    assert tuple(frame[WRIST_IMAGE_KEY].shape) == (3, 480, 640)
    assert frame["task"] == "pick block"


def test_prepare_xvla_frame_outputs_float32_images():
    frame = prepare_xvla_frame(make_observation())
    assert frame[GLOBAL_IMAGE_KEY].dtype == np.float32
    assert frame[WRIST_IMAGE_KEY].dtype == np.float32


def test_prepare_xvla_frame_outputs_float32_state():
    frame = prepare_xvla_frame(make_observation())
    assert frame[STATE_KEY].dtype == np.float32


def test_prepare_xvla_frame_image_range_0_1():
    obs = make_observation()
    obs[GLOBAL_IMAGE_KEY] = np.full((480, 640, 3), 255, dtype=np.uint8)
    frame = prepare_xvla_frame(obs)
    assert np.nanmax(frame[GLOBAL_IMAGE_KEY]) <= 1.0


# --- move_to_device ---

def test_move_to_device_tensor():
    import torch

    t = torch.zeros(3, 4)
    out = move_to_device({"a": t, "b": [t]}, "cpu")
    assert out["a"].device.type == "cpu"
    assert out["b"][0].device.type == "cpu"


def test_move_to_device_recursive_nested():
    import torch

    data = {
        "a": torch.zeros(2),
        "b": {"c": torch.ones(2), "d": [torch.zeros(2), torch.ones(2)]},
        "e": (torch.zeros(2),),
    }
    out = move_to_device(data, "cpu")
    assert out["a"].device.type == "cpu"
    assert out["b"]["c"].device.type == "cpu"
    assert out["b"]["d"][0].device.type == "cpu"
    assert out["b"]["d"][1].device.type == "cpu"
    assert out["e"][0].device.type == "cpu"


def test_move_to_device_preserves_non_tensors():
    out = move_to_device({"x": "hello", "y": 42}, "cpu")
    assert out["x"] == "hello"
    assert out["y"] == 42


# --- postprocess_xvla_action ---

def test_postprocess_7d_passthrough():
    action = postprocess_xvla_action(np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.07], dtype=np.float32))
    assert len(action) == 7
    assert action[0] == pytest.approx(0.1)


def test_postprocess_1_7_tensor():
    import torch

    action = postprocess_xvla_action(torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.07]]))
    assert len(action) == 7
    assert action[0] == pytest.approx(0.1)


def test_postprocess_20d_to_7d():
    arr = np.arange(20, dtype=np.float32) * 0.1
    action = postprocess_xvla_action(arr)
    assert len(action) == 7
    assert action[0] == pytest.approx(0.0)


def test_postprocess_1_20_tensor():
    import torch

    action = postprocess_xvla_action(torch.arange(20, dtype=torch.float32).unsqueeze(0) * 0.1)
    assert len(action) == 7


def test_postprocess_dict_output():
    output = {"action": np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.07]], dtype=np.float32)}
    action = postprocess_xvla_action(output)
    assert len(action) == 7


def test_postprocess_actions_key():
    output = {"actions": np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.07]], dtype=np.float32)}
    action = postprocess_xvla_action(output)
    assert len(action) == 7


def test_postprocess_rejects_nan():
    arr = np.array([0.1, 0.2, float("nan"), 0.4, 0.5, 0.6, 0.07], dtype=np.float32)
    with pytest.raises(ValueError, match="NaN"):
        postprocess_xvla_action(arr)


def test_postprocess_rejects_inf():
    arr = np.array([0.1, 0.2, float("inf"), 0.4, 0.5, 0.6, 0.07], dtype=np.float32)
    with pytest.raises(ValueError, match="NaN|Inf"):
        postprocess_xvla_action(arr)


def test_postprocess_multichunk_1_n_7():
    """Model output (1, N, 7) → take first step."""
    arr = np.random.randn(1, 32, 7).astype(np.float32)
    action = postprocess_xvla_action(arr)
    assert len(action) == 7


# --- extract_action ---

def test_extract_action_accepts_common_policy_output_shapes():
    assert extract_action(VALID_VECTOR) == VALID_VECTOR
    assert extract_action({ACTION_KEY: [VALID_VECTOR]}) == VALID_VECTOR
    assert extract_action({"actions": [[VALID_VECTOR]]}) == VALID_VECTOR
    assert extract_action([[(*VALID_VECTOR, 99.0)]]) == VALID_VECTOR


def test_extract_action_rejects_missing_action_key():
    with pytest.raises(KeyError):
        extract_action({"not_action": VALID_VECTOR})


def test_extract_action_rejects_nan_and_can_skip_limit_validation():
    with pytest.raises(ValueError):
        extract_action([float("nan")] * 7)
    out_of_limits = (0.0, -0.01, 0.01, 0.0, 0.0, 0.0, 0.03)
    assert extract_action(out_of_limits, validate_limits=False) == out_of_limits


# --- select_policy_action ---

def test_select_policy_action_with_hold_current_policy():
    action = select_policy_action(HoldCurrentPolicy(), prepare_xvla_frame(make_observation()))
    assert action == pytest.approx(VALID_VECTOR)


def test_processed_policy_runs_preprocessor_and_postprocessor():
    calls = []

    class FakePreprocessor:
        def __call__(self, frame):
            calls.append("pre")
            out = dict(frame)
            out["preprocessed"] = True
            return out

    class FakePolicy:
        def select_action(self, frame):
            calls.append("policy")
            assert frame["preprocessed"] is True
            return [VALID_VECTOR]

    class FakePostprocessor:
        def __call__(self, action):
            calls.append("post")
            return action

    processed = ProcessedPolicy(FakePolicy(), FakePreprocessor(), FakePostprocessor())
    action = select_policy_action(processed, prepare_xvla_frame(make_observation()))
    assert calls == ["pre", "policy", "post"]
    assert action == pytest.approx(VALID_VECTOR)


def test_select_policy_action_can_skip_limit_validation():
    out_of_limits = (0.0, -0.01, 0.01, 0.0, 0.0, 0.0, 0.03)
    action = select_policy_action_with_options(lambda frame: out_of_limits, {}, validate_limits=False)
    assert action == out_of_limits


# --- ProcessedPolicy batch/device injection ---

def test_processed_policy_adds_batch_dim():
    """Verify ProcessedPolicy adds batch dims to images and state before preprocessor."""
    import torch

    preprocessor_calls = []

    class BatchCheckingPreprocessor:
        def __call__(self, frame):
            preprocessor_calls.append(dict(frame))
            # Pass through: the fake policy can inspect the batch
            return dict(frame)

    class FakePolicy:
        def select_action(self, frame):
            # Images should be (1, 3, 480, 640)
            assert frame[GLOBAL_IMAGE_KEY].shape == (1, 3, 480, 640)
            assert frame[STATE_KEY].shape == (1, 7)
            assert frame["task"] == ["pick block"]
            return torch.zeros(1, 7)

    class FakePostprocessor:
        def __call__(self, action):
            return action

    processed = ProcessedPolicy(FakePolicy(), BatchCheckingPreprocessor(), FakePostprocessor())
    frame = prepare_xvla_frame(make_observation())
    processed.select_action(frame)

    # The preprocessor received batched inputs
    assert preprocessor_calls[0][GLOBAL_IMAGE_KEY].shape == (1, 3, 480, 640)
    assert preprocessor_calls[0][STATE_KEY].shape == (1, 7)


def test_processed_policy_converts_uint8_to_float32():
    """Images fed to preprocessor should be float32, not uint8."""
    obs = make_observation()
    obs[GLOBAL_IMAGE_KEY] = np.full((480, 640, 3), 128, dtype=np.uint8)
    frame = prepare_xvla_frame(obs)

    class LogPreprocessor:
        def __call__(self, f):
            self.last_frame = f
            return f

    class FakePolicy:
        def select_action(self, f):
            return np.zeros(7, dtype=np.float32)

    pre = LogPreprocessor()
    processed = ProcessedPolicy(FakePolicy(), pre, lambda a: a)
    processed.select_action(frame)

    img = pre.last_frame[GLOBAL_IMAGE_KEY]
    assert img.dtype == np.float32
    assert np.nanmean(img) < 1.0


def test_set_policy_execution_horizon_updates_wrapped_policy_and_resets():
    class Config:
        n_action_steps = 32
        chunk_size = 32

    class FakePolicy:
        config = Config()

        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1

    wrapped = ProcessedPolicy(FakePolicy(), lambda f: f, lambda a: a)

    assert set_policy_execution_horizon(wrapped, 1) == 1
    assert wrapped.policy.config.n_action_steps == 1
    assert wrapped.policy.reset_calls == 1


def test_set_policy_execution_horizon_rejects_invalid_values():
    class Config:
        n_action_steps = 32
        chunk_size = 32

    class FakePolicy:
        config = Config()

    with pytest.raises(ValueError):
        set_policy_execution_horizon(FakePolicy(), 0)
    with pytest.raises(ValueError):
        set_policy_execution_horizon(FakePolicy(), 33)


def test_reset_policy_state_handles_wrapped_policy():
    class FakePolicy:
        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1

    wrapped = ProcessedPolicy(FakePolicy(), lambda f: f, lambda a: a)
    reset_policy_state(wrapped)
    assert wrapped.policy.reset_calls == 1

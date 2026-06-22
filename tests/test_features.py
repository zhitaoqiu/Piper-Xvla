import pytest

from piper_xvla.features import (
    MOTOR_POS_KEYS,
    build_lerobot_feature_spec,
    build_xvla_rename_map,
    motor_pos_dict_to_vector,
    vector_to_motor_pos_dict,
)
from piper_xvla.schema import ACTION_KEY, GLOBAL_IMAGE_KEY, STATE_KEY, WRIST_IMAGE_KEY

VALID_VECTOR = (0.0, 1.0, -1.0, 0.5, -0.5, 0.25, 0.03)


def test_vector_motor_mapping_roundtrip():
    mapped = vector_to_motor_pos_dict(VALID_VECTOR)
    assert tuple(mapped) == MOTOR_POS_KEYS
    assert motor_pos_dict_to_vector(mapped, kind="state") == VALID_VECTOR


def test_motor_mapping_accepts_bare_keys():
    bare = {"j1": 0.0, "j2": 1.0, "j3": -1.0, "j4": 0.5, "j5": -0.5, "j6": 0.25, "gripper": 0.03}
    assert motor_pos_dict_to_vector(bare) == VALID_VECTOR


def test_motor_mapping_rejects_missing_keys():
    with pytest.raises(KeyError):
        motor_pos_dict_to_vector({"j1": 0.0})


def test_feature_spec_uses_canonical_keys():
    spec = build_lerobot_feature_spec(image_shapes={GLOBAL_IMAGE_KEY: (3, 480, 640)})
    assert spec[STATE_KEY]["shape"] == (7,)
    assert spec[ACTION_KEY]["shape"] == (7,)
    assert spec[GLOBAL_IMAGE_KEY]["shape"] == (3, 480, 640)
    assert WRIST_IMAGE_KEY in spec


def test_xvla_rename_map_can_be_overridden():
    rename_map = build_xvla_rename_map({WRIST_IMAGE_KEY: "observation.images.hand"})
    assert rename_map[GLOBAL_IMAGE_KEY] == "observation.images.image"
    assert rename_map[WRIST_IMAGE_KEY] == "observation.images.hand"

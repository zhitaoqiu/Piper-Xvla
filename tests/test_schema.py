from piper_xvla import schema


def test_locked_joint_order_and_dimensions():
    assert schema.PIPER_JOINT_ORDER == ("j1", "j2", "j3", "j4", "j5", "j6", "gripper")
    assert schema.ARM_JOINT_ORDER == ("j1", "j2", "j3", "j4", "j5", "j6")
    assert schema.STATE_DIM == 7
    assert schema.ACTION_DIM == 7
    assert schema.ARM_JOINT_DIM == 6


def test_locked_lerobot_keys_and_units():
    assert schema.STATE_KEY == "observation.state"
    assert schema.GLOBAL_IMAGE_KEY == "observation.images.global_rgb"
    assert schema.WRIST_IMAGE_KEY == "observation.images.wrist_rgb"
    assert schema.ACTION_KEY == "action"
    assert schema.IMAGE_KEYS == ("observation.images.global_rgb", "observation.images.wrist_rgb")
    assert schema.JOINT_UNIT == "radians"
    assert schema.GRIPPER_UNIT == "meters"


def test_default_xvla_mapping():
    assert schema.XVLA_BASE_MODEL == "lerobot/xvla-base"
    assert schema.XVLA_ACTION_MODE == "auto"
    assert schema.XVLA_MAX_ACTION_DIM == 20
    assert schema.XVLA_EMPTY_CAMERAS == 1
    assert schema.PIPER_TO_XVLA_RENAME_MAP == {
        "observation.images.global_rgb": "observation.images.image",
        "observation.images.wrist_rgb": "observation.images.image2",
    }


def test_can_topology_defaults_do_not_change_mode():
    assert schema.DEFAULT_CAN_TOPOLOGY_POLICY == schema.CAN_TOPOLOGY_PRESERVE
    assert schema.DEFAULT_CALL_MASTER_SLAVE_CONFIG is False
    assert schema.REFERENCE_FOLLOWER_MASTER_SLAVE_CONFIG == (0xFC, 0, 0, 0)

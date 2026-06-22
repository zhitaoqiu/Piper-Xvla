"""Canonical Piper and LeRobot/X-VLA field contract."""

from __future__ import annotations

PIPER_JOINT_ORDER: tuple[str, ...] = ("j1", "j2", "j3", "j4", "j5", "j6", "gripper")
ARM_JOINT_ORDER: tuple[str, ...] = PIPER_JOINT_ORDER[:6]
GRIPPER_NAME = "gripper"

STATE_DIM = 7
ACTION_DIM = 7
ARM_JOINT_DIM = 6

STATE_KEY = "observation.state"
ACTION_KEY = "action"
GLOBAL_IMAGE_KEY = "observation.images.global_rgb"
WRIST_IMAGE_KEY = "observation.images.wrist_rgb"
IMAGE_KEYS: tuple[str, ...] = (GLOBAL_IMAGE_KEY, WRIST_IMAGE_KEY)
LEROBOT_KEYS: tuple[str, ...] = (STATE_KEY, GLOBAL_IMAGE_KEY, WRIST_IMAGE_KEY, ACTION_KEY)

TASK_KEY = "task"
DEFAULT_TASK_INSTRUCTION = "Pick up the cube and put it into the box."

JOINT_UNIT = "radians"
GRIPPER_UNIT = "meters"

XVLA_BASE_MODEL = "lerobot/xvla-base"
XVLA_ACTION_MODE = "auto"
XVLA_MAX_ACTION_DIM = 20
XVLA_POLICY_IMAGE_KEY_1 = "observation.images.image"
XVLA_POLICY_IMAGE_KEY_2 = "observation.images.image2"
XVLA_POLICY_IMAGE_KEY_3 = "observation.images.image3"
XVLA_POLICY_IMAGE_KEYS: tuple[str, ...] = (
    XVLA_POLICY_IMAGE_KEY_1,
    XVLA_POLICY_IMAGE_KEY_2,
    XVLA_POLICY_IMAGE_KEY_3,
)
XVLA_EMPTY_CAMERAS = 1
XVLA_NUM_IMAGE_VIEWS = 3
XVLA_DEFAULT_DOMAIN_ID = 0

PIPER_TO_XVLA_RENAME_MAP: dict[str, str] = {
    GLOBAL_IMAGE_KEY: XVLA_POLICY_IMAGE_KEY_1,
    WRIST_IMAGE_KEY: XVLA_POLICY_IMAGE_KEY_2,
}

CAN_TOPOLOGY_PRESERVE = "preserve_existing"
DEFAULT_CAN_TOPOLOGY_POLICY = CAN_TOPOLOGY_PRESERVE
DEFAULT_CALL_MASTER_SLAVE_CONFIG = False
REFERENCE_FOLLOWER_MASTER_SLAVE_CONFIG = (0xFC, 0, 0, 0)

# Start pose copied from the already validated Piper SmolVLA project.
VERIFIED_START_QPOS: tuple[float, ...] = (
    0.02430,
    0.00670,
    -0.00390,
    0.01610,
    0.31150,
    -0.07480,
    0.09870,
)
START_GUARD_ZONE_ARM_TOLERANCE_RAD: tuple[float, ...] = (0.08, 0.08, 0.08, 0.10, 0.08, 0.10)
START_GUARD_GRIPPER_OPEN_MIN_M = 0.09

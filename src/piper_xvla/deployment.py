"""Dry-run deployment loop and action limiting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from piper_xvla.adapter import PiperXVLAAdapter
from piper_xvla.policy_io import prepare_xvla_frame, select_policy_action
from piper_xvla.schema import ARM_JOINT_DIM, STATE_KEY
from piper_xvla.validation import validate_action


@dataclass(frozen=True)
class ActionLimitConfig:
    max_delta_arm_rad: float | None = 0.03
    max_delta_wrist_rad: float | None = 0.012
    max_delta_gripper_m: float | None = 0.004


@dataclass(frozen=True)
class DeploymentConfig:
    task: str
    max_steps: int = 1
    send_actions: bool = False
    action_limits: ActionLimitConfig = ActionLimitConfig()


@dataclass(frozen=True)
class DeploymentStep:
    step_index: int
    state: tuple[float, ...]
    raw_action: tuple[float, ...]
    limited_action: tuple[float, ...]
    sent_action: tuple[float, ...] | None


class ActionLimiter:
    def __init__(self, config: ActionLimitConfig = ActionLimitConfig()):
        self.config = config

    def limit(self, current: tuple[float, ...], target: tuple[float, ...]) -> tuple[float, ...]:
        current = validate_action(current)
        target = validate_action(target)
        limited = list(target)

        for index in range(ARM_JOINT_DIM):
            max_delta = self.config.max_delta_arm_rad if index < 3 else self.config.max_delta_wrist_rad
            if max_delta is not None:
                limited[index] = _limit_delta(current[index], target[index], max_delta)

        if self.config.max_delta_gripper_m is not None:
            limited[6] = _limit_delta(current[6], target[6], self.config.max_delta_gripper_m)

        return validate_action(limited)


class DeploymentRunner:
    def __init__(self, *, adapter: PiperXVLAAdapter, policy: Any, config: DeploymentConfig):
        if config.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.adapter = adapter
        self.policy = policy
        self.config = config
        self.limiter = ActionLimiter(config.action_limits)

    def step(self, step_index: int) -> DeploymentStep:
        observation = self.adapter.read_observation(task=self.config.task)
        state = validate_action(observation[STATE_KEY])
        frame = prepare_xvla_frame(observation)
        raw_action = select_policy_action(self.policy, frame)
        limited_action = self.limiter.limit(state, raw_action)
        sent_action = self.adapter.send_action(limited_action) if self.config.send_actions else None
        return DeploymentStep(
            step_index=step_index,
            state=state,
            raw_action=raw_action,
            limited_action=limited_action,
            sent_action=sent_action,
        )

    def run(self) -> list[DeploymentStep]:
        return [self.step(index) for index in range(self.config.max_steps)]


def _limit_delta(current: float, target: float, max_delta: float) -> float:
    delta = target - current
    if delta > max_delta:
        return current + max_delta
    if delta < -max_delta:
        return current - max_delta
    return target

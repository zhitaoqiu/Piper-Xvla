"""Build and optionally launch LeRobot X-VLA training commands."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from piper_xvla.features import build_xvla_rename_map
from piper_xvla.schema import (
    PIPER_TO_XVLA_RENAME_MAP,
    XVLA_ACTION_MODE,
    XVLA_BASE_MODEL,
    XVLA_EMPTY_CAMERAS,
    XVLA_MAX_ACTION_DIM,
    XVLA_NUM_IMAGE_VIEWS,
)


@dataclass(frozen=True)
class XVLAPolicyPlan:
    path: str = XVLA_BASE_MODEL
    repo_id: str | None = "piper/xvla-piper"
    dtype: str = "bfloat16"
    device: str = "cuda"
    action_mode: str = XVLA_ACTION_MODE
    max_action_dim: int = XVLA_MAX_ACTION_DIM
    chunk_size: int = 32
    n_action_steps: int = 32
    num_image_views: int = XVLA_NUM_IMAGE_VIEWS
    empty_cameras: int = XVLA_EMPTY_CAMERAS
    freeze_vision_encoder: bool = False
    freeze_language_encoder: bool = False
    train_policy_transformer: bool = True
    train_soft_prompts: bool = True
    gradient_checkpointing: bool | None = None
    push_to_hub: bool = False
    pretrained_path: str | None = None


@dataclass(frozen=True)
class XVLATrainPlan:
    dataset: str
    output_dir: str
    dataset_repo_id: str | None = None
    dataset_root: str | None = None
    dataset_episodes: tuple[int, ...] | None = None
    job_name: str | None = None
    steps: int = 20_000
    batch_size: int = 1
    num_workers: int = 0
    log_freq: int = 10
    save_freq: int | None = None
    wandb_enable: bool = False
    image_transforms: bool = False
    policy: XVLAPolicyPlan = field(default_factory=XVLAPolicyPlan)
    rename_map: dict[str, str] = field(default_factory=lambda: dict(PIPER_TO_XVLA_RENAME_MAP))
    extra_args: tuple[str, ...] = ()


def plan_from_json(path: str | Path) -> XVLATrainPlan:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return plan_from_mapping(data)


def plan_from_mapping(data: dict[str, Any]) -> XVLATrainPlan:
    dataset_data = data.get("dataset", {})
    policy_data = data.get("policy", {})
    training_data = data.get("training", {})

    plan = XVLATrainPlan(
        dataset=str(data.get("dataset_path") or dataset_data.get("root") or dataset_data.get("repo_id") or ""),
        dataset_repo_id=dataset_data.get("repo_id"),
        dataset_root=dataset_data.get("root"),
        dataset_episodes=parse_episode_list(dataset_data.get("episodes")),
        output_dir=str(data.get("output_dir", "outputs/xvla_piper")),
        job_name=data.get("job_name"),
        steps=int(training_data.get("steps", data.get("steps", 20_000))),
        batch_size=int(training_data.get("batch_size", data.get("batch_size", 1))),
        num_workers=int(training_data.get("num_workers", data.get("num_workers", 0))),
        log_freq=int(training_data.get("log_freq", data.get("log_freq", 10))),
        save_freq=_optional_int(training_data.get("save_freq", data.get("save_freq"))),
        wandb_enable=bool(training_data.get("wandb_enable", data.get("wandb_enable", False))),
        image_transforms=bool(dataset_data.get("image_transforms", {}).get("enable", False)),
        policy=XVLAPolicyPlan(
            path=str(policy_data.get("path", XVLA_BASE_MODEL)),
            repo_id=policy_data.get("repo_id", "piper/xvla-piper"),
            dtype=str(policy_data.get("dtype", "bfloat16")),
            device=str(policy_data.get("device", "cuda")),
            action_mode=str(policy_data.get("action_mode", XVLA_ACTION_MODE)),
            max_action_dim=int(policy_data.get("max_action_dim", XVLA_MAX_ACTION_DIM)),
            chunk_size=int(policy_data.get("chunk_size", 32)),
            n_action_steps=int(policy_data.get("n_action_steps", 32)),
            num_image_views=int(policy_data.get("num_image_views", XVLA_NUM_IMAGE_VIEWS)),
            empty_cameras=int(policy_data.get("empty_cameras", XVLA_EMPTY_CAMERAS)),
            freeze_vision_encoder=bool(policy_data.get("freeze_vision_encoder", False)),
            freeze_language_encoder=bool(policy_data.get("freeze_language_encoder", False)),
            train_policy_transformer=bool(policy_data.get("train_policy_transformer", True)),
            train_soft_prompts=bool(policy_data.get("train_soft_prompts", True)),
            gradient_checkpointing=policy_data.get("gradient_checkpointing"),
            push_to_hub=bool(policy_data.get("push_to_hub", False)),
            pretrained_path=policy_data.get("pretrained_path") or policy_data.get("pretrained_path"),
        ),
        rename_map=build_xvla_rename_map(data.get("rename_map")),
        extra_args=tuple(str(arg) for arg in data.get("extra_args", ())),
    )
    if not plan.dataset:
        raise ValueError("config must provide dataset.root, dataset.repo_id, or dataset_path")
    return plan


def with_overrides(
    plan: XVLATrainPlan,
    *,
    dataset: str | None = None,
    output_dir: str | None = None,
    job_name: str | None = None,
    steps: int | None = None,
    batch_size: int | None = None,
    policy_path: str | None = None,
    policy_repo_id: str | None = None,
    num_workers: int | None = None,
    empty_cameras: int | None = None,
    num_image_views: int | None = None,
    chunk_size: int | None = None,
    n_action_steps: int | None = None,
    save_freq: int | None = None,
    image_transforms: bool | None = None,
    dataset_episodes: Sequence[int] | None = None,
    pretrained_path: str | None = None,
) -> XVLATrainPlan:
    policy = plan.policy
    if any(value is not None for value in (policy_path, policy_repo_id, empty_cameras, num_image_views)):
        policy = replace(
            policy,
            path=policy_path or policy.path,
            repo_id=policy_repo_id if policy_repo_id is not None else policy.repo_id,
            empty_cameras=empty_cameras if empty_cameras is not None else policy.empty_cameras,
            num_image_views=num_image_views if num_image_views is not None else policy.num_image_views,
        )
    if chunk_size is not None:
        policy = replace(policy, chunk_size=chunk_size)
    if n_action_steps is not None:
        policy = replace(policy, n_action_steps=n_action_steps)
    if pretrained_path is not None:
        policy = replace(policy, pretrained_path=pretrained_path)

    new_save_freq = plan.save_freq
    if save_freq is not None:
        new_save_freq = save_freq
    elif steps is not None and plan.save_freq == plan.steps:
        new_save_freq = steps

    return replace(
        plan,
        dataset=dataset or plan.dataset,
        dataset_repo_id=None if dataset is not None else plan.dataset_repo_id,
        dataset_root=None if dataset is not None else plan.dataset_root,
        dataset_episodes=tuple(int(ep) for ep in dataset_episodes) if dataset_episodes is not None else plan.dataset_episodes,
        output_dir=output_dir or plan.output_dir,
        job_name=job_name if job_name is not None else plan.job_name,
        steps=steps if steps is not None else plan.steps,
        batch_size=batch_size if batch_size is not None else plan.batch_size,
        num_workers=num_workers if num_workers is not None else plan.num_workers,
        save_freq=new_save_freq,
        image_transforms=image_transforms if image_transforms is not None else plan.image_transforms,
        policy=policy,
    )


def resolve_dataset_fields(plan: XVLATrainPlan) -> tuple[str, str | None]:
    root = plan.dataset_root
    repo_id = plan.dataset_repo_id
    dataset_value = plan.dataset

    candidate = Path(dataset_value)
    looks_local = (
        candidate.exists()
        or "/" not in dataset_value
        or dataset_value.startswith(("./", "../", "/", "~", "data/", "datasets/"))
    )
    if root is None and looks_local:
        root = dataset_value
    if repo_id is None:
        if root is not None:
            repo_id = f"piper/{Path(root).name}"
        else:
            repo_id = dataset_value

    return repo_id, root


def build_lerobot_train_command(plan: XVLATrainPlan) -> list[str]:
    if plan.steps <= 0:
        raise ValueError("steps must be positive")
    if plan.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if plan.num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    repo_id, root = resolve_dataset_fields(plan)
    save_freq = plan.save_freq or plan.steps
    policy = plan.policy

    cmd = [
        "lerobot-train",
        f"--dataset.repo_id={repo_id}",
        f"--output_dir={plan.output_dir}",
        f"--job_name={plan.job_name or Path(plan.output_dir).name}",
        f"--policy.path={policy.path}",
        f"--policy.dtype={policy.dtype}",
        f"--policy.device={policy.device}",
        f"--policy.action_mode={policy.action_mode}",
        f"--policy.max_action_dim={policy.max_action_dim}",
        f"--policy.chunk_size={plan.policy.chunk_size}",
        f"--policy.n_action_steps={plan.policy.n_action_steps}",
        f"--policy.num_image_views={policy.num_image_views}",
        f"--policy.empty_cameras={policy.empty_cameras}",
        f"--policy.freeze_vision_encoder={_bool(policy.freeze_vision_encoder)}",
        f"--policy.freeze_language_encoder={_bool(policy.freeze_language_encoder)}",
        f"--policy.train_policy_transformer={_bool(policy.train_policy_transformer)}",
        f"--policy.train_soft_prompts={_bool(policy.train_soft_prompts)}",
        f"--policy.push_to_hub={_bool(policy.push_to_hub)}",
        f"--steps={plan.steps}",
        f"--batch_size={plan.batch_size}",
        f"--num_workers={plan.num_workers}",
        f"--save_checkpoint={_bool(True)}",
        f"--save_freq={save_freq}",
        f"--log_freq={plan.log_freq}",
        f"--wandb.enable={_bool(plan.wandb_enable)}",
        "--rename_map=" + json.dumps(plan.rename_map, separators=(",", ":")),
    ]
    if root is not None:
        cmd.insert(2, f"--dataset.root={root}")
    if plan.dataset_episodes is not None:
        episodes = json.dumps(list(plan.dataset_episodes), separators=(",", ":"))
        cmd.insert(3 if root is not None else 2, f"--dataset.episodes={episodes}")
    if policy.repo_id:
        cmd.insert(12, f"--policy.repo_id={policy.repo_id}")
    if policy.gradient_checkpointing is not None:
        cmd.append(f"--policy.gradient_checkpointing={_bool(bool(policy.gradient_checkpointing))}")
    if policy.pretrained_path is not None:
        # Use local path for both config loading and weight loading
        cmd[cmd.index(f"--policy.path={policy.path}")] = f"--policy.path={policy.pretrained_path}"
        cmd.append(f"--policy.pretrained_path={policy.pretrained_path}")

    cmd.append(f"--dataset.image_transforms.enable={_bool(plan.image_transforms)}")
    cmd.extend(plan.extra_args)
    return cmd


def command_to_shell(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def check_dataset(root: str | Path, *, repo_id: str | None = None) -> None:
    try:
        from lerobot.datasets import LeRobotDataset
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"LeRobot is not importable, cannot check dataset: {exc}") from exc

    from piper_xvla.dataset_compat import check_lerobot_dataset

    dataset_root = Path(root)
    dataset_repo_id = repo_id or f"piper/{dataset_root.name}"
    dataset = LeRobotDataset(dataset_repo_id, root=str(dataset_root), tolerance_s=0.5)
    result = check_lerobot_dataset(dataset, name=str(dataset_root))
    if not result.ok:
        detail = "\n".join(f"ERROR: {error}" for error in result.errors[:20])
        raise RuntimeError(detail)
    print(f"dataset_ok=True episodes={result.total_episodes} frames={result.total_frames}")


def run_training_command(
    cmd: list[str],
    *,
    allow_model_download: bool = False,
    offline_cache_home: str | None = None,
) -> int:
    train_cli = shutil.which(cmd[0])
    if train_cli is None:
        raise RuntimeError("missing lerobot-train; use a LeRobot environment with the training CLI")

    env = os.environ.copy()
    if not allow_model_download:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    if offline_cache_home:
        env["HF_HOME"] = offline_cache_home
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.setdefault(key, "")
    env.setdefault("NO_PROXY", "*")

    cmd = [train_cli, *cmd[1:]]
    return subprocess.run(cmd, check=False, env=env).returncode


def _bool(value: bool) -> str:
    return "true" if value else "false"


def parse_episode_list(value: str | Sequence[int] | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.startswith("["):
            raw = json.loads(text)
        else:
            raw = [part.strip() for part in text.split(",") if part.strip()]
    else:
        raw = value

    episodes = tuple(int(item) for item in raw)
    if any(ep < 0 for ep in episodes):
        raise ValueError("dataset episodes must be non-negative")
    return episodes


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)

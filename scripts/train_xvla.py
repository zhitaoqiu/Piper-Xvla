#!/usr/bin/env python3
"""Build or launch the Piper X-VLA LeRobot training command."""

from __future__ import annotations

import argparse
import os
import shlex
from pathlib import Path

import _bootstrap  # noqa: F401

from piper_xvla.train_plan import (
    XVLATrainPlan,
    build_lerobot_train_command,
    check_dataset,
    command_to_shell,
    parse_episode_list,
    plan_from_json,
    run_training_command,
    with_overrides,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare or start Piper X-VLA training.")
    parser.add_argument("--config", default="configs/xvla_piper_default.json")
    parser.add_argument("--dataset")
    parser.add_argument("--dataset-episodes",
                        help="Comma-separated or JSON list of episode indices, e.g. 0,2,4 or [0,2,4].")
    parser.add_argument("--output")
    parser.add_argument("--job-name")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--policy-path")
    parser.add_argument("--policy-repo-id")
    parser.add_argument("--empty-cameras", type=int)
    parser.add_argument("--num-image-views", type=int)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--n-action-steps", type=int)
    parser.add_argument("--save-freq", type=int)
    image_transform_group = parser.add_mutually_exclusive_group()
    image_transform_group.add_argument(
        "--image-transforms",
        dest="image_transforms",
        action="store_true",
        default=None,
        help="Enable image augmentations (brightness, contrast, saturation, etc.)",
    )
    image_transform_group.add_argument(
        "--no-image-transforms",
        dest="image_transforms",
        action="store_false",
        help="Disable image augmentations even if the config enables them.",
    )
    parser.add_argument("--pretrained-path", default=None,
                        help="Local path to pretrained XVLA model (e.g. /home/huatecserver/models/xvla-base)")
    parser.add_argument("--skip-dataset-check", action="store_true")
    parser.add_argument("--start-training", action="store_true")
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--offline-cache-home")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    plan = plan_from_json(args.config) if Path(args.config).exists() else XVLATrainPlan(
        dataset=args.dataset or "",
        output_dir=args.output or "outputs/xvla_piper",
    )

    plan = with_overrides(
        plan,
        dataset=args.dataset,
        dataset_episodes=parse_episode_list(args.dataset_episodes),
        output_dir=args.output,
        job_name=args.job_name,
        steps=args.steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        policy_path=args.policy_path,
        policy_repo_id=args.policy_repo_id,
        empty_cameras=args.empty_cameras,
        num_image_views=args.num_image_views,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        save_freq=args.save_freq,
        image_transforms=args.image_transforms,
        pretrained_path=args.pretrained_path,
    )
    if not plan.dataset:
        raise SystemExit("--dataset is required when the config does not define a dataset")

    cmd = build_lerobot_train_command(plan)
    train_cmd_override = os.environ.get("LEROBOT_TRAIN_CMD")
    if train_cmd_override:
        cmd = shlex.split(train_cmd_override) + cmd[1:]

    if not args.skip_dataset_check:
        repo_id = next(part.split("=", 1)[1] for part in cmd if part.startswith("--dataset.repo_id="))
        root = next((part.split("=", 1)[1] for part in cmd if part.startswith("--dataset.root=")), None)
        if root is None:
            print("dataset_check_skipped=True reason=no_local_dataset_root")
        else:
            try:
                check_dataset(root, repo_id=repo_id)
            except Exception as exc:  # noqa: BLE001
                print(f"dataset_check_failed={type(exc).__name__}: {exc}")
                if args.start_training:
                    raise SystemExit(1) from exc
    else:
        print("dataset_check_skipped=True")

    print("training_command=" + command_to_shell(cmd))
    if train_cmd_override:
        print(f"lerobot_train_cmd_override={train_cmd_override}")
    print(f"job_name={plan.job_name or Path(plan.output_dir).name}")
    print(f"dataset_episodes={list(plan.dataset_episodes) if plan.dataset_episodes is not None else 'all'}")
    print(f"image_transforms={plan.image_transforms}")
    print("no_hardware_access=True")

    if not args.start_training:
        print("training_not_started=True")
        return 0

    if plan.policy.path.startswith("lerobot/") and not args.allow_model_download:
        raise SystemExit("--allow-model-download is required before using a remote X-VLA model id")

    return run_training_command(
        cmd,
        allow_model_download=args.allow_model_download,
        offline_cache_home=args.offline_cache_home,
    )


if __name__ == "__main__":
    raise SystemExit(main())

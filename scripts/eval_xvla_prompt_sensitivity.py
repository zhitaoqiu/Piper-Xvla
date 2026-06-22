#!/usr/bin/env python3
"""Evaluate XVLA prompt sensitivity: compare blue vs green task on the same frame."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401

from piper_xvla.policy_io import (
    load_xvla_policy,
    postprocess_xvla_action,
    prepare_xvla_frame,
    reset_policy_state,
    set_policy_execution_horizon,
)
from piper_xvla.schema import (
    IMAGE_KEYS,
    PIPER_JOINT_ORDER,
    STATE_DIM,
    STATE_KEY,
)

BLUE_TASK = "Pick up the blue object and put it into the box."
GREEN_TASK = "Pick up the green object and put it into the box."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XVLA prompt sensitivity test")
    parser.add_argument("--dataset", required=True, help="Path to local LeRobot dataset root")
    parser.add_argument("--dataset-repo-id", default=None, help="Dataset repo_id (auto-derived if unset)")
    parser.add_argument("--checkpoint", required=True, help="Path to XVLA checkpoint directory")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0, help="Frame offset within episode")
    parser.add_argument("--device", default=None, help="Device override (cuda / cpu)")
    parser.add_argument("--domain-id", type=int, default=None,
                        help="Override XVLA domain_id in the preprocessor, e.g. 10 for AIR-AGILEX.")
    parser.add_argument("--exec-horizon", type=int, default=None,
                        help="Runtime n_action_steps override; use 1 for one-step prompt comparison.")
    parser.add_argument("--reset-policy-between-prompts", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Reset XVLA runtime queues before each prompt inference.")
    parser.add_argument("--output-csv", default=None, help="Path to save CSV output")
    parser.add_argument("--dry-run", action="store_true", help="Use mock policy, no dataset load")
    return parser.parse_args()


def _find_episode_start_index(dataset_root: str, repo_id: str, episode_index: int) -> int:
    """Return the global frame index where *episode_index* starts.

    Uses the hf_dataset table for fast lookup — this table has episode_index
    and index columns but does NOT contain the decoded image data.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(dataset_root)
    rid = repo_id or f"piper/{root.name}"
    ds = LeRobotDataset(rid, root=str(root), tolerance_s=0.5)
    table = ds.hf_dataset
    for row in table:
        if int(row["episode_index"]) == episode_index:
            return int(row["index"])
    raise ValueError(f"episode {episode_index} not found, num_episodes={ds.num_episodes}")


def load_frame_from_dataset(
    dataset_root: str, repo_id: str | None, episode_index: int, frame_offset: int
) -> dict:
    """Load a single decoded frame (with images) from a LeRobot dataset."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(dataset_root)
    rid = repo_id or f"piper/{root.name}"
    ds = LeRobotDataset(rid, root=str(root), tolerance_s=0.5)

    global_start = _find_episode_start_index(dataset_root, rid, episode_index)
    global_idx = global_start + frame_offset

    # LeRobotDataset.__getitem__ decodes video frames into images
    raw = ds[global_idx]

    obs: dict = {STATE_KEY: raw[STATE_KEY]}
    for key in IMAGE_KEYS:
        if key in raw:
            obs[key] = raw[key]
    obs["task"] = str(raw.get("task", ""))

    return obs


def _load_task_vocabulary(dataset_root: str) -> dict[int, str]:
    """Load task_index → task_text mapping from tasks.parquet."""
    tasks_path = Path(dataset_root) / "meta" / "tasks.parquet"
    if not tasks_path.exists():
        return {}

    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # noqa: BLE001
        print(f"Task vocabulary unavailable: pyarrow import failed: {exc}")
        return {}

    table = pq.read_table(tasks_path, columns=["task_index", "task"])
    lookup: dict[int, str] = {}
    for row in table.to_pylist():
        lookup[int(row["task_index"])] = str(row["task"])
    return lookup


def run_inference(policy, observation: dict, task: str) -> np.ndarray:
    obs = dict(observation)
    obs["task"] = task
    frame = prepare_xvla_frame(obs)
    output = policy.select_action(frame)
    return np.array(postprocess_xvla_action(output), dtype=np.float64)


def save_prompt_csv(
    path: Path,
    *,
    action_blue: np.ndarray,
    action_green: np.ndarray,
    diff: np.ndarray,
    nan_count: int,
    device: str,
    domain_id: int | None,
    checkpoint: str,
    episode_index: int | str,
    frame_index: int | str,
    exec_horizon: int | str | None,
    reset_between_prompts: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["checkpoint", str(checkpoint)])
        writer.writerow(["domain_id", str(domain_id if domain_id is not None else "checkpoint")])
        writer.writerow(["exec_horizon", str(exec_horizon if exec_horizon is not None else "checkpoint")])
        writer.writerow(["reset_between_prompts", str(reset_between_prompts)])
        writer.writerow(["episode_index", str(episode_index)])
        writer.writerow(["frame_index", str(frame_index)])
        writer.writerow(["device", device])
        writer.writerow(["action_dim", len(action_blue)])
        writer.writerow(["action_blue", _fmt(action_blue)])
        writer.writerow(["action_green", _fmt(action_green)])
        writer.writerow(["abs_diff", _fmt(diff)])
        writer.writerow(["diff_sum", f"{np.sum(diff):.6f}"])
        writer.writerow(["nan_inf_count", str(nan_count)])
        for i, name in enumerate(PIPER_JOINT_ORDER):
            writer.writerow([f"diff_{name}", f"{diff[i]:.6f}"])


def main() -> int:
    args = parse_args()

    if args.dry_run:
        return _dry_run(args)

    print(f"Loading dataset: {args.dataset}")
    task_lookup = _load_task_vocabulary(args.dataset)
    print(f"Task vocabulary: {task_lookup}")

    observation = load_frame_from_dataset(
        args.dataset, args.dataset_repo_id, args.episode_index, args.frame_index
    )
    print(f"Frame task (original): {observation['task']}")
    for key in IMAGE_KEYS:
        img = observation[key]
        print(f"  {key}: shape={getattr(img,'shape','?')}, dtype={getattr(img,'dtype','?')}")

    print(f"\nLoading policy: {args.checkpoint}")
    policy = load_xvla_policy(args.checkpoint, device=args.device, domain_id=args.domain_id)
    if args.exec_horizon is not None:
        actual_horizon = set_policy_execution_horizon(policy, args.exec_horizon)
    else:
        actual_horizon = getattr(getattr(policy.policy, "config", None), "n_action_steps", None)
    print(f"Runtime exec horizon: {actual_horizon}")
    print(f"Reset between prompts: {args.reset_policy_between_prompts}")

    print(f"Running inference with BLUE prompt...")
    if args.reset_policy_between_prompts:
        reset_policy_state(policy)
    action_blue = run_inference(policy, observation, BLUE_TASK)

    print(f"Running inference with GREEN prompt...")
    if args.reset_policy_between_prompts:
        reset_policy_state(policy)
    action_green = run_inference(policy, observation, GREEN_TASK)

    print(f"\n--- Results ---")
    print(f"action dim: {len(action_blue)}")
    print(f"action_blue:  {_fmt(action_blue)}")
    print(f"action_green: {_fmt(action_green)}")

    diff = np.abs(action_blue - action_green)
    print(f"abs diff:     {_fmt(diff)}")
    print(f"diff sum:     {np.sum(diff):.6f}")

    nan_count = sum(1 for v in (*action_blue, *action_green) if not math.isfinite(v))
    print(f"NaN/Inf:      {nan_count}")
    device_str = args.device or "auto"
    print(f"device:       {device_str}")
    print(f"domain_id:    {args.domain_id if args.domain_id is not None else 'checkpoint'}")
    print(f"exec_horizon: {actual_horizon if actual_horizon is not None else 'checkpoint'}")
    print(f"reset_between_prompts: {args.reset_policy_between_prompts}")
    print(f"checkpoint:   {args.checkpoint}")
    print(f"episode/frame: {args.episode_index}/{args.frame_index}")

    print(f"\nPer-joint diff:")
    for i, name in enumerate(PIPER_JOINT_ORDER):
        print(f"  {name}: {diff[i]:.6f}")

    # Save CSV
    out_path = Path(args.output_csv or f"outputs/eval_xvla/prompt_sensitivity_ep{args.episode_index}_f{args.frame_index}.csv")
    save_prompt_csv(
        out_path,
        action_blue=action_blue,
        action_green=action_green,
        diff=diff,
        nan_count=nan_count,
        device=device_str,
        domain_id=args.domain_id,
        checkpoint=args.checkpoint,
        episode_index=args.episode_index,
        frame_index=args.frame_index,
        exec_horizon=actual_horizon,
        reset_between_prompts=args.reset_policy_between_prompts,
    )
    print(f"\nCSV saved to: {out_path}")

    # Criteria
    ok = True
    if len(action_blue) != 7:
        print("FAIL: action dim != 7")
        ok = False
    if nan_count > 0:
        print("FAIL: NaN/Inf detected")
        ok = False
    if np.sum(diff) < 1e-9:
        print("WARNING: blue/green actions are identical (no prompt sensitivity)")

    return 0 if ok else 1


def _dry_run(args: argparse.Namespace) -> int:
    print("Dry-run mode: using mock policy and random observation")

    class MockPolicy:
        class Config:
            chunk_size = 32
            n_action_steps = 32

        config = Config()

        def reset(self):
            pass

        def select_action(self, frame):
            return {"action": np.random.randn(1, 7).astype(np.float32) * 0.1}

    policy = MockPolicy()
    if args.exec_horizon is not None:
        actual_horizon = set_policy_execution_horizon(policy, args.exec_horizon)
    else:
        actual_horizon = policy.config.n_action_steps

    obs = {
        STATE_KEY: [0.0] * STATE_DIM,
        IMAGE_KEYS[0]: np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
        IMAGE_KEYS[1]: np.random.randint(0, 255, (3, 480, 640), dtype=np.uint8),
    }

    if args.reset_policy_between_prompts:
        reset_policy_state(policy)
    action_blue = _dry_run_action(policy, obs, BLUE_TASK)
    if args.reset_policy_between_prompts:
        reset_policy_state(policy)
    action_green = _dry_run_action(policy, obs, GREEN_TASK)
    diff = np.abs(action_blue - action_green)
    nan_count = sum(1 for v in (*action_blue, *action_green) if not math.isfinite(v))

    print(f"action dim: {len(action_blue)}")
    print(f"action_blue:  {_fmt(action_blue)}")
    print(f"action_green: {_fmt(action_green)}")
    print(f"diff sum:     {np.sum(diff):.6f}")
    print(f"exec_horizon: {actual_horizon}")
    print(f"reset_between_prompts: {args.reset_policy_between_prompts}")
    print("Dry-run complete — pipeline functional")

    if args.output_csv:
        out_path = Path(args.output_csv)
        save_prompt_csv(
            out_path,
            action_blue=action_blue,
            action_green=action_green,
            diff=diff,
            nan_count=nan_count,
            device="cpu",
            domain_id=args.domain_id,
            checkpoint=args.checkpoint,
            episode_index="dry-run",
            frame_index="dry-run",
            exec_horizon=actual_horizon,
            reset_between_prompts=args.reset_policy_between_prompts,
        )
        print(f"CSV saved to: {out_path}")

    return 0


def _dry_run_action(policy, observation: dict, task: str) -> np.ndarray:
    frame = dict(observation)
    frame["task"] = task
    output = policy.select_action(frame)
    arr = np.asarray(output["action"], dtype=np.float64)
    while arr.ndim > 1:
        arr = arr[0]
    return arr[:7]


def _fmt(arr: np.ndarray) -> str:
    return "[" + ", ".join(f"{v:.6f}" for v in arr) + "]"


if __name__ == "__main__":
    raise SystemExit(main())

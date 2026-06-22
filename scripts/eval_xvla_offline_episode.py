#!/usr/bin/env python3
"""Offline episode evaluation: run XVLA policy on recorded demo frames, compare to GT.

Recommended modes:
- checkpoint selection: --reset-policy-each-frame --exec-horizon 1
- deployment simulation: keep the policy action chunk queue between frames
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    ACTION_DIM,
    ACTION_KEY,
    IMAGE_KEYS,
    PIPER_JOINT_ORDER,
    STATE_DIM,
    STATE_KEY,
    TASK_KEY,
)
from piper_xvla.validation import validate_action


@dataclass
class EvalResult:
    episode_index: int
    frame_results: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and len(self.frame_results) > 0

    @property
    def total_error(self) -> int:
        return len(self.errors)

    @property
    def nan_count(self) -> int:
        return sum(1 for fr in self.frame_results if fr.get("has_nan", False))

    @property
    def limit_warnings(self) -> int:
        return sum(1 for fr in self.frame_results if fr.get("limit_warning", False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline XVLA episode evaluation")
    parser.add_argument("--dataset", required=True, help="Path to local LeRobot dataset root")
    parser.add_argument("--dataset-repo-id", default=None, help="Dataset repo_id")
    parser.add_argument("--checkpoint", required=True, help="Path to XVLA checkpoint directory")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--domain-id", type=int, default=None,
                        help="Override XVLA domain_id in the preprocessor, e.g. 10 for AIR-AGILEX.")
    parser.add_argument("--output-csv", default=None, help="CSV output path (auto-generate if unset)")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to eval (0 = all)")
    parser.add_argument("--exec-horizon", type=int, default=None,
                        help="Runtime n_action_steps override; use 1 with reset for checkpoint selection.")
    parser.add_argument("--reset-policy-each-frame", action="store_true",
                        help="Clear policy queues before every frame for independent one-frame eval.")
    parser.add_argument("--dry-run", action="store_true", help="Use mock policy")
    return parser.parse_args()


def infer_eval_mode(reset_policy_each_frame: bool, exec_horizon: int | None) -> str:
    if reset_policy_each_frame and exec_horizon == 1:
        return "checkpoint_selection"
    if not reset_policy_each_frame:
        return "deployment_simulation"
    return "custom_reset_eval"


def load_episode_frames(
    dataset_root: str, repo_id: str | None, episode_index: int
) -> list[dict[str, Any]]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(dataset_root)
    rid = repo_id or f"piper/{root.name}"
    ds = LeRobotDataset(rid, root=str(root), tolerance_s=0.5)

    # Find global start index for the episode
    start_idx = None
    for row in ds.hf_dataset:
        if int(row["episode_index"]) == episode_index:
            start_idx = int(row["index"])
            break
    if start_idx is None:
        raise ValueError(f"episode {episode_index} not found, num_episodes={ds.num_episodes}")

    # Count frames in this episode
    n_frames = sum(1 for row in ds.hf_dataset if int(row["episode_index"]) == episode_index)

    frames: list[dict[str, Any]] = []
    for i in range(n_frames):
        raw = ds[start_idx + i]
        frame = {
            STATE_KEY: raw[STATE_KEY],
            ACTION_KEY: raw[ACTION_KEY],
            TASK_KEY: str(raw.get(TASK_KEY, "")),
        }
        for key in IMAGE_KEYS:
            if key in raw:
                frame[key] = raw[key]
        frames.append(frame)

    return frames


def run_frame(policy: Any, frame: dict[str, Any], device: str | None = None) -> dict[str, Any]:
    obs = {
        STATE_KEY: frame[STATE_KEY],
        TASK_KEY: str(frame.get(TASK_KEY, "")),
    }
    for key in IMAGE_KEYS:
        if key in frame:
            obs[key] = frame[key]

    try:
        prepared = prepare_xvla_frame(obs)
        raw_output = policy.select_action(prepared)
        pred = postprocess_xvla_action(raw_output)
    except Exception as exc:
        return {"error": str(exc), "has_nan": False, "pred_action": None, "limit_warning": False}

    gt = validate_action(frame[ACTION_KEY])
    has_nan = any(not math.isfinite(v) for v in pred)
    limit_warning = False
    try:
        validate_action(pred, check_limits=True)
    except Exception:
        limit_warning = True

    return {
        "pred_action": pred,
        "gt_action": gt,
        "has_nan": has_nan,
        "limit_warning": limit_warning,
        "error": None,
    }


def compute_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    preds = []
    gts = []
    for r in results:
        if r["pred_action"] is not None and r["gt_action"] is not None:
            preds.append(np.array(r["pred_action"], dtype=np.float64))
            gts.append(np.array(r["gt_action"], dtype=np.float64))

    if not preds:
        return {"valid_frames": 0}

    pred_arr = np.stack(preds)
    gt_arr = np.stack(gts)
    mae = np.mean(np.abs(pred_arr - gt_arr), axis=0)
    per_frame_mae = np.mean(np.abs(pred_arr - gt_arr), axis=1)

    # Action deltas
    deltas = np.diff(pred_arr, axis=0)
    max_delta_per_joint = np.max(np.abs(deltas), axis=0) if len(deltas) > 0 else np.zeros(ACTION_DIM)

    # Gripper stats
    gripper_pred = pred_arr[:, 6]
    gripper_gt = gt_arr[:, 6]

    return {
        "valid_frames": len(preds),
        "per_joint_mae": {name: float(mae[i]) for i, name in enumerate(PIPER_JOINT_ORDER)},
        "mae": float(np.mean(mae)),
        "per_frame_mae_mean": float(np.mean(per_frame_mae)),
        "per_frame_mae_max": float(np.max(per_frame_mae)),
        "gripper_pred_min": float(np.min(gripper_pred)),
        "gripper_pred_max": float(np.max(gripper_pred)),
        "gripper_pred_close_trend": float(gripper_pred[-1] - gripper_pred[0]) if len(gripper_pred) > 1 else 0.0,
        "gripper_gt_min": float(np.min(gripper_gt)),
        "gripper_gt_max": float(np.max(gripper_gt)),
        "max_delta_per_joint": {name: float(max_delta_per_joint[i]) for i, name in enumerate(PIPER_JOINT_ORDER)},
        "max_delta_norm": float(np.max(np.linalg.norm(deltas, axis=1))) if len(deltas) > 0 else 0.0,
    }


def save_csv(
    path: Path,
    episode_index: int,
    domain_id: int | None,
    mode: str,
    frame_results: list[dict[str, Any]],
    stats: dict[str, Any],
    error_count: int,
    nan_count: int,
    limit_warnings: int,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode_index", str(episode_index)])
        writer.writerow(["domain_id", str(domain_id if domain_id is not None else "checkpoint")])
        writer.writerow(["mode", mode])
        writer.writerow(["total_errors", str(error_count)])
        writer.writerow(["nan_count", str(nan_count)])
        writer.writerow(["limit_warnings", str(limit_warnings)])
        writer.writerow([])

        if stats:
            writer.writerow(["stat", "value"])
            writer.writerow(["mae", f"{stats.get('mae', 'N/A'):.6f}"])
            writer.writerow(["per_frame_mae_mean", f"{stats.get('per_frame_mae_mean', 'N/A'):.6f}"])
            writer.writerow(["per_frame_mae_max", f"{stats.get('per_frame_mae_max', 'N/A'):.6f}"])
            writer.writerow(["gripper_pred_close_trend", f"{stats.get('gripper_pred_close_trend', 'N/A'):.6f}"])
            writer.writerow(["max_delta_norm", f"{stats.get('max_delta_norm', 'N/A'):.6f}"])
            for name in PIPER_JOINT_ORDER:
                writer.writerow([f"mae_{name}", f"{stats['per_joint_mae'].get(name, 'N/A'):.6f}"])
            for name in PIPER_JOINT_ORDER:
                writer.writerow([f"max_delta_{name}", f"{stats['max_delta_per_joint'].get(name, 'N/A'):.6f}"])

        writer.writerow([])
        writer.writerow(
            ["frame", "pred_j1", "pred_j2", "pred_j3", "pred_j4", "pred_j5", "pred_j6",
             "pred_gripper", "gt_j1", "gt_j2", "gt_j3", "gt_j4", "gt_j5", "gt_j6",
             "gt_gripper", "has_nan", "limit_warning", "error"]
        )
        for i, fr in enumerate(frame_results):
            pred = fr.get("pred_action")
            gt = fr.get("gt_action")
            writer.writerow([
                str(i),
                *([f"{v:.6f}" for v in pred] if pred else ["N/A"] * 7),
                *([f"{v:.6f}" for v in gt] if gt else ["N/A"] * 7),
                str(fr.get("has_nan", False)),
                str(fr.get("limit_warning", False)),
                fr.get("error") or "",
            ])


def _dry_run(args: argparse.Namespace) -> int:
    print("Dry-run mode: generating mock eval output")
    mode = infer_eval_mode(args.reset_policy_each_frame, args.exec_horizon)
    print(f"Mode: {mode}")

    frame_results = []
    for i in range(20):
        gt = tuple(float(v) for v in np.random.randn(7) * 0.1)
        pred = tuple(float(v + np.random.randn() * 0.01) for v in gt)
        frame_results.append({
            "pred_action": pred,
            "gt_action": gt,
            "has_nan": False,
            "limit_warning": i > 15,
            "error": None,
        })

    stats = compute_stats(frame_results)
    out_path = Path(args.output_csv or "outputs/eval_xvla/dry_run_episode_0.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_csv(
        out_path,
        0,
        None,
        mode,
        frame_results,
        stats,
        0,
        0,
        sum(1 for f in frame_results if f["limit_warning"]),
    )

    print(f"MAE: {stats['mae']:.6f}")
    print(f"Valid frames: {stats['valid_frames']}")
    print(f"CSV saved to: {out_path}")
    return 0


def main() -> int:
    args = parse_args()

    if args.dry_run:
        return _dry_run(args)

    print(f"Loading dataset: {args.dataset}")
    frames = load_episode_frames(args.dataset, args.dataset_repo_id, args.episode_index)
    print(f"Episode {args.episode_index}: {len(frames)} frames")

    if args.max_frames > 0:
        frames = frames[: args.max_frames]

    print(f"Loading policy: {args.checkpoint}")
    print(f"Domain ID: {args.domain_id if args.domain_id is not None else 'checkpoint'}")
    policy = load_xvla_policy(args.checkpoint, device=args.device, domain_id=args.domain_id)
    if args.exec_horizon is not None:
        actual_horizon = set_policy_execution_horizon(policy, args.exec_horizon)
    else:
        actual_horizon = getattr(getattr(policy.policy, "config", None), "n_action_steps", None)
    print(f"Runtime exec horizon: {actual_horizon}")
    mode = infer_eval_mode(args.reset_policy_each_frame, actual_horizon)
    print(f"Mode: {mode}")
    if mode == "checkpoint_selection":
        print("Mode detail: independent one-step predictions for checkpoint selection.")
    elif mode == "deployment_simulation":
        print("Mode detail: policy action chunk queue is kept between frames.")
    else:
        print("Mode detail: custom reset/horizon combination; interpret separately from the two standard modes.")

    print(f"Evaluating {len(frames)} frames...")
    frame_results = []
    for i, frame in enumerate(frames):
        if args.reset_policy_each_frame:
            reset_policy_state(policy)
        result = run_frame(policy, frame, args.device)
        if result["error"]:
            print(f"  frame {i}: ERROR — {result['error']}")
        frame_results.append(result)

    error_count = sum(1 for r in frame_results if r["error"])
    nan_count = sum(1 for r in frame_results if r["has_nan"])
    limit_warnings = sum(1 for r in frame_results if r["limit_warning"])

    stats = compute_stats(frame_results)
    print(f"\n--- Results ---")
    print(f"Frames evaluated: {stats.get('valid_frames', 0)}")
    print(f"Errors:           {error_count}")
    print(f"NaN/Inf:          {nan_count}")
    print(f"Limit warnings:   {limit_warnings}")

    if stats.get("valid_frames", 0) > 0:
        print(f"MAE:              {stats['mae']:.6f}")
        print(f"Per-frame MAE mean: {stats['per_frame_mae_mean']:.6f}")
        print(f"Per-frame MAE max:  {stats['per_frame_mae_max']:.6f}")
        print(f"Max action delta:   {stats['max_delta_norm']:.6f}")
        print(f"Gripper close trend: {stats['gripper_pred_close_trend']:.6f}")
        print(f"\nPer-joint MAE:")
        for name in PIPER_JOINT_ORDER:
            print(f"  {name}: {stats['per_joint_mae'][name]:.6f}")

    out_path = Path(args.output_csv or f"outputs/eval_xvla/episode_{args.episode_index}.csv")
    save_csv(
        out_path,
        args.episode_index,
        args.domain_id,
        mode,
        frame_results,
        stats,
        error_count,
        nan_count,
        limit_warnings,
    )
    print(f"\nCSV saved to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

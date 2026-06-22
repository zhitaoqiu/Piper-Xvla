#!/usr/bin/env python3
"""XVLA policy rollout on real Piper hardware.

Usage:
  PYTHONPATH=src:../piper-smallvla/src python scripts/deploy_xvla.py \\
    --checkpoint <path> --task "<prompt>" \\
    --can-port can0 --global-camera /dev/video6 --wrist-camera /dev/video4 \\
    --rate-hz 10 --max-frames 180 \\
    --save-rollout --save-final-images \\
    --allow-hardware-action --confirm-policy-rollout ROLLOUT \\
    2>&1 | tee logs/xvla_rollout_001.txt
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from piper_smolvla.hardware import OfficialPiperSdkBackend, PiperHardwareConfig
from piper_smolvla.real_sources import RealCameraConfig, RealCameraSource
from piper_smolvla.rollout_preview import (
    ControlCommand,
    RolloutPreview,
    TerminalRolloutControl,
    is_quit_key,
    is_start_or_pause_key,
    wait_for_space_start,
    wait_while_paused,
)
from piper_smolvla.limits import joint_lower_bounds_rad, joint_upper_bounds_rad
from piper_smolvla.rollout_runtime import (
    ACTION_J2_MAX,
    ACTION_J2_MIN,
    ACTION_J2_SOFT_MARGIN,
    ACTION_SMOOTH_ALPHA,
    GRIPPER_CLOSE_ONSET,
    J2_DELTA_STOP_RAD,
    J2_DELTA_WARN_RAD,
    JOINT_LIMIT_STOP_RAD,
    READY_COUNT_MIN,
    READY_J2,
    STAGNATION_STEPS,
    STAGNATION_THRESHOLD,
    WRIST_DELTA_RATIO,
    WRIST_FREEZE_J2,
    RolloutActionLimiter,
    RolloutSafetyConfig,
    fmt_vec,
    max_abs_diff,
    require_policy_rollout_confirmation,
    save_image,
    write_rollout_csv,
)
from piper_smolvla.validation import LimitValidationError
from piper_smolvla.schema import (
    GLOBAL_IMAGE_KEY,
    PIPER_JOINT_ORDER,
    STATE_KEY,
    WRIST_IMAGE_KEY,
)

from piper_xvla.policy_io import (
    load_xvla_policy,
    postprocess_xvla_action,
    prepare_xvla_frame,
    reset_policy_state,
    set_policy_execution_horizon,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XVLA policy rollout on real Piper hardware.")

    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", default="")

    p.add_argument("--can-port", default="can0")
    p.add_argument("--global-camera", default="/dev/video6")
    p.add_argument("--wrist-camera", default="/dev/video4")

    p.add_argument("--rate-hz", type=float, default=10.0)
    p.add_argument("--max-frames", type=int, default=180)
    p.add_argument("--max-delta-rad", type=float, default=0.03,
                   help="Per-step arm-joint (J1-J3) delta limit; wrist gets 0.4x this")
    p.add_argument("--max-delta-gripper-m", type=float, default=0.004)
    p.add_argument("--velocity-pct", type=int, default=25)
    p.add_argument("--action-smooth", type=float, default=ACTION_SMOOTH_ALPHA,
                   help="EMA smoothing factor (0=disable)")
    p.add_argument("--exec-horizon", type=int, default=None,
                   help="Runtime n_action_steps override; use 1 for fully closed-loop replanning.")
    p.add_argument("--ensemble", type=int, default=0,
                   help="Temporal ensemble size: blend N overlapping action chunks (0=disabled).")
    p.add_argument("--ensemble-weight", type=float, default=0.5,
                   help="Exponential decay weight for ensemble blending (0=newest only, 1=uniform).")
    p.add_argument("--domain-id", type=int, default=None,
                   help="Override XVLA domain_id in the preprocessor, e.g. 10 for AIR-AGILEX.")
    p.add_argument("--disable-wrist-freeze", action="store_true")
    p.add_argument("--disable-ready-stop", action="store_true")
    p.add_argument("--disable-stagnation-stop", action="store_true")

    p.add_argument("--save-rollout", action="store_true")
    p.add_argument("--save-final-images", action="store_true")
    p.add_argument("--output-dir", default="outputs/rollouts")
    p.add_argument("--no-preview", action="store_true", help="Disable live global/wrist preview window.")
    p.add_argument("--preview-window", default="Piper XVLA Deployment | global | wrist")
    p.add_argument("--auto-start", action="store_true",
                   help="Skip the operator start prompt after initial safety checks.")

    p.add_argument("--allow-hardware-action", action="store_true")
    p.add_argument("--confirm-policy-rollout", default="")
    p.add_argument("--dry-run", action="store_true",
                   help="Run full pipeline (cameras, inference, logging) without sending robot commands.")
    p.add_argument("--no-return-to-start", action="store_true",
                   help="Disable automatic return to start position between attempts.")

    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.dry_run:
        return
    try:
        require_policy_rollout_confirmation(
            allow_hardware_action=args.allow_hardware_action,
            confirm_policy_rollout=args.confirm_policy_rollout,
        )
    except PermissionError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


def _return_to_start(backend, target_joints: tuple[float, ...],
                    velocity_pct: int = 25, step_rad: float = 0.05,
                    tolerance_rad: float = 0.01, max_steps: int = 300) -> bool:
    """Move the arm back to *target_joints* with linear interpolation."""
    import time as _time

    current = np.asarray(backend.read_state(), dtype=np.float32)
    diff = np.abs(current[:6] - np.asarray(target_joints[:6], dtype=np.float32))
    if diff.max() < tolerance_rad:
        return True

    print(f"       returning to start: {[round(v, 4) for v in target_joints[:6]]}")
    for step in range(max_steps):
        current = np.asarray(backend.read_state(), dtype=np.float32)
        diff = target_joints[:6] - current[:6]
        if np.abs(diff).max() < tolerance_rad:
            print(f"       reached start (step {step}, max_diff={np.abs(diff).max():.4f})")
            return True

        step_vec = np.clip(diff, -step_rad, step_rad)
        action = np.zeros(7, dtype=np.float32)
        action[:6] = current[:6] + step_vec
        action[6] = target_joints[6] if len(target_joints) > 6 else current[6]
        backend.write_action(action)
        _time.sleep(0.05)
    print(f"       WARNING: return-to-start did not converge (max_diff={np.abs(diff).max():.4f})")
    return False


def main() -> int:
    args = parse_args()
    validate_args(args)

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ[key] = ""
    os.environ["NO_PROXY"] = "*"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", "/home/huatec/.cache/huggingface")

    arm_delta = args.max_delta_rad
    wrist_delta = args.max_delta_rad * WRIST_DELTA_RATIO
    stagnation_enabled = not args.disable_stagnation_stop and not args.dry_run

    print("=" * 70)
    if args.dry_run:
        print("FULL POLICY ROLLOUT — XVLA DRY-RUN (no robot action)")
    else:
        print("FULL POLICY ROLLOUT — XVLA REAL HARDWARE")
    print(f"task:       {args.task}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"rate:       {args.rate_hz} Hz")
    print(f"max frames: {args.max_frames}")
    print(f"delta arm:  {arm_delta:.4f} rad  wrist: {wrist_delta:.4f} rad")
    print(f"delta grip: {args.max_delta_gripper_m} m")
    print(f"velocity:   {args.velocity_pct}%")
    print(f"ema alpha:  {args.action_smooth}")
    print(f"domain id:  {args.domain_id if args.domain_id is not None else 'checkpoint processor'}")
    print(f"wrist freeze @ J2>{WRIST_FREEZE_J2}: {not args.disable_wrist_freeze}")
    print(f"ready stop  @ J2>{READY_J2}: {not args.disable_ready_stop}")
    print(f"stagnation stop: {stagnation_enabled}")
    print(f"j2 guard:   hard=[{ACTION_J2_MIN},{ACTION_J2_MAX}]  soft_margin={ACTION_J2_SOFT_MARGIN}"
          f"  delta_warn={J2_DELTA_WARN_RAD}  delta_stop={J2_DELTA_STOP_RAD}")
    print(f"auto start: {args.auto_start}")
    print(f"can:        {args.can_port}")
    print(f"cameras:    {args.global_camera} / {args.wrist_camera}")
    print("=" * 70)

    # ── load policy ────────────────────────────────────────────────────────
    print("\n[1/5] loading XVLA policy...", flush=True)
    policy = load_xvla_policy(
        args.checkpoint,
        domain_id=args.domain_id,
        ensemble_size=args.ensemble,
        ensemble_weight=args.ensemble_weight,
    )
    if args.exec_horizon is not None:
        actual_horizon = set_policy_execution_horizon(policy, args.exec_horizon)
    else:
        actual_horizon = getattr(getattr(policy.policy, "config", None), "n_action_steps", None)
    print(f"       runtime exec horizon: {actual_horizon}", flush=True)
    print(f"       policy loaded: {type(policy.policy).__name__}", flush=True)

    # ── create hardware handles ──────────────────────────────────────────
    print("\n[2/5] creating hardware handles...")
    cam_cfg = RealCameraConfig(
        allow_hardware_readonly=True,
        global_camera=args.global_camera,
        wrist_camera=args.wrist_camera,
    )
    cameras = RealCameraSource(cam_cfg)

    hw_cfg = PiperHardwareConfig(
        can_port=args.can_port,
        enable_on_connect=False,
        disable_on_disconnect=False,
        call_master_slave_config=False,
        velocity_pct=args.velocity_pct,
    )
    backend = OfficialPiperSdkBackend(hw_cfg)

    action_limiter = RolloutActionLimiter(
        RolloutSafetyConfig(
            arm_delta_rad=arm_delta,
            wrist_delta_rad=wrist_delta,
            gripper_delta_m=args.max_delta_gripper_m,
            action_smooth_alpha=args.action_smooth,
            wrist_freeze_enabled=not args.disable_wrist_freeze,
        )
    )

    # ── output setup ───────────────────────────────────────────────────────
    print("\n[3/5] output setup...")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preview = RolloutPreview(enabled=False, window_name="")
    terminal_control = TerminalRolloutControl()

    try:
        preview = RolloutPreview(enabled=not args.no_preview, window_name=args.preview_window)

        cameras.connect()
        print(f"       cameras: global={cameras.resolved_global}  wrist={cameras.resolved_wrist}")

        backend.connect()
        print(f"       CAN connected: {args.can_port}")

        print("\n[4/5] verifying initial state...")
        images = cameras.read_images()
        global_img = images[GLOBAL_IMAGE_KEY]
        wrist_img = images[WRIST_IMAGE_KEY]
        state = backend.read_state()
        print(f"       state={[round(v, 4) for v in state]}")
        print(f"       global={global_img.shape} mean={global_img.mean():.1f}")
        print(f"       wrist={wrist_img.shape} mean={wrist_img.mean():.1f}")

        state_finite_ok = True
        for i, v in enumerate(state):
            if not math.isfinite(v):
                print(f"FATAL: state[{i}] ({PIPER_JOINT_ORDER[i]}) is non-finite: {v}")
                state_finite_ok = False
        if not state_finite_ok:
            print("       state finite: FAILED — aborting before rollout")
            return 1
        else:
            print("       state finite: OK")

        start_joints = tuple(backend.read_state())
        print(f"       start position saved: {[round(v, 4) for v in start_joints[:6]]}")

        interval = 1.0 / max(1.0, args.rate_hz)

        print("\n[5/5] interactive loop — SPACE to run, Q to quit")
        print(f"       {args.max_frames} frames max, {args.rate_hz} Hz\n")

        attempt = 0
        while True:
            # ── per-attempt state reset ────────────────────────────────────
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = out_dir / f"rollout_xvla_{ts}.csv"
            frame_records: list[dict] = []
            frame_idx = 0
            last_images: tuple = (None, None)
            last_smoothed: np.ndarray | None = None
            last_state: tuple[float, ...] | None = None
            stagnation_count = 0
            ready_count = 0
            stop_reason = "max_frames"
            close_detected = False
            close_frame: int | None = None
            last_sent_j2: float | None = None
            j2_soft_warnings = 0
            j2_hard_violations = 0
            j2_delta_warn_count = 0
            j2_delta_stop_frame: int | None = None

            # ── wait for trigger ───────────────────────────────────────────
            images = cameras.read_images()
            global_img = images[GLOBAL_IMAGE_KEY]
            wrist_img = images[WRIST_IMAGE_KEY]
            current_state = tuple(backend.read_state())
            last_images = (global_img, wrist_img)

            if args.auto_start:
                print(f"       [attempt {attempt}] auto-starting...")
            else:
                try:
                    start_result = wait_for_space_start(
                        cameras=cameras,
                        backend=backend,
                        preview=preview,
                        max_frames=args.max_frames,
                        terminal_control=terminal_control,
                    )
                except EOFError:
                    print("\nstdin is not interactive; rerun with --auto-start")
                    break

                if start_result is None:
                    cmd = terminal_control.poll()
                    if cmd == ControlCommand.QUIT:
                        print("\nquit — exiting interactive loop")
                        break
                    print("\nrollout cancelled")
                    continue

                current_state, last_images = start_result

            policy.reset()

            header_parts = [
                f"{'frame':>5s} {'pred_grip':>10s} {'sent_grip':>10s}",
                f"{'j2':>8s} {'freeze':>5s} {'ready':>5s} {'stag':>4s}",
                f"{'inf_ms':>7s}",
                f"{'j1':>8s} {'j2':>8s} {'j3':>8s} {'j4':>8s} {'j5':>8s} {'j6':>8s}",
            ]
            print(" ".join(header_parts))
            print("-" * 120)
            print(f"       rollout {attempt} started\n")

            try:
                while frame_idx < args.max_frames and stop_reason == "max_frames":
                    loop_start = time.monotonic()
    
                    # ── read cameras ───────────────────────────────────────────
                    t0 = time.perf_counter()
                    try:
                        images = cameras.read_images()
                        global_img = images[GLOBAL_IMAGE_KEY]
                        wrist_img = images[WRIST_IMAGE_KEY]
                        last_images = (global_img, wrist_img)
                    except Exception as e:
                        print(f"\nFATAL: camera read failed at frame {frame_idx}: {e}")
                        stop_reason = "camera_failure"
                        break
                    cam_ms = (time.perf_counter() - t0) * 1000
    
                    # ── read state ─────────────────────────────────────────────
                    try:
                        current_state = tuple(backend.read_state())
                    except Exception as e:
                        print(f"\nFATAL: state read failed at frame {frame_idx}: {e}")
                        stop_reason = "state_read_failure"
                        break
    
                    # ── validate state ─────────────────────────────────────────
                    state_finite = True
                    for i, v in enumerate(current_state):
                        if not math.isfinite(v):
                            print(f"\nFATAL: state[{i}] ({PIPER_JOINT_ORDER[i]}) is non-finite: {v}")
                            state_finite = False
                            break
                    if not state_finite:
                        stop_reason = "non_finite_state"
                        break
    
                    # ── terminal / preview control ──────────────────────────
                    cmd = terminal_control.poll()
                    if cmd == ControlCommand.QUIT:
                        print(f"\nuser quit at frame {frame_idx}")
                        stop_reason = "user_quit"
                        break
    
                    if cmd == ControlCommand.PAUSE:
                        pause_status, pause_images = wait_while_paused(
                            cameras=cameras,
                            backend=backend,
                            preview=preview,
                            frame_idx=frame_idx,
                            max_frames=args.max_frames,
                            terminal_control=terminal_control,
                        )
                        if pause_images is not None:
                            last_images = pause_images
                        if pause_status == "quit":
                            print(f"\nuser quit while paused at frame {frame_idx}")
                            stop_reason = "user_quit"
                            break
                        last_smoothed = None
                        last_sent_j2 = None
                        policy.reset()
                        print("  RESUMED - no command sent while paused")
                        continue
    
                    key = preview.show(
                        global_rgb=global_img,
                        wrist_rgb=wrist_img,
                        status=f"RUNNING {frame_idx}/{args.max_frames} - SPACE pause",
                        frame_idx=frame_idx,
                        state=current_state,
                        color=(0, 0, 255),
                    )
                    if is_quit_key(key):
                        print(f"\nuser quit at frame {frame_idx}")
                        stop_reason = "user_quit"
                        break
                    if is_start_or_pause_key(key):
                        pause_status, pause_images = wait_while_paused(
                            cameras=cameras,
                            backend=backend,
                            preview=preview,
                            frame_idx=frame_idx,
                            max_frames=args.max_frames,
                            terminal_control=terminal_control,
                        )
                        if pause_images is not None:
                            last_images = pause_images
                        if pause_status == "quit":
                            print(f"\nuser quit while paused at frame {frame_idx}")
                            stop_reason = "user_quit"
                            break
                        last_smoothed = None
                        last_sent_j2 = None
                        policy.reset()
                        print("  RESUMED - no command sent while paused")
                        continue
    
                    # ── build observation & run XVLA inference ────────────────
                    observation = {
                        STATE_KEY: current_state,
                        GLOBAL_IMAGE_KEY: global_img,
                        WRIST_IMAGE_KEY: wrist_img,
                        "task": args.task,
                    }
                    frame = prepare_xvla_frame(observation)
                    t1 = time.perf_counter()
                    raw_output = policy.select_action(frame)
                    raw_action = postprocess_xvla_action(raw_output)
                    inf_ms = (time.perf_counter() - t1) * 1000
    
                    # Clamp to joint limits (XVLA may output near-boundary values)
                    lower = joint_lower_bounds_rad()
                    upper = joint_upper_bounds_rad()
                    clamped_arm = tuple(
                        max(lower[i], min(upper[i], raw_action[i])) for i in range(6)
                    )
                    raw_action = (*clamped_arm, max(0.0, raw_action[6]))
    
                    # ── NaN/Inf check ──────────────────────────────────────────
                    action_finite = True
                    for i, v in enumerate(raw_action):
                        if not math.isfinite(v):
                            print(f"\nFATAL: raw_action[{i}] ({PIPER_JOINT_ORDER[i]}) non-finite: {v}")
                            action_finite = False
                            break
                    if not action_finite:
                        stop_reason = "non_finite_action"
                        break
    
                    # ── action sanity: J2 range check ──────────────────────────
                    raw_j2 = raw_action[1]
                    if raw_j2 < ACTION_J2_MIN - ACTION_J2_SOFT_MARGIN or raw_j2 > ACTION_J2_MAX + ACTION_J2_SOFT_MARGIN:
                        j2_hard_violations += 1
                        print(f"\n  [STOP] Action J2 hard violation: raw J2={raw_j2:.4f} "
                              f"(hard [{ACTION_J2_MIN},{ACTION_J2_MAX}]  margin={ACTION_J2_SOFT_MARGIN})")
                        stop_reason = "action_j2_hard_ood"
                        break
                    if raw_j2 < ACTION_J2_MIN or raw_j2 > ACTION_J2_MAX:
                        j2_soft_warnings += 1
                        print(f"  [WARN] soft J2: raw={raw_j2:.4f} outside [{ACTION_J2_MIN},{ACTION_J2_MAX}]"
                              f" but within soft margin — frame {frame_idx}")
    
                    limited = action_limiter.limit(
                        current_state=current_state,
                        raw_action=raw_action,
                        last_smoothed=last_smoothed,
                    )
                    sent_target = limited.sent_target
    
                    # ── J2 delta guard ─────────────────────────────────────────
                    sent_j2 = sent_target[1]
                    if last_sent_j2 is not None and frame_idx >= 2:
                        j2_delta = abs(sent_j2 - last_sent_j2)
                        if j2_delta > J2_DELTA_STOP_RAD:
                            j2_delta_stop_frame = frame_idx
                            print(f"\n  [STOP] J2 delta too fast: "
                                  f"|sent_j2 {last_sent_j2:.4f} -> {sent_j2:.4f}| = {j2_delta:.4f} > {J2_DELTA_STOP_RAD}")
                            stop_reason = "j2_delta_too_fast"
                            break
                        if j2_delta > J2_DELTA_WARN_RAD:
                            j2_delta_warn_count += 1
                            print(f"  [WARN] J2 delta large: "
                                  f"|{last_sent_j2:.4f} -> {sent_j2:.4f}| = {j2_delta:.4f} > {J2_DELTA_WARN_RAD}")
                    last_sent_j2 = sent_j2
    
                    # ── joint limit safety stop ────────────────────────────────
                    if np.any(np.abs(sent_target[:6]) > JOINT_LIMIT_STOP_RAD):
                        print(f"\n  [STOP] Joint limit violation: target={fmt_vec(sent_target)}")
                        stop_reason = "joint_limit"
                        break
    
                    # ── send action ────────────────────────────────────────────
                    if args.dry_run:
                        sent = tuple(sent_target.tolist())
                    else:
                        sent = backend.write_action(sent_target)
    
                    # ── close detection ────────────────────────────────────────
                    if not close_detected and sent[6] < GRIPPER_CLOSE_ONSET:
                        close_detected = True
                        close_frame = frame_idx
                        print(f"\n  [CLOSE] Gripper closing detected at frame {frame_idx}: grip={sent[6]:.4f}")
    
                    # ── update trackers ────────────────────────────────────────
                    last_smoothed = sent_target.copy()
    
                    # ── record ─────────────────────────────────────────────────
                    state_arr = np.asarray(current_state, dtype=np.float32)
                    raw_delta_j = sent_target - state_arr
                    record = {
                        "frame": frame_idx,
                        "timestamp": time.time(),
                        "state": current_state,
                        "raw_action": raw_action,
                        "clamped_action": tuple(limited.clamped_action.tolist()),
                        "sent_action": tuple(sent),
                        "sent_delta": tuple(raw_delta_j.tolist()),
                        "wrist_frozen": limited.wrist_frozen,
                        "clamp_joints": limited.clamp_joints,
                        "grip_clamped": limited.grip_clamped,
                        "inf_ms": inf_ms,
                        "cam_ms": cam_ms,
                        "ready_count": ready_count,
                        "stagnation_count": stagnation_count,
                    }
                    frame_records.append(record)
    
                    # ── print per-frame status ─────────────────────────────────
                    grip_status = "CLOSE" if sent[6] < 0.07 else ("OPEN" if sent[6] > 0.09 else "HOLD")
                    freeze_str = "FRZ" if limited.wrist_frozen else "·"
                    ready_str = f"R{ready_count}" if ready_count > 0 else "·"
                    stag_str = f"S{stagnation_count}" if stagnation_count > 0 else "·"
                    j_str = " ".join(f"{sent[i]:8.4f}" for i in range(6))
                    print(f"{frame_idx:5d} {raw_action[6]:10.4f} {sent[6]:10.4f} "
                          f"{state_arr[1]:8.4f} {freeze_str:>5s} {ready_str:>5s} {stag_str:>4s} "
                          f"{inf_ms:7.1f} {j_str}")
    
                    # ── ready stop ─────────────────────────────────────────────
                    near_end = frame_idx > args.max_frames * 0.7
                    if not args.disable_ready_stop and state_arr[1] > READY_J2 and near_end:
                        ready_count += 1
                    else:
                        ready_count = max(0, ready_count - 1)
                    if ready_count >= READY_COUNT_MIN:
                        print(f"\n  [DONE] Task complete: J2 > {READY_J2} for {READY_COUNT_MIN} consecutive steps")
                        stop_reason = "ready_stop"
                        break
    
                    # ── stagnation detection ────────────────────────────────────
                    if stagnation_enabled:
                        state_diff = max_abs_diff(current_state, last_state)
                        if not near_end and last_state is not None and state_diff < STAGNATION_THRESHOLD:
                            stagnation_count += 1
                        else:
                            stagnation_count = 0
                        if stagnation_count >= STAGNATION_STEPS:
                            print(f"\n  [STOP] Stagnation: {STAGNATION_STEPS} steps with diff < {STAGNATION_THRESHOLD} before 70%")
                            print(f"    frame={frame_idx}/{args.max_frames}  state_diff={state_diff:.6f}")
                            stop_reason = "stagnation"
                            break
    
                    last_state = current_state
                    frame_idx += 1
    
                    # ── sleep to maintain rate ─────────────────────────────────
                    elapsed = time.monotonic() - loop_start
                    if elapsed < interval:
                        time.sleep(interval - elapsed)

            except KeyboardInterrupt:
                print(f"\n\nstopped by user at frame {frame_idx}")
                stop_reason = "keyboard_interrupt"
            except LimitValidationError as e:
                print(f"\nFATAL: joint limit violation at frame {frame_idx}: {e}")
                stop_reason = "limit_violation"
            except Exception as e:
                print(f"\nERROR at frame {frame_idx}: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                stop_reason = f"exception_{type(e).__name__}"

            # ── per-attempt save & summary ──────────────────────────────────
            if frame_records and args.save_rollout:
                try:
                    write_rollout_csv(csv_path, frame_records)
                    print(f"\nCSV saved: {csv_path}")
                except Exception as exc:
                    print(f"\nCSV save failed: {exc}")

            if args.save_final_images and last_images[0] is not None:
                try:
                    global_path = out_dir / f"final_global_{ts}.png"
                    wrist_path = out_dir / f"final_wrist_{ts}.png"
                    save_image(last_images[0], global_path)
                    save_image(last_images[1], wrist_path)
                    print(f"final global image: {global_path}")
                    print(f"final wrist image:  {wrist_path}")
                except Exception as exc:
                    print(f"image save failed: {exc}")

            print(f"\n{'=' * 70}")
            print(f"ROLLOUT {attempt} SUMMARY — XVLA")
            print(f"  stop reason:         {stop_reason}")
            print(f"  frames executed:     {len(frame_records)}")
            if frame_records:
                sent = np.array([r["sent_action"] for r in frame_records])
                raw = np.array([r["raw_action"] for r in frame_records])
                grip = sent[:, 6]
                close_count = int(np.sum(grip < 0.07))
                open_count = int(np.sum(grip > 0.09))
                frozen_count = sum(1 for r in frame_records if r["wrist_frozen"])
                delta_clamped = sum(1 for r in frame_records if r["clamp_joints"] or r["grip_clamped"])
                inf_avg = np.mean([r["inf_ms"] for r in frame_records])
                cam_avg = np.mean([r["cam_ms"] for r in frame_records])

                print(f"  gripper: min={grip.min():.4f} max={grip.max():.4f} mean={grip.mean():.4f}")
                print(f"  close frames: {close_count}  open frames: {open_count}")
                print(f"  wrist frozen frames: {frozen_count}")
                print(f"  frames with delta clamp: {delta_clamped}")
                print(f"  close detected: {close_detected} (frame {close_frame})")
                print(f"  avg inference: {inf_avg:.1f} ms  avg camera read: {cam_avg:.1f} ms")
                print(f"  NaN: {bool(np.any(np.isnan(sent)))}  Inf: {bool(np.any(np.isinf(sent)))}")
                print(f"  ── j2 safety ──")
                print(f"  raw soft limit warnings:  {j2_soft_warnings}")
                print(f"  raw hard violations:      {j2_hard_violations}")
                sent_hard = sum(1 for r in frame_records if r['sent_action'][1] < ACTION_J2_MIN or r['sent_action'][1] > ACTION_J2_MAX)
                print(f"  sent hard violations:     {sent_hard}")
                print(f"  j2_delta_warn_count:      {j2_delta_warn_count}")
                print(f"  j2_delta_stop_frame:      {j2_delta_stop_frame}")

                print(f"\n  per-joint sent action range:")
                for j, name in enumerate(PIPER_JOINT_ORDER):
                    print(f"    {name}: {sent[:, j].min():.4f} ~ {sent[:, j].max():.4f}  "
                          f"(raw: {raw[:, j].min():.4f} ~ {raw[:, j].max():.4f})")

                if close_detected:
                    print(f"\n  post-close J2 range: "
                          f"{sent[close_frame:, 1].min():.4f} ~ {sent[close_frame:, 1].max():.4f}")

            if args.dry_run:
                print(f"\n  DRY-RUN — NO REAL ACTIONS SENT")
            else:
                print(f"\n  REAL ACTIONS SENT: {'YES' if frame_records else 'NO'}")
            print(f"{'=' * 70}")

            # ── return to start ───────────────────────────────────────────
            if not args.no_return_to_start and not args.dry_run:
                _return_to_start(backend, start_joints, velocity_pct=args.velocity_pct)
                # open gripper after return
                backend.write_action((*start_joints[:6], 0.0995))

            attempt += 1

    except KeyboardInterrupt:
        print(f"\n\nstopped by user")
    except LimitValidationError as e:
        print(f"\nFATAL: joint limit violation: {e}")
    except Exception as e:
        print(f"\nFATAL: unexpected error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # ── release hardware ───────────────────────────────────────────
        terminal_control.restore()
        try:
            preview.close()
        except Exception:
            pass
        try:
            cameras.close()
        except Exception as exc:
            print(f"camera close error: {exc}")
        try:
            backend.disconnect()
        except Exception as exc:
            print(f"CAN disconnect error: {exc}")
        print("hardware released (NOT disabled)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

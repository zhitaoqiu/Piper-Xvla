#!/usr/bin/env bash
# =============================================================================
# XVLA 全流程部署 —— 20K步 green24 模型，双摄，真实机械臂
# =============================================================================
# 模型：XVLA Florence-2, two_obj_green_only_left_right_24_clean, 20K步
# domain_id=10, 双摄 (global + wrist)
# =============================================================================
# 用法:
#   bash scripts/run_xvla_deploy.sh             默认参数
#   TASK="pick blue" bash scripts/run_xvla_deploy.sh
#   DRY_RUN=1 bash scripts/run_xvla_deploy.sh   仅推演不下发
# =============================================================================

set -euo pipefail

CHECKPT="${CHECKPT:-/home/huatec/models/056000/pretrained_model}"
TASK="${TASK:-Pick up the cube and put it into the box.}"
DOMAIN_ID="${DOMAIN_ID:-10}"
CAN_PORT="${CAN_PORT:-can0}"
GLOBAL_CAM="${GLOBAL_CAM:-/dev/video6}"
WRIST_CAM="${WRIST_CAM:-/dev/video4}"

RATE_HZ="${RATE_HZ:-10}"
MAX_FRAMES="${MAX_FRAMES:-5000}"
MAX_DELTA_RAD="${MAX_DELTA_RAD:-0.05}"
ACTION_SMOOTH="${ACTION_SMOOTH:-0.5}"
MAX_DELTA_GRIPPER_M="${MAX_DELTA_GRIPPER_M:-0.004}"
ENSEMBLE_SIZE="${ENSEMBLE_SIZE:-0}"
ENSEMBLE_WEIGHT="${ENSEMBLE_WEIGHT:-0.5}"

SAVE_FLAGS="--save-rollout --save-final-images"
HARDWARE="--allow-hardware-action --confirm-policy-rollout ROLLOUT"
NO_RETURN="$(if [[ "${NO_RETURN:-0}" == "1" ]]; then echo "--no-return-to-start"; fi)"
DRY_FLAG="$(if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "--dry-run"; fi)"
AUTO_FLAG="$(if [[ "${AUTO_START:-0}" == "1" ]]; then echo "--auto-start"; fi)"

PYTHONPATH="src:../piper-smallvla/src" python scripts/deploy_xvla.py \
    --checkpoint "$CHECKPT" \
    --task "$TASK" \
    --domain-id "$DOMAIN_ID" \
    --can-port "$CAN_PORT" \
    --global-camera "$GLOBAL_CAM" \
    --wrist-camera "$WRIST_CAM" \
    --rate-hz "$RATE_HZ" \
    --max-frames "$MAX_FRAMES" \
    --max-delta-rad "$MAX_DELTA_RAD" \
    --action-smooth "$ACTION_SMOOTH" \
    --max-delta-gripper-m "$MAX_DELTA_GRIPPER_M" \
    --ensemble "$ENSEMBLE_SIZE" \
    --ensemble-weight "$ENSEMBLE_WEIGHT" \
    $SAVE_FLAGS \
    $HARDWARE \
    $NO_RETURN \
    $DRY_FLAG \
    $AUTO_FLAG \
    "$@"

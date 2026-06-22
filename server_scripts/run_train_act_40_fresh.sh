#!/bin/bash
set -euo pipefail

if [ -z "${Q_WS:-}" ]; then
  Q_WS=/root/autodl-tmp/q_ws
fi
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x /root/miniconda3/envs/lerobot_q/bin/python ]; then
    PYTHON_BIN=/root/miniconda3/envs/lerobot_q/bin/python
  else
    PYTHON_BIN=python
  fi
fi

export PATH="/root/miniconda3/envs/lerobot_q/bin:$PATH"
export HF_HOME=${HF_HOME:-/root/autodl-tmp/hf_cache}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/root/autodl-tmp/hf_cache/datasets}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$Q_WS"

TASK_NAME=${TASK_NAME:-act_single_cube_40_official_resnet18}
DATASET=${DATASET:-$Q_WS/datasets/single_cube_line4pos_40_clean}
OUT_DIR=${OUT_DIR:-$Q_WS/outputs/$TASK_NAME}
LOG_DIR=${LOG_DIR:-$Q_WS/logs}
LOG_FILE=${LOG_FILE:-$LOG_DIR/${TASK_NAME}.log}

EPISODES=${EPISODES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39}
EXPECTED_EPISODES=${EXPECTED_EPISODES:-40}
STEPS=${STEPS:-100000}
BATCH_SIZE=${BATCH_SIZE:-8}
NUM_WORKERS=${NUM_WORKERS:-8}
SAVE_FREQ=${SAVE_FREQ:-10000}
LOG_FREQ=${LOG_FREQ:-100}
SEED=${SEED:-1000}
START_TRAINING=${START_TRAINING:-0}
MIN_FREE_GPU_MB=${MIN_FREE_GPU_MB:-12000}

CHUNK_SIZE=${CHUNK_SIZE:-}
N_ACTION_STEPS=${N_ACTION_STEPS:-}
DIM_MODEL=${DIM_MODEL:-}
N_HEADS=${N_HEADS:-}
DIM_FEEDFORWARD=${DIM_FEEDFORWARD:-}
N_ENCODER_LAYERS=${N_ENCODER_LAYERS:-}
N_DECODER_LAYERS=${N_DECODER_LAYERS:-}
DROPOUT=${DROPOUT:-}
LR=${LR:-}
LR_BACKBONE=${LR_BACKBONE:-}
WEIGHT_DECAY=${WEIGHT_DECAY:-}
PRETRAINED_BACKBONE_WEIGHTS=${PRETRAINED_BACKBONE_WEIGHTS:-ResNet18_Weights.IMAGENET1K_V1}

if [ ! -d "$DATASET" ]; then
  echo "ERROR: missing dataset: $DATASET" >&2
  exit 1
fi
if [ "$START_TRAINING" = "1" ] && [ -e "$OUT_DIR" ]; then
  echo "ERROR: output directory already exists: $OUT_DIR" >&2
  echo "Choose a new TASK_NAME/OUT_DIR or move the existing output before training." >&2
  exit 1
fi

mkdir -p "$LOG_DIR" "$HF_DATASETS_CACHE"
exec > >(tee -a "$LOG_FILE") 2>&1

EP_JSON=$(echo "$EPISODES" | "$PYTHON_BIN" -c 'import sys; nums=[int(x) for x in sys.stdin.read().split(",") if x.strip()]; print(str(nums).replace(" ",""))')

echo "=== $TASK_NAME preflight at $(date) ==="
echo "Q_WS=$Q_WS"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "DATASET=$DATASET"
echo "OUT_DIR=$OUT_DIR"
echo "EPISODES=$EP_JSON"
echo "EXPECTED_EPISODES=$EXPECTED_EPISODES"
echo "STEPS=$STEPS BATCH_SIZE=$BATCH_SIZE NUM_WORKERS=$NUM_WORKERS SAVE_FREQ=$SAVE_FREQ"
echo "ACT defaults: using official LeRobot ACT hyperparameters unless env overrides are set"
echo "CHUNK_SIZE=${CHUNK_SIZE:-official_default} N_ACTION_STEPS=${N_ACTION_STEPS:-official_default} DIM_MODEL=${DIM_MODEL:-official_default}"
echo "PRETRAINED_BACKBONE_WEIGHTS=$PRETRAINED_BACKBONE_WEIGHTS"
echo "START_TRAINING=$START_TRAINING"
echo "no_hardware_access=true"

DATASET="$DATASET" EP_JSON="$EP_JSON" EXPECTED_EPISODES="$EXPECTED_EPISODES" "$PYTHON_BIN" - <<'PY'
from collections import Counter
from pathlib import Path
import json
import os

import pyarrow.parquet as pq

dataset = Path(os.environ["DATASET"])
episodes = json.loads(os.environ["EP_JSON"])
expected = int(os.environ["EXPECTED_EPISODES"])
if len(episodes) != expected:
    raise SystemExit(f"ERROR: expected {expected} episodes, got {len(episodes)}")

info = json.loads((dataset / "meta" / "info.json").read_text())
required = ["observation.state", "action", "observation.images.global_rgb", "observation.images.wrist_rgb"]
missing_features = [name for name in required if name not in info.get("features", {})]
if missing_features:
    raise SystemExit(f"ERROR: missing dataset features: {missing_features}")

task_table = pq.read_table(dataset / "meta" / "tasks.parquet").to_pylist()
episode_table = pq.read_table(dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pylist()
selected = [row for row in episode_table if int(row["episode_index"]) in episodes]
selected_indices = {int(row["episode_index"]) for row in selected}
missing_episodes = [ep for ep in episodes if ep not in selected_indices]
if missing_episodes:
    raise SystemExit(f"ERROR: selected episodes missing: {missing_episodes}")

lengths = [int(row["length"]) for row in selected]
data_table = pq.read_table(dataset / "data" / "chunk-000" / "file-000.parquet", columns=["episode_index"])
counts = Counter(int(row["episode_index"]) for row in data_table.to_pylist())
print("dataset_total_episodes=", info.get("total_episodes"))
print("dataset_total_frames=", info.get("total_frames"))
print("selected_episode_count=", len(selected))
print("selected_total_frames=", sum(lengths))
print("selected_frame_minmax=", min(lengths), max(lengths))
print("parquet_episode_count=", len(counts))
print("tasks=", task_table)
print("feature_state_shape=", info["features"]["observation.state"]["shape"])
print("feature_action_shape=", info["features"]["action"]["shape"])
print("feature_global_shape=", info["features"]["observation.images.global_rgb"]["shape"])
print("feature_wrist_shape=", info["features"]["observation.images.wrist_rgb"]["shape"])
PY

train_cmd=(
  "$PYTHON_BIN" -u -m lerobot.scripts.lerobot_train
  --policy.type=act
  --policy.device=cuda
  --policy.push_to_hub=false
  --dataset.repo_id=piper/single_cube_line4pos_40_clean
  --dataset.root="$DATASET"
  --dataset.episodes="$EP_JSON"
  --dataset.video_backend=pyav
  --dataset.image_transforms.enable=false
  --dataset.use_imagenet_stats=true
  --output_dir="$OUT_DIR"
  --job_name="$TASK_NAME"
  --steps="$STEPS"
  --batch_size="$BATCH_SIZE"
  --num_workers="$NUM_WORKERS"
  --save_checkpoint=true
  --save_freq="$SAVE_FREQ"
  --log_freq="$LOG_FREQ"
  --seed="$SEED"
  --wandb.enable=false
)

append_if_set() {
  local key=$1
  local value=$2
  if [ -n "$value" ]; then
    train_cmd+=("$key=$value")
  fi
}

append_if_set --policy.chunk_size "$CHUNK_SIZE"
append_if_set --policy.n_action_steps "$N_ACTION_STEPS"
append_if_set --policy.dim_model "$DIM_MODEL"
append_if_set --policy.n_heads "$N_HEADS"
append_if_set --policy.dim_feedforward "$DIM_FEEDFORWARD"
append_if_set --policy.n_encoder_layers "$N_ENCODER_LAYERS"
append_if_set --policy.n_decoder_layers "$N_DECODER_LAYERS"
append_if_set --policy.dropout "$DROPOUT"
append_if_set --policy.optimizer_lr "$LR"
append_if_set --policy.optimizer_lr_backbone "$LR_BACKBONE"
append_if_set --policy.optimizer_weight_decay "$WEIGHT_DECAY"
append_if_set --policy.pretrained_backbone_weights "$PRETRAINED_BACKBONE_WEIGHTS"

printf 'training_command='
printf '%q ' "${train_cmd[@]}"
printf '\n'

if [ "$START_TRAINING" != "1" ]; then
  echo "training_not_started=true"
  echo "To start: START_TRAINING=1 bash scripts/$(basename "$0")"
  exit 0
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  used_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  echo "gpu_memory_free_mb=$free_mb"
  echo "gpu_memory_used_mb=$used_mb"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits || true
  if [ -n "$free_mb" ] && [ "$free_mb" -lt "$MIN_FREE_GPU_MB" ]; then
    echo "ERROR: not enough free GPU memory: ${free_mb}MiB < ${MIN_FREE_GPU_MB}MiB" >&2
    exit 1
  fi
fi

echo "=== $TASK_NAME training started at $(date) ==="
"${train_cmd[@]}"
echo "=== $TASK_NAME finished at $(date) exit=$? ==="

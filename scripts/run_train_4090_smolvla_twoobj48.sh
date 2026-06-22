#!/bin/bash
set -euo pipefail

# SmolVLA fine-tune on the full 48-episode two-object Piper dataset.
#
# This wrapper uses q_smolvla_train.py on the 4090 server because that entry
# point already patches SmolVLA features for Piper's 7D state/action and two
# renamed camera streams.
#
# Default mode is read-only precheck and dry-run:
#   bash scripts/run_train_4090_smolvla_twoobj48.sh
#
# Start training explicitly:
#   START_TRAINING=1 bash scripts/run_train_4090_smolvla_twoobj48.sh

if [ -z "${Q_WS:-}" ]; then
  Q_WS=/home/huatecserver/q_ws
fi
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x /home/huatecserver/miniconda3/envs/piper_smolvla_q/bin/python ]; then
    PYTHON_BIN=/home/huatecserver/miniconda3/envs/piper_smolvla_q/bin/python
  elif [ -x /home/huatecserver/miniconda3/envs/lerobot_q/bin/python ]; then
    PYTHON_BIN=/home/huatecserver/miniconda3/envs/lerobot_q/bin/python
  else
    PYTHON_BIN=python3
  fi
fi

export PATH="/home/huatecserver/miniconda3/envs/piper_smolvla_q/bin:/home/huatecserver/miniconda3/envs/lerobot_q/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export HF_HOME=${HF_HOME:-/home/huatecserver/.cache/huggingface}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/home/huatecserver/.cache/huggingface/datasets}
cd "$Q_WS"

TASK_NAME=${TASK_NAME:-smolvla_twoobj48_100k_official_noaug_b4_4090}
DATASET=${DATASET:-$Q_WS/datasets/two_obj_language_48_all_clean}
MODEL_PATH=${MODEL_PATH:-$Q_WS/models/smolvla_base}
TRAIN_ENTRY=${TRAIN_ENTRY:-$Q_WS/scripts/q_smolvla_train.py}
OUT_DIR=${OUT_DIR:-$Q_WS/outputs/$TASK_NAME}
LOG_DIR=${LOG_DIR:-$Q_WS/logs}
LOG_FILE=${LOG_FILE:-$LOG_DIR/${TASK_NAME}.log}

EXPECTED_EPISODES=${EXPECTED_EPISODES:-48}
EXPECTED_FRAMES=${EXPECTED_FRAMES:-5633}
EXPECTED_TASKS=${EXPECTED_TASKS:-2}
EXPECTED_GREEN=${EXPECTED_GREEN:-24}
EXPECTED_BLUE=${EXPECTED_BLUE:-24}

# Official SmolVLA model card gives batch_size=4 and steps=100000 as the generic
# fine-tuning baseline. Save checkpoints every 10k for selection.
STEPS=${STEPS:-100000}
BATCH_SIZE=${BATCH_SIZE:-4}
SAVE_FREQ=${SAVE_FREQ:-10000}
LOG_FREQ=${LOG_FREQ:-10}
CHUNK_SIZE=${CHUNK_SIZE:-50}
N_ACTION_STEPS=${N_ACTION_STEPS:-50}
START_TRAINING=${START_TRAINING:-0}
MIN_FREE_GPU_MB=${MIN_FREE_GPU_MB:-18000}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-0}

if [ ! -d "$DATASET" ]; then
  echo "ERROR: missing dataset: $DATASET" >&2
  exit 1
fi
if [ ! -d "$MODEL_PATH" ]; then
  echo "ERROR: missing SmolVLA base model: $MODEL_PATH" >&2
  exit 1
fi
if [ ! -f "$TRAIN_ENTRY" ]; then
  echo "ERROR: missing training entry: $TRAIN_ENTRY" >&2
  exit 1
fi
if [ "$START_TRAINING" = "1" ] && [ -e "$OUT_DIR" ]; then
  echo "ERROR: output directory already exists: $OUT_DIR" >&2
  echo "Move it away or choose a new TASK_NAME/OUT_DIR before starting training." >&2
  exit 1
fi

mkdir -p "$LOG_DIR" "$HF_DATASETS_CACHE"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $TASK_NAME started at $(date) ==="
echo "Q_WS=$Q_WS"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "DATASET=$DATASET"
echo "MODEL_PATH=$MODEL_PATH"
echo "TRAIN_ENTRY=$TRAIN_ENTRY"
echo "OUT_DIR=$OUT_DIR"
echo "EXPECTED_EPISODES=$EXPECTED_EPISODES EXPECTED_FRAMES=$EXPECTED_FRAMES EXPECTED_TASKS=$EXPECTED_TASKS"
echo "EXPECTED_GREEN=$EXPECTED_GREEN EXPECTED_BLUE=$EXPECTED_BLUE"
echo "STEPS=$STEPS BATCH_SIZE=$BATCH_SIZE SAVE_FREQ=$SAVE_FREQ LOG_FREQ=$LOG_FREQ"
echo "CHUNK_SIZE=$CHUNK_SIZE N_ACTION_STEPS=$N_ACTION_STEPS"
echo "GRADIENT_CHECKPOINTING=$GRADIENT_CHECKPOINTING"
echo "START_TRAINING=$START_TRAINING MIN_FREE_GPU_MB=$MIN_FREE_GPU_MB"
echo "image_transforms=false"
echo "no_hardware_access=true"

DATASET="$DATASET" \
MODEL_PATH="$MODEL_PATH" \
EXPECTED_EPISODES="$EXPECTED_EPISODES" \
EXPECTED_FRAMES="$EXPECTED_FRAMES" \
EXPECTED_TASKS="$EXPECTED_TASKS" \
EXPECTED_GREEN="$EXPECTED_GREEN" \
EXPECTED_BLUE="$EXPECTED_BLUE" \
"$PYTHON_BIN" - <<'PY'
from collections import Counter, defaultdict
from pathlib import Path
import json
import os

try:
    import pyarrow.parquet as pq
except Exception as exc:
    raise SystemExit(f"ERROR: pyarrow is required for precheck: {type(exc).__name__}: {exc}") from exc

dataset = Path(os.environ["DATASET"])
model_path = Path(os.environ["MODEL_PATH"])
expected_episodes = int(os.environ["EXPECTED_EPISODES"])
expected_frames = int(os.environ["EXPECTED_FRAMES"])
expected_tasks = int(os.environ["EXPECTED_TASKS"])
expected_green = int(os.environ["EXPECTED_GREEN"])
expected_blue = int(os.environ["EXPECTED_BLUE"])

info = json.loads((dataset / "meta" / "info.json").read_text())
if int(info.get("total_episodes", -1)) != expected_episodes:
    raise SystemExit(f"ERROR: total_episodes={info.get('total_episodes')} expected={expected_episodes}")
if int(info.get("total_frames", -1)) != expected_frames:
    raise SystemExit(f"ERROR: total_frames={info.get('total_frames')} expected={expected_frames}")
if int(info.get("total_tasks", -1)) != expected_tasks:
    raise SystemExit(f"ERROR: total_tasks={info.get('total_tasks')} expected={expected_tasks}")

features = info.get("features", {})
required = [
    "observation.state",
    "action",
    "observation.images.global_rgb",
    "observation.images.wrist_rgb",
]
missing = [name for name in required if name not in features]
if missing:
    raise SystemExit(f"ERROR: missing features: {missing}")
if list(features["observation.state"].get("shape", [])) != [7]:
    raise SystemExit(f"ERROR: observation.state shape={features['observation.state'].get('shape')} expected=[7]")
if list(features["action"].get("shape", [])) != [7]:
    raise SystemExit(f"ERROR: action shape={features['action'].get('shape')} expected=[7]")

task_table = pq.read_table(dataset / "meta" / "tasks.parquet", columns=["task_index", "task"])
tasks = {int(row["task_index"]): str(row["task"]) for row in task_table.to_pylist()}
if len(tasks) != expected_tasks:
    raise SystemExit(f"ERROR: tasks.parquet has {len(tasks)} tasks expected={expected_tasks}")

counts = defaultdict(int)
task_index_by_episode = {}
for parquet_path in sorted((dataset / "data").glob("**/*.parquet")):
    table = pq.read_table(parquet_path, columns=["episode_index", "task_index"])
    for row in table.to_pylist():
        episode_index = int(row["episode_index"])
        counts[episode_index] += 1
        task_index_by_episode.setdefault(episode_index, int(row["task_index"]))

episodes = list(range(expected_episodes))
missing_eps = [episode for episode in episodes if episode not in counts]
if missing_eps:
    raise SystemExit(f"ERROR: missing episodes: {missing_eps}")

color_counts = Counter()
for episode in episodes:
    task = tasks.get(task_index_by_episode[episode], "").lower()
    if "green" in task:
        color_counts["green"] += 1
    elif "blue" in task:
        color_counts["blue"] += 1
    else:
        color_counts["other"] += 1
if color_counts["green"] != expected_green or color_counts["blue"] != expected_blue or color_counts["other"] != 0:
    raise SystemExit(f"ERROR: unexpected task colors: {dict(color_counts)}")

for rel in [
    "model.safetensors",
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
]:
    path = model_path / rel
    if not path.exists():
        raise SystemExit(f"ERROR: missing model file: {path}")

model_cfg = json.loads((model_path / "config.json").read_text())
print("dataset_ok=True")
print("episode_count=", len(episodes))
print("total_frames_selected=", sum(counts.values()))
print("green_count=", color_counts["green"])
print("blue_count=", color_counts["blue"])
print("state_shape=", features["observation.state"].get("shape"))
print("action_shape=", features["action"].get("shape"))
print("base_type=", model_cfg.get("type"))
print("base_chunk_size=", model_cfg.get("chunk_size"))
print("base_n_action_steps=", model_cfg.get("n_action_steps"))
print("base_freeze_vision_encoder=", model_cfg.get("freeze_vision_encoder"))
print("base_train_expert_only=", model_cfg.get("train_expert_only"))
PY

start_args=()
if [ "$START_TRAINING" = "1" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    used_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    echo "gpu_memory_free_mb=$free_mb"
    echo "gpu_memory_used_mb=$used_mb"
    echo "--- current GPU compute apps ---"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits || true
    if [ -n "$free_mb" ] && [ "$free_mb" -lt "$MIN_FREE_GPU_MB" ]; then
      echo "ERROR: not enough free GPU memory: ${free_mb}MiB < ${MIN_FREE_GPU_MB}MiB" >&2
      exit 1
    fi
  fi
  start_args+=(--start-training)
else
  echo "training_not_started_by_script=true"
fi

checkpoint_args=()
if [ "$GRADIENT_CHECKPOINTING" = "1" ]; then
  checkpoint_args+=(--gradient-checkpointing)
fi

echo "training_command=$PYTHON_BIN $TRAIN_ENTRY --dataset $DATASET --output $OUT_DIR --model-path $MODEL_PATH --steps $STEPS --batch-size $BATCH_SIZE --save-freq $SAVE_FREQ --log-freq $LOG_FREQ --episodes $EXPECTED_EPISODES --chunk-size $CHUNK_SIZE --n-action-steps $N_ACTION_STEPS ${checkpoint_args[*]} ${start_args[*]}"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
"$PYTHON_BIN" -u "$TRAIN_ENTRY" \
  --dataset "$DATASET" \
  --output "$OUT_DIR" \
  --model-path "$MODEL_PATH" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE" \
  --save-freq "$SAVE_FREQ" \
  --log-freq "$LOG_FREQ" \
  --episodes "$EXPECTED_EPISODES" \
  --chunk-size "$CHUNK_SIZE" \
  --n-action-steps "$N_ACTION_STEPS" \
  "${checkpoint_args[@]}" \
  "${start_args[@]}"

echo "=== $TASK_NAME finished at $(date) exit=$? ==="

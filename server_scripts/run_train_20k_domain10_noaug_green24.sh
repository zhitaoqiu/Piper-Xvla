#!/bin/bash
set -euo pipefail

if [ -z "${Q_WS:-}" ]; then
  if [ -d /root/autodl-tmp/q_ws ]; then
    Q_WS=/root/autodl-tmp/q_ws
  else
    Q_WS=/home/huatecserver/q_ws
  fi
fi
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x /root/miniconda3/envs/lerobot_q/bin/python ]; then
    PYTHON_BIN=/root/miniconda3/envs/lerobot_q/bin/python
  elif [ -x /home/huatecserver/miniconda3/envs/lerobot_q/bin/python ]; then
    PYTHON_BIN=/home/huatecserver/miniconda3/envs/lerobot_q/bin/python
  elif [ -x /root/miniconda3/bin/python ]; then
    PYTHON_BIN=/root/miniconda3/bin/python
  else
    PYTHON_BIN=python
  fi
fi

export PATH="/root/miniconda3/envs/lerobot_q/bin:/home/huatecserver/miniconda3/envs/lerobot_q/bin:/root/miniconda3/bin:$PATH"
export LEROBOT_TRAIN_CMD="${LEROBOT_TRAIN_CMD:-$PYTHON_BIN -m lerobot.scripts.lerobot_train}"
cd "$Q_WS"

DATASET=${DATASET:-$Q_WS/datasets/two_obj_language_48_all_clean}
OUT_DIR=${OUT_DIR:-$Q_WS/outputs/xvla_two_obj_green24_20k_domain10_noaug}
if [ -z "${BASE_DIR:-}" ]; then
  if [ "$Q_WS" = "/root/autodl-tmp/q_ws" ]; then
    BASE_DIR=/root/autodl-tmp/models/xvla-base-piper-domain10
  else
    BASE_DIR=/home/huatecserver/models/xvla-base-piper-domain10
  fi
fi
LOG_DIR=${LOG_DIR:-$Q_WS/logs}
LOG_FILE=${LOG_FILE:-$LOG_DIR/train_20k_domain10_noaug_green24.log}

GREEN_EPISODES=${GREEN_EPISODES:-0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46}
STEPS=${STEPS:-20000}
BATCH_SIZE=${BATCH_SIZE:-4}
NUM_WORKERS=${NUM_WORKERS:-4}
SAVE_FREQ=${SAVE_FREQ:-400}
START_TRAINING=${START_TRAINING:-1}
MIN_FREE_GPU_MB=${MIN_FREE_GPU_MB:-10000}

if [ ! -d "$DATASET" ]; then
  echo "ERROR: missing dataset: $DATASET" >&2
  exit 1
fi
if [ "$START_TRAINING" = "1" ] && [ ! -f "$BASE_DIR/policy_preprocessor.json" ]; then
  echo "ERROR: missing patched base preprocessor: $BASE_DIR/policy_preprocessor.json" >&2
  exit 1
fi
if [ "$START_TRAINING" = "1" ] && [ -e "$OUT_DIR" ]; then
  echo "ERROR: output directory already exists: $OUT_DIR" >&2
  echo "Move it away or choose a new OUT_DIR before starting training." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== train_20k_domain10_noaug_green24 started at $(date) ==="
echo "DATASET=$DATASET"
echo "BASE_DIR=$BASE_DIR"
echo "OUT_DIR=$OUT_DIR"
echo "Q_WS=$Q_WS"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "GREEN_EPISODES=$GREEN_EPISODES"
echo "STEPS=$STEPS BATCH_SIZE=$BATCH_SIZE NUM_WORKERS=$NUM_WORKERS SAVE_FREQ=$SAVE_FREQ"
echo "START_TRAINING=$START_TRAINING"
echo "MIN_FREE_GPU_MB=$MIN_FREE_GPU_MB"
echo "domain_id=10"
echo "image_transforms=false"
echo "no_hardware_access=true"

DATASET="$DATASET" GREEN_EPISODES="$GREEN_EPISODES" BASE_DIR="$BASE_DIR" START_TRAINING="$START_TRAINING" "$PYTHON_BIN" - <<'PY'
from collections import defaultdict
from pathlib import Path
import json
import os

try:
    import pyarrow.parquet as pq
except Exception as exc:
    if os.environ.get("START_TRAINING") == "1":
        raise
    print("green_episode_precheck_skipped=pyarrow_missing")
    print(f"pyarrow_error={type(exc).__name__}: {exc}")
    raise SystemExit(0)

dataset = Path(os.environ["DATASET"])
episodes = [int(item) for item in os.environ["GREEN_EPISODES"].split(",") if item.strip()]
if len(episodes) != 24:
    raise SystemExit(f"ERROR: expected 24 green episodes, got {len(episodes)}: {episodes}")

tasks_path = dataset / "meta" / "tasks.parquet"
task_table = pq.read_table(tasks_path, columns=["task_index", "task"])
tasks = {int(row["task_index"]): str(row["task"]) for row in task_table.to_pylist()}

counts = defaultdict(int)
task_index_by_episode = {}
for parquet_path in sorted((dataset / "data").glob("**/*.parquet")):
    table = pq.read_table(parquet_path, columns=["episode_index", "task_index"])
    for row in table.to_pylist():
        episode_index = int(row["episode_index"])
        if episode_index not in episodes:
            continue
        counts[episode_index] += 1
        task_index_by_episode.setdefault(episode_index, int(row["task_index"]))

missing = [episode for episode in episodes if episode not in counts]
if missing:
    raise SystemExit(f"ERROR: selected episodes missing from dataset: {missing}")

bad = []
for episode in episodes:
    task = tasks.get(task_index_by_episode[episode], "")
    if "green" not in task.lower():
        bad.append((episode, task))
if bad:
    raise SystemExit(f"ERROR: non-green selected episodes: {bad}")

print("green_episode_count=", len(episodes))
print("green_total_frames=", sum(counts.values()))
print("green_episodes_json=", json.dumps(episodes, separators=(",", ":")))
print("green_task=", tasks[task_index_by_episode[episodes[0]]])

preprocessor = Path(os.environ["BASE_DIR"]) / "policy_preprocessor.json"
if preprocessor.exists():
    data = json.loads(preprocessor.read_text())
    for step in data.get("steps", []):
        if step.get("registry_name") == "xvla_add_domain_id":
            print("patched_base_domain_id=", step.get("config", {}).get("domain_id"))
            break
    else:
        raise SystemExit("ERROR: patched base has no xvla_add_domain_id step")
else:
    print("patched_base_missing_for_dry_run=", preprocessor)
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
      echo "Wait for the other training job to finish, or lower MIN_FREE_GPU_MB only if you know it is safe." >&2
      exit 1
    fi
  fi
  start_args+=(--start-training)
else
  echo "training_not_started_by_script=true"
fi

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
"$PYTHON_BIN" -u scripts/train_xvla.py \
  --dataset "$DATASET" \
  --dataset-episodes "$GREEN_EPISODES" \
  --output "$OUT_DIR" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --save-freq "$SAVE_FREQ" \
  --no-image-transforms \
  --skip-dataset-check \
  --pretrained-path "$BASE_DIR" \
  --allow-model-download \
  "${start_args[@]}"

echo "=== train_20k_domain10_noaug_green24 finished at $(date) exit=$? ==="

#!/bin/bash
set -euo pipefail

# X-VLA default-domain fine-tune on the full 48-episode two-object Piper dataset.
#
# Default mode is a read-only precheck and command print:
#   bash scripts/run_train_5090_domain0_noaug_twoobj48.sh
#
# Start training explicitly:
#   START_TRAINING=1 bash scripts/run_train_5090_domain0_noaug_twoobj48.sh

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
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export HF_HOME=${HF_HOME:-/root/autodl-tmp/hf_cache}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/root/autodl-tmp/hf_cache/datasets}
cd "$Q_WS"

TASK_NAME=${TASK_NAME:-xvla_twoobj48_16k_domain0_noaug_b16_5090}
DATASET=${DATASET:-$Q_WS/datasets/two_obj_language_48_all_clean}
BASE_DIR=${BASE_DIR:-/root/autodl-tmp/models/xvla-base}
OUT_DIR=${OUT_DIR:-$Q_WS/outputs/$TASK_NAME}
LOG_DIR=${LOG_DIR:-$Q_WS/logs}
LOG_FILE=${LOG_FILE:-$LOG_DIR/${TASK_NAME}.log}

DOMAIN_ID=${DOMAIN_ID:-0}
EPISODES=${EPISODES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47}
EXPECTED_EPISODES=${EXPECTED_EPISODES:-48}
EXPECTED_FRAMES=${EXPECTED_FRAMES:-5633}
EXPECTED_TASKS=${EXPECTED_TASKS:-2}
EXPECTED_GREEN=${EXPECTED_GREEN:-24}
EXPECTED_BLUE=${EXPECTED_BLUE:-24}

STEPS=${STEPS:-16000}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-8}
SAVE_FREQ=${SAVE_FREQ:-2000}
START_TRAINING=${START_TRAINING:-0}
MIN_FREE_GPU_MB=${MIN_FREE_GPU_MB:-22000}

if [ ! -d "$DATASET" ]; then
  echo "ERROR: missing dataset: $DATASET" >&2
  exit 1
fi
if [ "$START_TRAINING" = "1" ] && [ ! -f "$BASE_DIR/policy_preprocessor.json" ]; then
  echo "ERROR: missing base preprocessor: $BASE_DIR/policy_preprocessor.json" >&2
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
echo "BASE_DIR=$BASE_DIR"
echo "OUT_DIR=$OUT_DIR"
echo "DOMAIN_ID=$DOMAIN_ID"
echo "EPISODES=$EPISODES"
echo "EXPECTED_EPISODES=$EXPECTED_EPISODES EXPECTED_FRAMES=$EXPECTED_FRAMES EXPECTED_TASKS=$EXPECTED_TASKS"
echo "EXPECTED_GREEN=$EXPECTED_GREEN EXPECTED_BLUE=$EXPECTED_BLUE"
echo "STEPS=$STEPS BATCH_SIZE=$BATCH_SIZE NUM_WORKERS=$NUM_WORKERS SAVE_FREQ=$SAVE_FREQ"
echo "START_TRAINING=$START_TRAINING MIN_FREE_GPU_MB=$MIN_FREE_GPU_MB"
echo "image_transforms=false"
echo "no_hardware_access=true"

DATASET="$DATASET" \
EPISODES="$EPISODES" \
EXPECTED_EPISODES="$EXPECTED_EPISODES" \
EXPECTED_FRAMES="$EXPECTED_FRAMES" \
EXPECTED_TASKS="$EXPECTED_TASKS" \
EXPECTED_GREEN="$EXPECTED_GREEN" \
EXPECTED_BLUE="$EXPECTED_BLUE" \
BASE_DIR="$BASE_DIR" \
DOMAIN_ID="$DOMAIN_ID" \
START_TRAINING="$START_TRAINING" \
"$PYTHON_BIN" - <<'PY'
from collections import Counter, defaultdict
from pathlib import Path
import json
import os

try:
    import pyarrow.parquet as pq
except Exception as exc:
    if os.environ.get("START_TRAINING") == "1":
        raise
    print("episode_precheck_skipped=pyarrow_missing")
    print(f"pyarrow_error={type(exc).__name__}: {exc}")
    raise SystemExit(0)

dataset = Path(os.environ["DATASET"])
episodes = [int(item) for item in os.environ["EPISODES"].split(",") if item.strip()]
expected_episodes = int(os.environ["EXPECTED_EPISODES"])
expected_frames = int(os.environ["EXPECTED_FRAMES"])
expected_tasks = int(os.environ["EXPECTED_TASKS"])
expected_green = int(os.environ["EXPECTED_GREEN"])
expected_blue = int(os.environ["EXPECTED_BLUE"])
expected_domain = int(os.environ["DOMAIN_ID"])

if len(episodes) != expected_episodes:
    raise SystemExit(f"ERROR: expected {expected_episodes} episodes, got {len(episodes)}: {episodes}")

info = json.loads((dataset / "meta" / "info.json").read_text())
if int(info.get("total_episodes", -1)) != expected_episodes:
    raise SystemExit(f"ERROR: info total_episodes={info.get('total_episodes')} expected={expected_episodes}")
if int(info.get("total_frames", -1)) != expected_frames:
    raise SystemExit(f"ERROR: info total_frames={info.get('total_frames')} expected={expected_frames}")
if int(info.get("total_tasks", -1)) != expected_tasks:
    raise SystemExit(f"ERROR: info total_tasks={info.get('total_tasks')} expected={expected_tasks}")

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
        if episode_index not in episodes:
            continue
        counts[episode_index] += 1
        task_index_by_episode.setdefault(episode_index, int(row["task_index"]))

missing = [episode for episode in episodes if episode not in counts]
if missing:
    raise SystemExit(f"ERROR: selected episodes missing from dataset: {missing}")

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

video_paths = [
    dataset / "videos" / "observation.images.global_rgb" / "chunk-000" / "file-000.mp4",
    dataset / "videos" / "observation.images.wrist_rgb" / "chunk-000" / "file-000.mp4",
]
missing_video = [str(path) for path in video_paths if not path.exists()]
if missing_video:
    raise SystemExit(f"ERROR: missing video files: {missing_video}")

print("task_rows=", [{"task_index": idx, "task": task} for idx, task in sorted(tasks.items())])
print("episode_count=", len(episodes))
print("total_frames_selected=", sum(counts.values()))
print("green_count=", color_counts["green"])
print("blue_count=", color_counts["blue"])
print("episodes_json=", json.dumps(episodes, separators=(",", ":")))
print("video_files_ok=True")

preprocessor = Path(os.environ["BASE_DIR"]) / "policy_preprocessor.json"
if preprocessor.exists():
    data = json.loads(preprocessor.read_text())
    for step in data.get("steps", []):
        if step.get("registry_name") == "xvla_add_domain_id":
            domain_id = step.get("config", {}).get("domain_id")
            print("base_domain_id=", domain_id)
            if int(domain_id) != expected_domain:
                raise SystemExit(f"ERROR: base domain_id={domain_id}, expected {expected_domain}")
            break
    else:
        raise SystemExit("ERROR: base has no xvla_add_domain_id step")
else:
    print("base_preprocessor_missing_for_dry_run=", preprocessor)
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

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
"$PYTHON_BIN" -u scripts/train_xvla.py \
  --dataset "$DATASET" \
  --dataset-episodes "$EPISODES" \
  --output "$OUT_DIR" \
  --job-name "$TASK_NAME" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --save-freq "$SAVE_FREQ" \
  --no-image-transforms \
  --skip-dataset-check \
  --pretrained-path "$BASE_DIR" \
  --allow-model-download \
  "${start_args[@]}"

echo "=== $TASK_NAME finished at $(date) exit=$? ==="

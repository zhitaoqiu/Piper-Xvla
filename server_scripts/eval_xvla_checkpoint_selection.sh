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
  if [ -x /root/miniconda3/bin/python ]; then
    PYTHON_BIN=/root/miniconda3/bin/python
  else
    PYTHON_BIN=python
  fi
fi

export PATH="/home/huatecserver/miniconda3/envs/lerobot_q/bin:/root/miniconda3/bin:$PATH"
cd "$Q_WS"

DATASET=${DATASET:-$Q_WS/datasets/two_obj_language_48_all_clean}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-$Q_WS/outputs/xvla_two_obj_lang_48_20k_domain10_noaug}
OUT_DIR=${OUT_DIR:-$Q_WS/outputs/eval_xvla/checkpoint_selection_$(date +%Y%m%d_%H%M%S)}
TARGET_STEPS=${TARGET_STEPS:-"4000 8000 12000 16000 20000"}
EPISODES=${EPISODES:-"0 1"}
FRAME_INDEX=${FRAME_INDEX:-0}
MAX_FRAMES=${MAX_FRAMES:-20}
DEVICE=${DEVICE:-cuda}

mkdir -p "$OUT_DIR"

echo "=== XVLA checkpoint selection eval ==="
echo "DATASET=$DATASET"
echo "CHECKPOINT_ROOT=$CHECKPOINT_ROOT"
echo "OUT_DIR=$OUT_DIR"
echo "Q_WS=$Q_WS"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "TARGET_STEPS=$TARGET_STEPS"
echo "EPISODES=$EPISODES"
echo "FRAME_INDEX=$FRAME_INDEX MAX_FRAMES=$MAX_FRAMES DEVICE=$DEVICE"
echo "mode=checkpoint_selection"
echo "no_training=true"
echo "no_hardware_access=true"
echo "no_action_sent=true"

if [ ! -d "$DATASET" ]; then
  echo "ERROR: missing dataset: $DATASET" >&2
  exit 1
fi

declare -a CHECKPOINTS=()
if [ "$#" -gt 0 ]; then
  CHECKPOINTS=("$@")
else
  for step in $TARGET_STEPS; do
    printf -v six "%06d" "$step"
    for candidate in "$CHECKPOINT_ROOT/$six" "$CHECKPOINT_ROOT/$step"; do
      if [ -d "$candidate/pretrained_model" ]; then
        CHECKPOINTS+=("$candidate")
        break
      fi
    done
  done
fi

if [ "${#CHECKPOINTS[@]}" -eq 0 ]; then
  echo "ERROR: no checkpoints found. Pass checkpoint dirs explicitly, or set CHECKPOINT_ROOT/TARGET_STEPS." >&2
  exit 1
fi

printf '%s\n' "${CHECKPOINTS[@]}" > "$OUT_DIR/checkpoints.txt"
echo "checkpoints:"
cat "$OUT_DIR/checkpoints.txt"

for checkpoint in "${CHECKPOINTS[@]}"; do
  if [ ! -d "$checkpoint/pretrained_model" ] && [ ! -f "$checkpoint/config.json" ]; then
    echo "ERROR: invalid checkpoint: $checkpoint" >&2
    exit 1
  fi

  ckpt_name=$(basename "$checkpoint")
  echo
  echo "=== evaluating $checkpoint ==="

  for episode in $EPISODES; do
    prompt_csv="$OUT_DIR/${ckpt_name}_prompt_ep${episode}_f${FRAME_INDEX}.csv"
    offline_csv="$OUT_DIR/${ckpt_name}_offline_ep${episode}_mae${MAX_FRAMES}.csv"

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_CACHE=/tmp/piper_xvla_hf_cache/datasets PYTHONPATH=src \
    "$PYTHON_BIN" scripts/eval_xvla_prompt_sensitivity.py \
      --dataset "$DATASET" \
      --checkpoint "$checkpoint" \
      --episode-index "$episode" \
      --frame-index "$FRAME_INDEX" \
      --device "$DEVICE" \
      --exec-horizon 1 \
      --reset-policy-between-prompts \
      --output-csv "$prompt_csv"

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_CACHE=/tmp/piper_xvla_hf_cache/datasets PYTHONPATH=src \
    "$PYTHON_BIN" scripts/eval_xvla_offline_episode.py \
      --dataset "$DATASET" \
      --checkpoint "$checkpoint" \
      --episode-index "$episode" \
      --device "$DEVICE" \
      --exec-horizon 1 \
      --reset-policy-each-frame \
      --max-frames "$MAX_FRAMES" \
      --output-csv "$offline_csv"
  done
done

SUMMARY="$OUT_DIR/summary.csv"
"$PYTHON_BIN" - "$OUT_DIR" "$SUMMARY" <<'PY'
import csv
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
summary = Path(sys.argv[2])

def read_metrics(path: Path) -> dict[str, str]:
    metrics = {}
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                metrics[row[0]] = row[1]
    return metrics

rows = []
for path in sorted(out_dir.glob("*.csv")):
    if path.name == "summary.csv":
        continue
    metrics = read_metrics(path)
    kind = "prompt" if "_prompt_" in path.name else "offline"
    rows.append({
        "file": path.name,
        "kind": kind,
        "checkpoint": metrics.get("checkpoint", ""),
        "episode_index": metrics.get("episode_index", ""),
        "domain_id": metrics.get("domain_id", ""),
        "exec_horizon": metrics.get("exec_horizon", ""),
        "reset_between_prompts": metrics.get("reset_between_prompts", ""),
        "mode": metrics.get("mode", ""),
        "diff_sum": metrics.get("diff_sum", ""),
        "mae": metrics.get("mae", ""),
        "limit_warnings": metrics.get("limit_warnings", ""),
        "nan_inf_count": metrics.get("nan_inf_count", metrics.get("nan_count", "")),
    })

fieldnames = [
    "file",
    "kind",
    "checkpoint",
    "episode_index",
    "domain_id",
    "exec_horizon",
    "reset_between_prompts",
    "mode",
    "diff_sum",
    "mae",
    "limit_warnings",
    "nan_inf_count",
]
with summary.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"summary_saved={summary}")
PY

echo "=== eval finished ==="
echo "OUT_DIR=$OUT_DIR"
echo "SUMMARY=$SUMMARY"

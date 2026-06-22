#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_SCRIPT="$SCRIPT_DIR/run_train_5090_domain10_noaug_green24.sh"

if [ ! -f "$BASE_SCRIPT" ]; then
  echo "ERROR: missing base script: $BASE_SCRIPT" >&2
  exit 1
fi

if [ -z "${Q_WS:-}" ]; then
  if [ -d /root/autodl-tmp/q_ws ]; then
    Q_WS=/root/autodl-tmp/q_ws
  else
    Q_WS=/home/huatecserver/q_ws
  fi
fi

export Q_WS
export TASK_NAME=${TASK_NAME:-xvla_balanced40_20k_domain10_noaug_5090}
export EPISODES=${EPISODES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39}
export EXPECTED_EPISODES=${EXPECTED_EPISODES:-40}
export EXPECTED_GREEN=${EXPECTED_GREEN:-20}
export EXPECTED_BLUE=${EXPECTED_BLUE:-20}
export OUT_DIR=${OUT_DIR:-${Q_WS:-/root/autodl-tmp/q_ws}/outputs/$TASK_NAME}
export LOG_FILE=${LOG_FILE:-${Q_WS:-/root/autodl-tmp/q_ws}/logs/${TASK_NAME}.log}

exec "$BASE_SCRIPT"

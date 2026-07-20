#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-${LIVEGRAPH_MODEL:-}}"
TRAIN_FILE="${TRAIN_FILE:-$ROOT/data/grpo_v1/train.jsonl}"
OUT="${OUT:-$ROOT/checkpoints/grpo_v1}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-$ROOT/configs/accelerate_zero3_grpo_4gpu.yaml}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
MAX_STEPS="${MAX_STEPS:--1}"
WALL_HOURS="${WALL_HOURS:-0}"
EXPECTED_WORLD_SIZE="${EXPECTED_WORLD_SIZE:-4}"

[[ -n "$MODEL" ]] || {
  printf 'Set MODEL (or LIVEGRAPH_MODEL) to a local Gemma 4 checkpoint.\n' >&2
  exit 2
}
[[ -f "$TRAIN_FILE" ]] || {
  printf 'Missing %s; run build_grpo_graph_v1.py first.\n' "$TRAIN_FILE" >&2
  exit 2
}
if [[ "$MAX_STEPS" == "-1" && "$WALL_HOURS" == "0" ]]; then
  printf 'Set MAX_STEPS>=1 or WALL_HOURS>0.\n' >&2
  exit 2
fi

mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES="$GPU_IDS" \
MODEL="$MODEL" TRAIN_FILE="$TRAIN_FILE" OUT="$OUT" \
MAX_STEPS="$MAX_STEPS" WALL_HOURS="$WALL_HOURS" \
EXPECTED_WORLD_SIZE="$EXPECTED_WORLD_SIZE" \
  "$ACCELERATE_BIN" launch --config_file "$ACCELERATE_CONFIG" \
    "$ROOT/scripts/train_grpo.py"

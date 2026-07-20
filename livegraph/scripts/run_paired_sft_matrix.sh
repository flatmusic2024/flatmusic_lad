#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-$ROOT/configs/ds_zero3_4gpu.yaml}"
STATUS_LOG="${STATUS_LOG:-$ROOT/logs/sft_matrix_driver.log}"
MODEL="${MODEL:-${LIVEGRAPH_MODEL:-}}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
SFT_SEEDS="${SFT_SEEDS:-11 23 37}"
EPOCHS="${EPOCHS:-8}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
MIN_FREE_GIB="${MIN_FREE_GIB:-70}"
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-90m}"
NUMA_NODE="${NUMA_NODE:-}"

[[ -n "$MODEL" ]] || {
  printf 'Set MODEL (or LIVEGRAPH_MODEL) to a local Gemma 4 checkpoint.\n' >&2
  exit 2
}
command -v "$PYTHON_BIN" >/dev/null
command -v "$ACCELERATE_BIN" >/dev/null

cd "$ROOT"
mkdir -p checkpoints logs
exec 9>"$ROOT/checkpoints/.sft_matrix.lock"
flock -n 9 || {
  printf 'Another SFT matrix launcher holds %s.\n' "$ROOT/checkpoints/.sft_matrix.lock" >&2
  exit 3
}

timestamp() {
  date -u +'%Y-%m-%dT%H:%M:%SZ'
}

status() {
  printf '%s %s\n' "$(timestamp)" "$*" | tee -a "$STATUS_LOG"
}

manifest_complete() {
  local out="$1"
  local representation="$2"
  local seed="$3"
  "$PYTHON_BIN" - "$out/RUN_MANIFEST.json" "$representation" "$seed" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
representation = sys.argv[2]
seed = int(sys.argv[3])
if not path.is_file():
    raise SystemExit(1)
manifest = json.loads(path.read_text(encoding="utf-8"))
ok = (
    manifest.get("representation") == representation
    and manifest.get("seed") == seed
    and manifest.get("model_saved") is True
    and manifest.get("global_batch_size") == 32
    and manifest.get("loss_scope") == "completion_only"
    and manifest.get("audit", {}).get("truncated_rows") == 0
    and manifest.get("train_metrics", {}).get("train_runtime", 0) > 0
)
raise SystemExit(0 if ok else 1)
PY
}

free_gib() {
  df --output=avail -BG "$ROOT" | awk 'NR==2 {gsub(/G/, "", $1); print $1}'
}

start_telemetry() {
  local name="$1"
  local telemetry="$ROOT/logs/telemetry_${name}.csv"
  if ! command -v nvidia-smi >/dev/null; then
    TELEMETRY_PID=""
    return
  fi
  (
    printf 'timestamp_utc,gpu_index,memory_used_mib,memory_total_mib,utilization_pct,temperature_c,power_w\n'
    while true; do
      local now
      now="$(timestamp)"
      nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw \
        --format=csv,noheader,nounits | awk -v ts="$now" -F', ' '{print ts "," $0}'
      sleep 30
    done
  ) >>"$telemetry" 2>&1 &
  TELEMETRY_PID=$!
}

stop_telemetry() {
  if [[ -n "${TELEMETRY_PID:-}" ]] && kill -0 "$TELEMETRY_PID" 2>/dev/null; then
    kill "$TELEMETRY_PID" 2>/dev/null || true
    wait "$TELEMETRY_PID" 2>/dev/null || true
  fi
  TELEMETRY_PID=""
}

run_one() {
  local representation="$1"
  local seed="$2"
  local data="$ROOT/data/sft_${representation}.jsonl"
  local name="${representation}_seed${seed}"
  local out="$ROOT/checkpoints/$name"

  [[ -f "$data" ]] || {
    status "STOP $name: missing $data; build the benchmark first"
    return 40
  }
  if manifest_complete "$out" "$representation" "$seed"; then
    status "SKIP $name: validated completed manifest"
    return
  fi
  if [[ -e "$out" ]]; then
    status "STOP $name: output exists without a valid completed manifest: $out"
    return 41
  fi

  local available
  available="$(free_gib)"
  if (( available < MIN_FREE_GIB )); then
    status "STOP $name: only ${available} GiB free; threshold is ${MIN_FREE_GIB} GiB"
    return 42
  fi

  local -a numa=()
  if [[ -n "$NUMA_NODE" ]]; then
    command -v numactl >/dev/null
    numa=(numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE")
  fi

  status "START $name free_gib=$available gpus=$GPU_IDS"
  start_telemetry "$name"
  trap stop_telemetry RETURN
  set +e
  CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  MODEL="$MODEL" DATA="$data" OUT="$out" REPRESENTATION="$representation" \
  SEED="$seed" EPOCHS="$EPOCHS" MAX_STEPS=-1 SAVE_MODEL=1 \
  MAX_LENGTH="$MAX_LENGTH" LEARNING_RATE="$LEARNING_RATE" \
    timeout --signal=TERM --kill-after=10m "$TRAIN_TIMEOUT" \
      "${numa[@]}" "$ACCELERATE_BIN" launch \
        --config_file "$ACCELERATE_CONFIG" "$ROOT/scripts/train_paired_sft.py" \
        2>&1 | tee "$ROOT/logs/train_${name}.log"
  local train_rc=${PIPESTATUS[0]}
  set -e
  stop_telemetry
  trap - RETURN

  if (( train_rc != 0 )); then
    status "FAIL $name exit_code=$train_rc"
    return "$train_rc"
  fi
  manifest_complete "$out" "$representation" "$seed" || {
    status "FAIL $name: post-run manifest validation failed"
    return 43
  }
  status "DONE $name free_gib=$(free_gib)"
}

status "MATRIX DRIVER START pid=$$"
for seed in $SFT_SEEDS; do
  # Alternate representations within each seed to limit time-order confounding.
  run_one typed_graph "$seed"
  run_one linear_trace "$seed"
done
status "MATRIX DRIVER COMPLETE"

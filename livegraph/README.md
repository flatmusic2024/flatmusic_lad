# LiveGraph

Portable research code accompanying **LiveGraph: Graph-State Export and a Matched Graph-vs-Linear Benchmark**.

This repository contains the deterministic benchmark generator and verifier, matched full-parameter SFT and GRPO/RLVR training lanes, endpoint evaluators, paired statistical summaries, robustness subset builders, and integrity tests used by the manuscript. It deliberately excludes model weights, generated datasets, predictions, machine logs, host-control scripts, and private orchestration-engine sources.

## Repository map

- `build_benchmark_v3.py`, `verifier.py`: deterministic paired benchmark and exact graph verifier.
- `scripts/train_paired_sft.py`: completion-only, matched full-parameter SFT.
- `scripts/build_grpo_graph_v1.py`, `scripts/train_grpo.py`: frozen GRPO graph task and exact-verifier reward.
- `scripts/eval_*`, `scripts/summarize_*`, `scripts/compare_*`: resumable OpenAI-compatible endpoint evaluation and paired statistics.
- `scripts/aggregate_sft_matrix.py`: main six-cell SFT aggregation and figures.
- `scripts/validate_sft_matrix_integrity.py`: fail-closed dataset, log, manifest, and SafeTensors-header checks.
- `configs/`: the four-GPU ZeRO-3 configurations used for SFT and GRPO.
- `docs/`: environment, provenance, and release-boundary details.

## Install

Python 3.12 was used for the paper runs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-core.txt -r requirements-dev.txt
```

Install `requirements-training.txt` in the CUDA environment used for training. The recorded runs used a CUDA 13.0 build of PyTorch; install the matching PyTorch wheel from the official PyTorch index before installing the remaining packages. Inference used a separate vLLM environment described in `requirements-inference.txt`.

The code expects a locally acquired Gemma 4 31B checkpoint. Model weights and tokenizer files are not covered by this repository's Apache-2.0 license; obtain them under the upstream model terms.

```bash
export MODEL_DIR=/absolute/path/to/gemma-4-31B
export LIVEGRAPH_MODEL="$MODEL_DIR"
```

## 1. Build the deterministic benchmark

No model inference or network call is made. The tokenizer and chat template are used only for exact matched-token budgeting.

```bash
python build_benchmark_v3.py \
  --output-dir data \
  --tokenizer-json "$MODEL_DIR/tokenizer.json" \
  --chat-template "$MODEL_DIR/chat_template.jinja"

python test_benchmark_v3.py \
  --data-dir data \
  --tokenizer-json "$MODEL_DIR/tokenizer.json" \
  --chat-template "$MODEL_DIR/chat_template.jinja"
```

The default build creates 480 paired SFT examples and 19,200 held-out semantic variants in each representation. The generated `manifest.json` records content digests, counts, balance, uniqueness, and tokenizer/template digests without embedding local filesystem paths.

## 2. Matched SFT matrix

The paper matrix uses seeds 11, 23, and 37, alternating typed-graph and linear-trace arms. Each arm uses four GPUs and the same global batch size and schedule.

```bash
MODEL="$MODEL_DIR" GPU_IDS=0,1,2,3 \
  scripts/run_paired_sft_matrix.sh
```

Useful overrides include `ACCELERATE_BIN`, `ACCELERATE_CONFIG`, `SFT_SEEDS`, `MIN_FREE_GIB`, `TRAIN_TIMEOUT`, and optional `NUMA_NODE`. Existing incomplete output directories are never overwritten.

After all six arms finish:

```bash
python scripts/validate_sft_matrix_integrity.py \
  --root . --model "$MODEL_DIR" --require-complete \
  --output results/sft_matrix_integrity.json

python scripts/aggregate_sft_matrix.py \
  --results-dir results \
  --manifest manifest.json \
  --output-dir results/sft_matrix
```

The validator defaults to the `portable` source profile: it binds every run to the currently checked-out runner while retaining the paper's frozen data, model, and tensor-schema contracts. Use `--profile paper-snapshot` only when auditing the original 2026-07-18 artifact tree.

## 3. GRPO/RLVR

```bash
python scripts/build_grpo_graph_v1.py --output-dir data/grpo_v1

MODEL="$MODEL_DIR" OUT="$PWD/checkpoints/grpo_v1" \
MAX_STEPS=50000 WALL_HOURS=4 GPU_IDS=0,1,2,3 \
  scripts/run_grpo_4gpu.sh
```

`train_grpo.py` independently recomputes each answer from the canonical semantic specification, verifies item/spec/prompt hashes, and rewards only exact `TRUE` or `FALSE` completions. It refuses an unbounded launch and checks the requested distributed world size.

To compare the base model and final adapter, serve both aliases from an OpenAI-compatible vLLM endpoint:

```bash
vllm serve "$MODEL_DIR" \
  --served-model-name livegraph-grpo-pre \
  --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 8192 \
  --language-model-only --reasoning-parser gemma4 \
  --enable-lora \
  --lora-modules "livegraph-grpo-post=$PWD/checkpoints/grpo_v1/final_adapter" \
  --max-lora-rank 16 --max-loras 1 --host 127.0.0.1 --port 8010
```

Then evaluate each ID/OOD and graph/ordered cell. For example:

```bash
mkdir -p results/grpo_v1_endpoint
python scripts/eval_grpo_endpoint.py \
  --input data/grpo_v1/eval_id_graph.jsonl \
  --output results/grpo_v1_endpoint/eval_id_pre_graph.jsonl \
  --endpoint http://127.0.0.1:8010/v1/chat/completions \
  --model livegraph-grpo-pre --label pre \
  --expected-split eval_id --expected-view graph \
  --workers 64 --temperature 0 --no-enable-thinking
```

Repeat for `pre`/`post`, `graph`/`ordered`, and `eval_id`/`eval_ood`, then summarize one split:

```bash
python scripts/summarize_grpo_eval.py \
  --input results/grpo_v1_endpoint/eval_id_pre_graph.jsonl \
  --input results/grpo_v1_endpoint/eval_id_pre_ordered.jsonl \
  --input results/grpo_v1_endpoint/eval_id_post_graph.jsonl \
  --input results/grpo_v1_endpoint/eval_id_post_ordered.jsonl \
  --pre-label pre --post-label post \
  --output results/grpo_v1_endpoint/eval_id_paired_summary.json
```

## 4. Main benchmark endpoint evaluation

`eval_benchmark_v3.py` is resumable and writes one JSON record per item. A complete run uses both representation files.

```bash
python scripts/eval_benchmark_v3.py \
  --input data/eval_typed_graph.jsonl \
  --output results/model_typed_graph.predictions.jsonl \
  --endpoint http://127.0.0.1:8004/v1/chat/completions \
  --model served-model-name --run-name model-run

python scripts/eval_benchmark_v3.py \
  --input data/eval_linear_trace.jsonl \
  --output results/model_linear_trace.predictions.jsonl \
  --endpoint http://127.0.0.1:8004/v1/chat/completions \
  --model served-model-name --run-name model-run

python scripts/summarize_benchmark_v3.py \
  --input results/model_typed_graph.predictions.jsonl \
  --input results/model_linear_trace.predictions.jsonl \
  --output results/model.summary.json
```

The native-robustness, edge-deletion, decoding-protocol, and RelAssum scripts are included because those analyses appear in the manuscript. RelAssum generation calls an external model endpoint and is not byte-deterministic; treat the frozen dataset and its manifest as the reproducibility object.

## Tests

```bash
scripts/run_cpu_tests.sh
```

Tests that need the optional training stack or generated full dataset skip cleanly when those inputs are absent. Set `LIVEGRAPH_TEST_MODEL` to enable the real-tokenizer GRPO check.

## Release boundaries

- No credentials are required for loopback endpoints. If an evaluator targets an authenticated endpoint, it reads the key only from the environment variable selected by `--api-key-env` (default: `OPENAI_API_KEY`).
- No remote hostnames, private IPs, usernames, process IDs, container paths, or machine-control scripts are included.
- Checkpoints and base-model files are intentionally excluded. Publish adapters or full weights separately only after reviewing the upstream model license and adding model-card provenance.
- The orchestration exporter cited by the system audit is not bundled; see `docs/EXPORTER_SCOPE.md`.

## License

The code in this repository is licensed under Apache License 2.0. Model weights, tokenizer assets, generated model responses, and third-party datasets may have separate terms.

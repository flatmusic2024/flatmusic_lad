# Reproducibility record

## Recorded software

The long-run manifests recorded the following training stack:

| Component | Version |
|---|---:|
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.13.0 |
| TRL | 1.8.0 |
| PEFT | 0.19.1 |
| Accelerate | 1.14.0 |
| DeepSpeed | 0.19.2 |
| Datasets | 5.0.0 |
| Tokenizers | 0.22.2 |
| vLLM (evaluation) | 0.24.0 |

The SFT and GRPO configs use one node and four processes under ZeRO-3. The recorded hardware was NVIDIA B200. Exact driver, container image digest, OS package snapshot, and base-model repository revision were not retained; these are known limits on bitwise end-to-end reproduction.

## Frozen benchmark digests

The paper's deterministic build records these principal SHA-256 values:

| Artifact | SHA-256 |
|---|---|
| `data/semantic_train.jsonl` | `ab2e3bd09af940380c4572b3cd54ba6de3b7ff0c64d044eacaa107a84e274dc9` |
| `data/semantic_heldout.jsonl` | `99bcea6052e54305d6c8143cfda8779e0b14d95b7fb1c67a47734f9f00b406a0` |
| `data/semantic_eval_variants.jsonl` | `54ec99924e5f0c711dee6318e0cfbfb1bc2167fe11a84553865f9985e0d18efe` |
| `data/sft_linear_trace.jsonl` | `d5bdea5629c84bbd7fec51f5969e06612b27b817bc302a15045fe7a46e2eb792` |
| `data/sft_typed_graph.jsonl` | `fcf057fe3ae0df7342c617d5d097fa1c3e598bb4f6d5608e21db4fe2d13bc850` |
| `data/eval_linear_trace.jsonl` | `ad1efd63994fc2693c114bcc543449efd379ad2afd63c82b4c14c7f6a6df284e` |
| `data/eval_typed_graph.jsonl` | `5e60fcf3c4f1eafdb320f609540eb5e11d0b03e2f950d2be8ce944293ac5f33a` |
| `data/grpo_v1/train.jsonl` | `fe821d02b0ece424278e306ad26a144878e6123208c00d87fe4316363c8594c1` |
| `data/grpo_v1/manifest.json` | `a800a785a0f4e2c21811085466adb9bc4e33ca431347e9c6bb1e7eda775f0dc5` |

The sanitized generator intentionally records tokenizer/template filenames and content hashes instead of absolute source paths. Consequently, its top-level `manifest.json` digest differs from the historical paper snapshot even when all generated JSONL payloads match. Use the per-file digests above as the portable contract.

## Determinism levels

- Core paired benchmark: deterministic given the source, seed, tokenizer bytes, and chat-template bytes.
- GRPO task data: deterministic and independently validated by semantic and prompt hashes.
- Endpoint inference: temperature-zero in the main benchmark, but exact byte identity can still depend on engine/kernel versions.
- Training: seeded and matched, not guaranteed bitwise deterministic across distributed kernels or hardware generations.
- RelAssum generation: sampled from an external endpoint and not byte-deterministic. The frozen dataset is the reproducibility object.

## Checkpoint policy

The original six SFT checkpoints are full-weight checkpoints of roughly 62.5 GB each. GRPO is represented by a LoRA adapter plus optional optimizer/RNG resume state. This source repository contains neither. A separate model release should provide content hashes, a complete model card, upstream base-model identity/revision, and all required license notices.

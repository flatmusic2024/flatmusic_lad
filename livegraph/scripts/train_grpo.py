#!/usr/bin/env python3
"""Train LiveGraph with deterministic GRPO/RLVR on the frozen graph task.

This entry point is intentionally conservative:

* the saved Gemma4 checkpoint is loaded with an explicit tokenizer, not the
  unavailable multimodal AutoProcessor;
* ``<turn|>`` (token 106) is made the runtime EOS so TRL masks completions at
  the actual chat-turn boundary;
* a text-only LoRA-r16 adapter is optimized under four-way ZeRO-3;
* every reward recomputes the answer from the canonical semantic spec and
  rechecks item/spec/prompt hashes before scoring exact TRUE/FALSE output.

Set MAX_STEPS and/or WALL_HOURS.  The script refuses an unbounded accidental
launch and, by default, requires WORLD_SIZE=4.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import accelerate  # noqa: E402
import datasets  # noqa: E402
import deepspeed  # noqa: E402
import peft  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import trl  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import LoraConfig, TaskType  # noqa: E402
from transformers import AutoTokenizer, TrainerCallback  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from build_grpo_graph_v1 import (  # noqa: E402
    GENERATOR_VERSION,
    SCHEMA_VERSION,
    canonical_json,
    item_id_from_spec_json,
    prompt_hash as compute_prompt_hash,
    solve_spec_json,
    spec_hash_from_json,
    validate_row,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.environ.get("LIVEGRAPH_MODEL")
DEFAULT_TRAIN_FILE = ROOT / "data" / "grpo_v1" / "train.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "checkpoints" / "grpo_v1"

TURN_END_TOKEN = "<turn|>"
EXPECTED_TURN_END_ID = 106
EXPECTED_LORA_R16_PARAMS = 122_429_440
# PEFT + DeepSpeed ZeRO-3 requires reentrant activation checkpointing.  With
# non-reentrant checkpointing, ZeRO can repartition gathered parameters before
# PyTorch's recomputation hook runs, changing full matrix metadata to shape
# [0] on every rank during the first backward pass.
GRADIENT_CHECKPOINTING_USE_REENTRANT = True
LORA_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))$"
)
ANSWER_RE = re.compile(r"^\s*(TRUE|FALSE)\s*$", re.IGNORECASE)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a Boolean value, got {value!r}")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value is None or not value.strip() else int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value is None or not value.strip() else float(value)


def _is_rank_zero() -> bool:
    return _env_int("RANK", 0) == 0


def _file_sha256(path: Path) -> str:
    digest = __import__("hashlib").sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(value) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        content = completion[-1].get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
    return ""


@lru_cache(maxsize=16_384)
def _cached_gold(spec_json: str) -> str:
    return solve_spec_json(spec_json)


def exact_graph_reward(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    completion_ids: Sequence[Any],
    gold: Sequence[str],
    hop: Sequence[int],
    item_id: Sequence[str],
    spec_json: Sequence[str],
    spec_hash: Sequence[str],
    prompt_hash: Sequence[str],
    trainer_state: Any,
    log_metric: Any = None,
    **_: Any,
) -> list[float]:
    """Exact deterministic reward with independent semantic re-verification."""

    lengths = {
        len(prompts),
        len(completions),
        len(completion_ids),
        len(gold),
        len(hop),
        len(item_id),
        len(spec_json),
        len(spec_hash),
        len(prompt_hash),
    }
    if len(lengths) != 1:
        raise RuntimeError(f"reward arguments have inconsistent batch lengths: {sorted(lengths)}")

    rewards: list[float] = []
    formatted = 0
    for index in range(len(completions)):
        semantic = spec_json[index]
        recomputed_hash = spec_hash_from_json(semantic)
        if recomputed_hash != spec_hash[index]:
            raise RuntimeError(f"reward spec hash mismatch for {item_id[index]}")
        if item_id_from_spec_json(semantic) != item_id[index]:
            raise RuntimeError(f"reward item ID mismatch for {item_id[index]}")
        if compute_prompt_hash(prompts[index]) != prompt_hash[index]:
            raise RuntimeError(f"reward prompt hash mismatch for {item_id[index]}")

        verified_gold = _cached_gold(semantic)
        if verified_gold != gold[index]:
            raise RuntimeError(f"stored gold disagrees with verifier for {item_id[index]}")
        parsed_spec = json.loads(semantic)
        if int(parsed_spec["hop"]) != int(hop[index]):
            raise RuntimeError(f"reward hop mismatch for {item_id[index]}")

        text = _completion_text(completions[index])
        match = ANSWER_RE.fullmatch(text)
        if match is not None:
            formatted += 1
        prediction = match.group(1).upper() if match is not None else None
        rewards.append(float(prediction == verified_gold))

    if callable(log_metric) and rewards:
        log_metric("verifier_format_rate", formatted / len(rewards))
        log_metric("verifier_exact_accuracy", sum(rewards) / len(rewards))
    return rewards


def validate_training_file(path: Path) -> dict[str, Any]:
    """Fail before model loading if any frozen row or hash is corrupt."""

    if not path.is_file():
        raise FileNotFoundError(f"frozen GRPO training file not found: {path}")
    count = 0
    item_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    hop_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    labels_by_hop: dict[str, Counter[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise RuntimeError(f"blank line in frozen dataset at {path}:{line_number}")
            row = json.loads(line)
            validate_row(row)
            if row["split"] != "train" or row["view"] != "graph":
                raise RuntimeError(f"unexpected train row split/view at {path}:{line_number}")
            if row["item_id"] in item_ids:
                raise RuntimeError(f"duplicate item ID at {path}:{line_number}: {row['item_id']}")
            if row["prompt_hash"] in prompt_hashes:
                raise RuntimeError(f"duplicate prompt hash at {path}:{line_number}")
            item_ids.add(row["item_id"])
            prompt_hashes.add(row["prompt_hash"])
            hop_counts[str(row["hop"])] += 1
            label_counts[str(row["gold"])] += 1
            labels_by_hop.setdefault(str(row["hop"]), Counter())[str(row["gold"])] += 1
            count += 1

    if count != 3_328:
        raise RuntimeError(f"expected 3328 frozen train rows, found {count}")
    if label_counts != Counter({"TRUE": 1_664, "FALSE": 1_664}):
        raise RuntimeError(f"training labels are not exactly balanced: {dict(label_counts)}")
    expected_hops = {str(hop) for hop in range(4, 17)}
    if set(hop_counts) != expected_hops:
        raise RuntimeError(f"training hop set mismatch: {sorted(hop_counts)}")
    for hop in sorted(expected_hops, key=int):
        if hop_counts[hop] != 256 or labels_by_hop[hop] != Counter({"TRUE": 128, "FALSE": 128}):
            raise RuntimeError(
                f"hop {hop} must have 256 rows and 128/128 labels; "
                f"got rows={hop_counts[hop]}, labels={dict(labels_by_hop[hop])}"
            )

    file_sha256 = _file_sha256(path)
    manifest_path = path.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"frozen dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_train = manifest.get("files", {}).get(path.name, {})
    if manifest_train.get("sha256") != file_sha256 or manifest_train.get("rows") != count:
        raise RuntimeError(
            "frozen train file does not match its manifest: "
            f"file_sha256={file_sha256}, manifest={manifest_train}"
        )
    return {
        "path": str(path),
        "sha256": file_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _file_sha256(manifest_path),
        "rows": count,
        "hop_counts": dict(sorted(hop_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "unique_item_ids": len(item_ids),
        "unique_prompt_hashes": len(prompt_hashes),
    }


def prepare_tokenizer(model_path: Path) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    turn_end_id = tokenizer.convert_tokens_to_ids(TURN_END_TOKEN)
    if turn_end_id != EXPECTED_TURN_END_ID:
        raise RuntimeError(
            f"expected {TURN_END_TOKEN!r} token ID {EXPECTED_TURN_END_ID}, got {turn_end_id}"
        )
    tokenizer.eos_token = TURN_END_TOKEN
    if tokenizer.eos_token_id != EXPECTED_TURN_END_ID:
        raise RuntimeError("failed to install Gemma4 turn-end token as runtime EOS")
    if tokenizer.pad_token is None:
        raise RuntimeError("checkpoint tokenizer unexpectedly lacks a pad token")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    probe = [
        {"role": "system", "content": "probe"},
        {"role": "user", "content": "probe"},
        {"role": "assistant", "content": "TRUE"},
    ]
    encoded = tokenizer.apply_chat_template(
        probe, add_generation_prompt=False, tokenize=True, return_dict=True
    )["input_ids"]
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    if EXPECTED_TURN_END_ID not in encoded[-5:]:
        raise RuntimeError("chat template probe does not terminate the assistant turn with token 106")
    return tokenizer


class WallClockStopCallback(TrainerCallback):
    def __init__(self, hours: float):
        self.seconds = max(0.0, hours * 3600.0)
        self.deadline: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):  # noqa: ANN001
        self.deadline = time.monotonic() + self.seconds if self.seconds > 0 else None
        return control

    def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001
        if self.deadline is not None and time.monotonic() >= self.deadline:
            control.should_training_stop = True
            control.should_save = True
        return control


class JsonlMetricsCallback(TrainerCallback):
    def __init__(self, path: Path, truncate: bool):
        self.path = path
        self.truncate = truncate

    def on_train_begin(self, args, state, control, **kwargs):  # noqa: ANN001
        if state.is_world_process_zero:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.truncate:
                self.path.write_text("", encoding="utf-8")
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
        if state.is_world_process_zero and logs:
            record = {"step": state.global_step, "epoch": state.epoch, **logs}
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(canonical_json(record) + "\n")
        return control


def _logical_numel(parameter: torch.nn.Parameter) -> int:
    return int(getattr(parameter, "ds_numel", parameter.numel()))


def _parameter_summary(model: torch.nn.Module) -> dict[str, Any]:
    total = sum(_logical_numel(parameter) for parameter in model.parameters())
    trainable = sum(_logical_numel(parameter) for parameter in model.parameters() if parameter.requires_grad)
    adapted = [name for name, module in model.named_modules() if hasattr(module, "lora_A")]
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_fraction": trainable / total if total else 0.0,
        "adapted_module_count": len(adapted),
    }


def _diagnostics(log_history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def values(key: str) -> list[float]:
        output: list[float] = []
        for row in log_history:
            value = row.get(key)
            if isinstance(value, (int, float)):
                output.append(float(value))
        return output

    reward_std = values("reward_std")
    zero_std = values("frac_reward_zero_std")
    grad_norm = values("grad_norm")
    clipped = values("completions/clipped_ratio")
    return {
        "logged_steps": len(log_history),
        "reward_std_nonzero_steps": sum(value > 0 for value in reward_std),
        "reward_std_mean": statistics.fmean(reward_std) if reward_std else None,
        "frac_reward_zero_std_mean": statistics.fmean(zero_std) if zero_std else None,
        "max_grad_norm": max(grad_norm) if grad_norm else None,
        "completion_clipped_ratio_mean": statistics.fmean(clipped) if clipped else None,
        "smoke_gates": {
            "saw_nonzero_reward_std": any(value > 0 for value in reward_std),
            "saw_nonzero_grad_norm": any(value > 0 for value in grad_norm),
            "all_logged_groups_zero_variance": bool(zero_std) and all(value >= 1.0 for value in zero_std),
        },
    }


def _resume_value(output_dir: Path) -> str | bool | None:
    requested = os.environ.get("RESUME_FROM_CHECKPOINT", "").strip()
    if not requested:
        return None
    if requested.lower() in {"1", "true", "yes", "auto"}:
        latest = get_last_checkpoint(str(output_dir))
        if latest is None:
            raise FileNotFoundError(f"RESUME_FROM_CHECKPOINT=auto but no checkpoint exists in {output_dir}")
        return latest
    candidate = Path(requested).resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(f"resume checkpoint is not a directory: {candidate}")
    return str(candidate)


def main() -> None:
    model_value = os.environ.get("MODEL") or DEFAULT_MODEL
    if not model_value:
        raise RuntimeError("set MODEL (or LIVEGRAPH_MODEL) to a local Gemma 4 checkpoint")
    model_path = Path(model_value).resolve()
    train_file = Path(os.environ.get("TRAIN_FILE", str(DEFAULT_TRAIN_FILE))).resolve()
    output_dir = Path(os.environ.get("OUT", str(DEFAULT_OUTPUT_DIR))).resolve()
    max_steps = _env_int("MAX_STEPS", -1)
    wall_hours = _env_float("WALL_HOURS", 0.0)
    smoke = _env_bool("SMOKE", False)
    if smoke and max_steps < 1:
        max_steps = 3
    if max_steps < 1 and wall_hours <= 0:
        raise RuntimeError("set MAX_STEPS>=1 and/or WALL_HOURS>0; refusing an unbounded accidental launch")

    expected_world_size = _env_int("EXPECTED_WORLD_SIZE", 4)
    world_size = _env_int("WORLD_SIZE", 1)
    if expected_world_size > 0 and world_size != expected_world_size:
        raise RuntimeError(
            f"expected WORLD_SIZE={expected_world_size}, got {world_size}; use the four-GPU Accelerate config"
        )
    if not model_path.is_dir():
        raise FileNotFoundError(f"model checkpoint not found: {model_path}")

    frozen_data = validate_training_file(train_file)
    tokenizer = prepare_tokenizer(model_path)
    dataset = load_dataset("json", data_files=str(train_file), split="train")
    if len(dataset) != frozen_data["rows"]:
        raise RuntimeError("datasets loader row count differs from frozen-file validation")

    seed = _env_int("SEED", 20260718)
    learning_rate = _env_float("LEARNING_RATE", 5e-6)
    temperature = _env_float("TEMPERATURE", 1.0)
    beta = _env_float("BETA", 0.001)
    generation_batch_size = _env_int("GENERATION_BATCH_SIZE", 16)
    num_generations = _env_int("NUM_GENERATIONS", 8)
    grad_accum = _env_int("GRADIENT_ACCUMULATION_STEPS", 4)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=LORA_TARGET_REGEX,
    )
    config = GRPOConfig(
        output_dir=str(output_dir),
        model_init_kwargs={
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "local_files_only": True,
        },
        num_train_epochs=_env_float("NUM_EPOCHS", 50.0),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        generation_batch_size=generation_batch_size,
        num_generations=num_generations,
        max_completion_length=_env_int("MAX_COMPLETION_LENGTH", 8),
        temperature=temperature,
        top_p=_env_float("TOP_P", 0.95),
        top_k=_env_int("TOP_K", 50),
        chat_template_kwargs={"enable_thinking": False},
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        optim="adamw_torch_fused",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": GRADIENT_CHECKPOINTING_USE_REENTRANT
        },
        use_cache=False,
        disable_dropout=True,
        beta=beta,
        num_iterations=1,
        loss_type="dr_grpo",
        scale_rewards="none",
        mask_truncated_completions=True,
        ds3_gather_for_generation=True,
        use_vllm=False,
        remove_unused_columns=False,
        dataloader_drop_last=True,
        dataloader_num_workers=_env_int("DATALOADER_WORKERS", 2),
        ddp_find_unused_parameters=False,
        logging_steps=1,
        logging_first_step=True,
        include_num_input_tokens_seen=True,
        save_strategy="no" if smoke else "steps",
        save_steps=_env_int("SAVE_STEPS", 100),
        save_total_limit=1,
        save_only_model=False,
        eval_strategy="no",
        report_to="none",
        run_name=os.environ.get("RUN_NAME", "livegraph-grpo-v1"),
        seed=seed,
        data_seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    resume = _resume_value(output_dir)
    metrics_path = output_dir / "metrics.jsonl"
    callbacks: list[TrainerCallback] = [
        WallClockStopCallback(wall_hours),
        JsonlMetricsCallback(metrics_path, truncate=resume is None),
    ]

    if _is_rank_zero():
        initial_manifest = {
            "status": "initializing",
            "generator": GENERATOR_VERSION,
            "schema": SCHEMA_VERSION,
            "model": str(model_path),
            "model_config_sha256": _file_sha256(model_path / "config.json"),
            "train_data": frozen_data,
            "output_dir": str(output_dir),
            "world_size": world_size,
            "smoke": smoke,
            "resume_from_checkpoint": resume,
            "runtime_eos_token": tokenizer.eos_token,
            "runtime_eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "lora": {
                "r": 16,
                "alpha": 32,
                "target_regex": LORA_TARGET_REGEX,
                "expected_trainable_parameters": EXPECTED_LORA_R16_PARAMS,
            },
            "grpo": {
                "max_steps": max_steps,
                "wall_hours": wall_hours,
                "gradient_accumulation_steps": grad_accum,
                "generation_batch_size": generation_batch_size,
                "num_generations": num_generations,
                "temperature": temperature,
                "beta": beta,
                "loss_type": "dr_grpo",
                "scale_rewards": "none",
                "gradient_checkpointing": True,
                "gradient_checkpointing_use_reentrant": (
                    GRADIENT_CHECKPOINTING_USE_REENTRANT
                ),
            },
            "versions": {
                "python": os.sys.version.split()[0],
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "trl": trl.__version__,
                "peft": peft.__version__,
                "accelerate": accelerate.__version__,
                "deepspeed": deepspeed.__version__,
                "datasets": datasets.__version__,
            },
        }
        _atomic_json(output_dir / "run_manifest.initial.json", initial_manifest)

    trainer = GRPOTrainer(
        model=str(model_path),
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=exact_graph_reward,
        peft_config=lora_config,
        callbacks=callbacks,
    )
    checkpoint_kwargs = trainer.args.gradient_checkpointing_kwargs or {}
    if checkpoint_kwargs.get("use_reentrant") is not True:
        raise RuntimeError(
            "PEFT + DeepSpeed ZeRO-3 requires reentrant gradient checkpointing; "
            f"effective kwargs were {checkpoint_kwargs!r}"
        )
    parameter_summary = _parameter_summary(trainer.model)
    if parameter_summary["trainable_parameters"] != EXPECTED_LORA_R16_PARAMS:
        raise RuntimeError(
            "LoRA target mismatch: expected "
            f"{EXPECTED_LORA_R16_PARAMS} trainable parameters, got "
            f"{parameter_summary['trainable_parameters']}"
        )

    train_result = trainer.train(resume_from_checkpoint=resume)
    trainer.accelerator.wait_for_everyone()
    final_adapter = output_dir / "final_adapter"
    trainer.save_model(str(final_adapter))
    trainer.accelerator.wait_for_everyone()

    if trainer.accelerator.is_main_process:
        tokenizer.save_pretrained(final_adapter)
        diagnostics = _diagnostics(trainer.state.log_history)
        final_manifest = {
            "status": "complete",
            "generator": GENERATOR_VERSION,
            "schema": SCHEMA_VERSION,
            "model": str(model_path),
            "train_data": frozen_data,
            "output_dir": str(output_dir),
            "final_adapter": str(final_adapter),
            "world_size": world_size,
            "global_step": trainer.state.global_step,
            "epoch": trainer.state.epoch,
            "parameter_summary": parameter_summary,
            "train_metrics": train_result.metrics,
            "diagnostics": diagnostics,
            "max_cuda_memory_allocated_bytes_rank0": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
            ),
        }
        _atomic_json(output_dir / "run_manifest.final.json", final_manifest)
        _atomic_json(output_dir / "TRAIN_DONE.json", final_manifest)
        print(canonical_json(final_manifest))


if __name__ == "__main__":
    main()

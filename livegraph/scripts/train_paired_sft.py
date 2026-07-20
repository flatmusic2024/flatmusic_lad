#!/usr/bin/env python3
"""Matched full-parameter SFT runner for graph-vs-linear experiments.

Unlike the original runner, this script trains only on assistant completions,
audits truncation before allocating the model, and records all inputs/settings.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer


MODEL = os.environ.get("MODEL") or os.environ.get("LIVEGRAPH_MODEL")
DATA = Path(os.environ["DATA"])
OUT = Path(os.environ["OUT"])
REPRESENTATION = os.environ.get("REPRESENTATION", "unspecified")
SEED = int(os.environ.get("SEED", "17"))
EPOCHS = float(os.environ.get("EPOCHS", "5"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "4096"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-5"))
AUDIT_ONLY = os.environ.get("AUDIT_ONLY", "0") == "1"
SAVE_MODEL = os.environ.get("SAVE_MODEL", "1") == "1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_prompt_completion(example: dict) -> dict:
    messages = example["messages"]
    if len(messages) != 3 or messages[-1].get("role") != "assistant":
        raise ValueError("each row must contain system, user, assistant")
    return {
        "prompt": messages[:2],
        "completion": messages[2:],
        # Gemma4's default generation prompt inserts an empty thought channel
        # that is absent from completed turns. Enabling thinking makes the
        # prompt a strict prefix, which TRL completion masking requires.
        "chat_template_kwargs": {"enable_thinking": True},
        "item_id": example.get("item_id", ""),
        "label": example.get("label", messages[2].get("content")),
    }


def audit(tokenizer: AutoTokenizer, rows: list[dict]) -> dict:
    lengths = []
    prompt_lengths = []
    completion_lengths = []
    labels = Counter()
    ids = []
    for index, row in enumerate(rows):
        converted = as_prompt_completion(row)
        prompt_ids = tokenizer.apply_chat_template(
            converted["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=True
        )["input_ids"]
        full_ids = tokenizer.apply_chat_template(
            converted["prompt"] + converted["completion"], tokenize=True, enable_thinking=True
        )["input_ids"]
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"row {index}: prompt is not a prefix of prompt+completion")
        completion_length = len(full_ids) - len(prompt_ids)
        if completion_length <= 0:
            raise ValueError(f"row {index}: zero assistant tokens")
        if len(full_ids) > MAX_LENGTH:
            raise ValueError(
                f"row {index}: {len(full_ids)} tokens exceeds MAX_LENGTH={MAX_LENGTH}; refusing truncation"
            )
        lengths.append(len(full_ids))
        prompt_lengths.append(len(prompt_ids))
        completion_lengths.append(completion_length)
        labels[str(converted["label"])] += 1
        ids.append(str(converted["item_id"]))
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item_id in training data")

    def percentile(values: list[int], quantile: float) -> int:
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int(quantile * len(ordered)))]

    return {
        "n": len(rows),
        "unique_item_ids": len(set(ids)),
        "label_counts": dict(sorted(labels.items())),
        "full_tokens": {
            "min": min(lengths),
            "mean": round(sum(lengths) / len(lengths), 3),
            "p50": percentile(lengths, 0.50),
            "p95": percentile(lengths, 0.95),
            "max": max(lengths),
        },
        "prompt_tokens": {
            "min": min(prompt_lengths),
            "mean": round(sum(prompt_lengths) / len(prompt_lengths), 3),
            "max": max(prompt_lengths),
        },
        "completion_tokens": {
            "min": min(completion_lengths),
            "mean": round(sum(completion_lengths) / len(completion_lengths), 3),
            "max": max(completion_lengths),
        },
        "truncated_rows": 0,
    }


def main() -> None:
    if not MODEL:
        raise SystemExit("set MODEL (or LIVEGRAPH_MODEL) to a local Gemma 4 checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    audit_result = audit(tokenizer, raw_rows)
    if AUDIT_ONLY:
        print(json.dumps(audit_result, ensure_ascii=False, indent=2))
        return
    dataset = load_dataset("json", data_files=str(DATA), split="train")
    keep = {"messages", "item_id", "label"}
    remove = [column for column in dataset.column_names if column not in keep]
    if remove:
        dataset = dataset.remove_columns(remove)
    dataset = dataset.map(as_prompt_completion, remove_columns=dataset.column_names)

    config = SFTConfig(
        output_dir=str(OUT),
        model_init_kwargs={
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "local_files_only": True,
        },
        num_train_epochs=EPOCHS,
        max_steps=MAX_STEPS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        save_only_model=True,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=MAX_LENGTH,
        truncation_mode="keep_start",
        completion_only_loss=True,
        assistant_only_loss=False,
        packing=False,
        shuffle_dataset=True,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
        dataset_num_proc=1,
    )
    trainer = SFTTrainer(
        model=MODEL,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    train_started_utc = datetime.now(timezone.utc).isoformat()
    train_started_monotonic = time.monotonic()
    if trainer.accelerator.is_main_process:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "RUN_STARTED.json").write_text(
            json.dumps(
                {
                    "schema_version": "livegraph.paired_sft_started.v1",
                    "representation": REPRESENTATION,
                    "seed": SEED,
                    "train_started_utc": train_started_utc,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    result = trainer.train()
    train_ended_utc = datetime.now(timezone.utc).isoformat()
    train_wall_seconds = time.monotonic() - train_started_monotonic
    if SAVE_MODEL:
        trainer.save_model(str(OUT))

    if trainer.accelerator.is_main_process:
        # Gemma4 is multimodal in its config; vLLM needs this small processor file
        # even for text-only inference from a fine-tuned checkpoint.
        processor_config = Path(MODEL) / "processor_config.json"
        if SAVE_MODEL and processor_config.exists():
            shutil.copy2(processor_config, OUT / processor_config.name)
        manifest = {
            "schema_version": "livegraph.paired_sft_run.v1",
            "model": MODEL,
            "model_config_sha256": file_sha256(Path(MODEL) / "config.json"),
            "data": str(DATA),
            "data_sha256": file_sha256(DATA),
            "output": str(OUT),
            "representation": REPRESENTATION,
            "seed": SEED,
            "epochs": EPOCHS,
            "max_steps": MAX_STEPS,
            "max_length": MAX_LENGTH,
            "learning_rate": LEARNING_RATE,
            "global_batch_size": 32,
            "loss_scope": "completion_only",
            "model_saved": SAVE_MODEL,
            "audit": audit_result,
            "train_metrics": result.metrics,
            "train_started_utc": train_started_utc,
            "train_ended_utc": train_ended_utc,
            "train_wall_seconds_observed": train_wall_seconds,
            "runner_sha256": file_sha256(Path(__file__)),
            "torch_version": torch.__version__,
        }
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "RUN_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("TRAIN COMPLETE", json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

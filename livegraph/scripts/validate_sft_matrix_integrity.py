#!/usr/bin/env python3
"""Fail-closed integrity validator for the six-run matched SFT matrix.

The default mode is useful while the matrix is still running: it validates all
available evidence, reports missing/in-progress arms, and exits successfully if
no integrity failure has been observed.  ``--require-complete`` additionally
requires all six arms and all three graph/linear pair checks to pass.

Large model tensors are never materialized.  Checkpoint validation reads the
small JSON index and the SafeTensors headers only, one shard at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import struct
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL_VALUE = os.environ.get("LIVEGRAPH_MODEL")
DEFAULT_MODEL = Path(_DEFAULT_MODEL_VALUE) if _DEFAULT_MODEL_VALUE else None

RUN_SPECS = tuple(
    (representation, seed)
    for seed in (11, 23, 37)
    for representation in ("typed_graph", "linear_trace")
)

EXPECTED = {
    "manifest_sha256": "dcd4ed81e7591ecfec8672bb80f725626aa0e8a4e25db87d3d659e90194bbcc2",
    "model_config_sha256": "e967dd38bc5cfd38bd09a995a7bf4a754075df2b46aba68f7fbb5a791e6d8dd1",
    "runner_sha256": "e92dd8637bfec10faccb40dc78e0cdd40de3d4a37bde74e092f3ed38385ad3c2",
    "deepspeed_sha256": "0beb2a7e0cf366f9944a51fb85b409e56051819571f6439b5a13233707bd00c7",
    "controller_sha256": "de980b539107067fb1da50036b8e5c76e8c71d4631bc7902a89b6bfa92c316e7",
    "data_sha256": {
        "typed_graph": "fcf057fe3ae0df7342c617d5d097fa1c3e598bb4f6d5608e21db4fe2d13bc850",
        "linear_trace": "d5bdea5629c84bbd7fec51f5969e06612b27b817bc302a15045fe7a46e2eb792",
    },
    "output_index_sha256": "7c557ebb7d5f39d721db815a66f3eebb3658cdfa009d42aa43d700e522a278b5",
    "output_config_sha256": "c431cf217107fa66fb3d668acde59711cfab91759059460ea026fada4be1e0fb",
    "output_tokenizer_sha256": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "output_chat_template_sha256": "36e3a42e5cf14cd0020e72d92e1fdd9970f59b82170e421f0cbe1bb42bead3f0",
    "tensor_count": 1188,
    "tensor_elements": 31_273_088_876,
    "tensor_data_bytes": 62_546_177_752,
    "shard_sizes": {
        "model-00001-of-00002.safetensors": 49_923_154_850,
        "model-00002-of-00002.safetensors": 12_623_183_414,
    },
}

EXPECTED_AUDIT = {
    "n": 480,
    "unique_item_ids": 480,
    "label_counts": {"FALSE": 240, "TRUE": 240},
    "full_tokens": {"min": 1143, "mean": 1992.198, "p50": 2052, "p95": 2812, "max": 2859},
    "prompt_tokens": {"min": 1140, "mean": 1989.198, "max": 2856},
    "completion_tokens": {"min": 3, "mean": 3.0, "max": 3},
    "truncated_rows": 0,
}

REQUIRED_OUTPUT_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "training_args.bin",
    "processor_config.json",
    "RUN_MANIFEST.json",
)

STEP_RE = re.compile(
    r"\{'loss':\s*'([^']+)',\s*'grad_norm':\s*'([^']+)',\s*"
    r"'learning_rate':\s*'([^']+)',\s*'entropy':\s*'([^']+)',\s*"
    r"'num_tokens':\s*'([^']+)',\s*'mean_token_accuracy':\s*'([^']+)',\s*"
    r"'epoch':\s*'([^']+)'\}"
)

FAILURE_PATTERNS = {
    "out_of_memory": re.compile(r"(?:CUDA\s+)?out of memory|\bOOM\b", re.IGNORECASE),
    "traceback": re.compile(r"Traceback \(most recent call last\)"),
    "distributed_failure": re.compile(r"ChildFailedError|DistBackendError|NCCL[^\n]*error", re.IGNORECASE),
    "forced_termination": re.compile(r"\b(?:SIGTERM|SIGKILL|Killed)\b"),
    "resume_or_restart": re.compile(r"resume_from_checkpoint|resum(?:e|ed|ing) from checkpoint|restarting", re.IGNORECASE),
    "nonfinite_text": re.compile(r"(?<![A-Za-z0-9_])(?:nan|[+-]?inf(?:inity)?)(?![A-Za-z0-9_])", re.IGNORECASE),
}


class ValidationError(ValueError):
    """Raised for a malformed artifact rather than an incomplete arm."""


@dataclass(frozen=True)
class TensorSchema:
    schema: dict[str, tuple[str, tuple[int, ...]]]
    weight_map: dict[str, str]
    tensor_data_bytes: int
    tensor_elements: int
    shard_sizes: dict[str, int]
    metadata: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot parse JSON {path}: {exc}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValidationError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValidationError(f"{path}:{line_number}: row is not an object")
                rows.append(row)
    except OSError as exc:
        raise ValidationError(f"cannot read {path}: {exc}") from exc
    return rows


def finite_number(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"{context}: boolean is not a numeric metric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{context}: not numeric: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValidationError(f"{context}: non-finite value: {value!r}")
    return parsed


def parse_utc(value: Any, context: str) -> datetime:
    if not isinstance(value, str):
        raise ValidationError(f"{context}: timestamp is not a string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{context}: invalid ISO-8601 timestamp {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{context}: timestamp has no timezone")
    return parsed.astimezone(timezone.utc)


def run_name(representation: str, seed: int) -> str:
    return f"{representation}_seed{seed}"


def data_path(root: Path, representation: str) -> Path:
    return root / "data" / f"sft_{representation}.jsonl"


def extract_input_ids(encoded: Any, context: str) -> list[int]:
    if isinstance(encoded, dict):
        encoded = encoded.get("input_ids")
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if encoded is None:
        raise ValidationError(f"{context}: tokenizer returned no input_ids")
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValidationError(f"{context}: unexpected tokenizer batch")
        encoded = encoded[0]
    if not isinstance(encoded, list) or not all(isinstance(item, int) for item in encoded):
        raise ValidationError(f"{context}: malformed input_ids")
    return encoded


def runner_percentile(values: list[int], quantile: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(quantile * len(ordered)))]


def summarized_lengths(full: list[int], prompt: list[int], completion: list[int]) -> dict[str, Any]:
    return {
        "n": len(full),
        "full_tokens": {
            "min": min(full),
            "mean": round(sum(full) / len(full), 3),
            "p50": runner_percentile(full, 0.50),
            "p95": runner_percentile(full, 0.95),
            "max": max(full),
        },
        "prompt_tokens": {
            "min": min(prompt),
            "mean": round(sum(prompt) / len(prompt), 3),
            "max": max(prompt),
        },
        "completion_tokens": {
            "min": min(completion),
            "mean": round(sum(completion) / len(completion), 3),
            "max": max(completion),
        },
    }


def validate_dataset_pair(
    root: Path,
    model: Path,
    *,
    tokenizer: Any | None = None,
    expected_rows: int = 480,
    enforce_frozen_hashes: bool = True,
) -> dict[str, Any]:
    """Validate semantic pairing and reproduce the runner's token audit."""

    graph_path = data_path(root, "typed_graph")
    linear_path = data_path(root, "linear_trace")
    semantic_path = root / "data" / "semantic_train.jsonl"
    for path in (graph_path, linear_path, semantic_path):
        if not path.is_file():
            raise ValidationError(f"missing dataset file: {path}")

    hashes = {
        "typed_graph": sha256_file(graph_path),
        "linear_trace": sha256_file(linear_path),
        "semantic_train": sha256_file(semantic_path),
    }
    if enforce_frozen_hashes:
        for representation in ("typed_graph", "linear_trace"):
            if hashes[representation] != EXPECTED["data_sha256"][representation]:
                raise ValidationError(
                    f"{representation} data SHA changed: {hashes[representation]}"
                )

    graph_rows = read_jsonl(graph_path)
    linear_rows = read_jsonl(linear_path)
    semantic_rows = read_jsonl(semantic_path)
    if len(graph_rows) != expected_rows or len(linear_rows) != expected_rows:
        raise ValidationError(
            f"expected {expected_rows} rows per representation; got "
            f"graph={len(graph_rows)}, linear={len(linear_rows)}"
        )
    if len(semantic_rows) != expected_rows:
        raise ValidationError(f"expected {expected_rows} semantic rows; got {len(semantic_rows)}")
    semantic_by_id = {str(row.get("record_id")): row for row in semantic_rows}
    if len(semantic_by_id) != expected_rows or "None" in semantic_by_id:
        raise ValidationError("semantic_train record IDs are missing or duplicated")

    seen: dict[str, set[str]] = {"typed_graph": set(), "linear_trace": set()}
    labels: Counter[str] = Counter()
    pad_counts: dict[str, list[int]] = {"typed_graph": [], "linear_trace": []}
    stored_lengths: dict[str, list[int]] = {"typed_graph": [], "linear_trace": []}

    for index, (graph, linear) in enumerate(zip(graph_rows, linear_rows)):
        pair = {"typed_graph": graph, "linear_trace": linear}
        base_ids: list[str] = []
        for representation, row in pair.items():
            item_id = str(row.get("item_id", ""))
            expected_suffix = f"::{representation}"
            if not item_id.endswith(expected_suffix):
                raise ValidationError(f"row {index} {representation}: malformed item_id {item_id!r}")
            if item_id in seen[representation]:
                raise ValidationError(f"row {index} {representation}: duplicate item_id {item_id}")
            seen[representation].add(item_id)
            base_id = item_id[: -len(expected_suffix)]
            base_ids.append(base_id)
            if row.get("representation") != representation:
                raise ValidationError(f"row {index}: representation field mismatch")
            provenance = row.get("provenance")
            if not isinstance(provenance, dict):
                raise ValidationError(f"row {index} {representation}: missing provenance")
            if provenance.get("base_record_id") != base_id or provenance.get("semantic_record_id") != base_id:
                raise ValidationError(f"row {index} {representation}: provenance ID mismatch")
            if provenance.get("representation") != representation:
                raise ValidationError(f"row {index} {representation}: provenance representation mismatch")
            semantic = semantic_by_id.get(base_id)
            if semantic is None:
                raise ValidationError(f"row {index}: no semantic record for {base_id}")
            for field in ("label", "semantic_sha256", "record_seed"):
                if row.get(field) != semantic.get(field):
                    raise ValidationError(f"row {index} {representation}: semantic {field} mismatch")
            if provenance.get("depth") != semantic.get("depth"):
                raise ValidationError(f"row {index} {representation}: semantic depth mismatch")

            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                raise ValidationError(f"row {index} {representation}: expected exactly three messages")
            if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
                raise ValidationError(f"row {index} {representation}: message role sequence mismatch")
            label = str(row.get("label"))
            if label not in {"TRUE", "FALSE"} or messages[2].get("content") != label:
                raise ValidationError(f"row {index} {representation}: assistant completion/label mismatch")
            stored = row.get("model_token_count")
            if not isinstance(stored, int) or stored <= 0:
                raise ValidationError(f"row {index} {representation}: invalid model_token_count")
            stored_lengths[representation].append(stored)
            pad_counts[representation].append(
                len(re.findall(r"(?<![A-Za-z0-9_])PAD(?![A-Za-z0-9_])", str(messages[1].get("content", ""))))
            )
        if base_ids[0] != base_ids[1]:
            raise ValidationError(f"row {index}: graph/linear base IDs differ")
        for field in ("label", "semantic_sha256", "record_seed"):
            if graph.get(field) != linear.get(field):
                raise ValidationError(f"row {index}: graph/linear {field} mismatch")
        if graph["messages"][0] != linear["messages"][0] or graph["messages"][2] != linear["messages"][2]:
            raise ValidationError(f"row {index}: system or assistant messages differ")
        labels[str(graph["label"])] += 1

    if labels != Counter({"TRUE": expected_rows // 2, "FALSE": expected_rows // 2}):
        raise ValidationError(f"label balance mismatch: {dict(labels)}")

    graph_pad = pad_counts["typed_graph"]
    linear_pad = pad_counts["linear_trace"]
    pad_summary = {
        "typed_graph": {
            "rows_with_suffix": sum(value > 0 for value in graph_pad),
            "min": min(graph_pad),
            "mean": sum(graph_pad) / len(graph_pad),
            "median": statistics.median(graph_pad),
            "max": max(graph_pad),
            "total": sum(graph_pad),
        },
        "linear_trace": {
            "rows_with_suffix": sum(value > 0 for value in linear_pad),
            "min": min(linear_pad),
            "mean": sum(linear_pad) / len(linear_pad),
            "median": statistics.median(linear_pad),
            "max": max(linear_pad),
            "total": sum(linear_pad),
        },
    }
    if enforce_frozen_hashes and (
        pad_summary["typed_graph"]
        != {"rows_with_suffix": 480, "min": 148, "mean": 274.0, "median": 274, "max": 400, "total": 131520}
        or pad_summary["linear_trace"]
        != {"rows_with_suffix": 0, "min": 0, "mean": 0.0, "median": 0, "max": 0, "total": 0}
    ):
        raise ValidationError(f"ordinary-PAD intervention differs from frozen audit: {pad_summary}")

    token_report: dict[str, Any]
    if tokenizer is None:
        token_report = {"status": "not_run"}
    else:
        actual: dict[str, dict[str, list[Any]]] = {
            representation: {"full": [], "prompt": [], "completion": [], "completion_ids": []}
            for representation in ("typed_graph", "linear_trace")
        }
        for representation, rows in (("typed_graph", graph_rows), ("linear_trace", linear_rows)):
            for index, row in enumerate(rows):
                prompt_messages = row["messages"][:2]
                full_messages = row["messages"]
                prompt_ids = extract_input_ids(
                    tokenizer.apply_chat_template(
                        prompt_messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    ),
                    f"{representation} row {index} prompt",
                )
                full_ids = extract_input_ids(
                    tokenizer.apply_chat_template(
                        full_messages, tokenize=True, enable_thinking=True
                    ),
                    f"{representation} row {index} full",
                )
                if full_ids[: len(prompt_ids)] != prompt_ids:
                    raise ValidationError(f"{representation} row {index}: prompt is not full-sequence prefix")
                completion_ids = full_ids[len(prompt_ids) :]
                expected_completion = [22369, 106, 107] if row["label"] == "TRUE" else [25874, 106, 107]
                if completion_ids != expected_completion:
                    raise ValidationError(
                        f"{representation} row {index}: completion token IDs {completion_ids} "
                        f"!= {expected_completion}"
                    )
                if len(full_ids) > 4096:
                    raise ValidationError(f"{representation} row {index}: sequence exceeds 4096 tokens")
                actual[representation]["full"].append(len(full_ids))
                actual[representation]["prompt"].append(len(prompt_ids))
                actual[representation]["completion"].append(len(completion_ids))
                actual[representation]["completion_ids"].append(completion_ids)

        pair_length_mismatches = sum(
            graph_length != linear_length
            for graph_length, linear_length in zip(
                actual["typed_graph"]["full"], actual["linear_trace"]["full"]
            )
        )
        if pair_length_mismatches:
            raise ValidationError(f"{pair_length_mismatches} graph/linear actual token-length mismatches")
        discrepancy_values: dict[str, list[int]] = {}
        for representation in ("typed_graph", "linear_trace"):
            discrepancy_values[representation] = [
                actual_length - stored_length
                for actual_length, stored_length in zip(
                    actual[representation]["full"], stored_lengths[representation]
                )
            ]
            if set(discrepancy_values[representation]) != {2}:
                raise ValidationError(
                    f"{representation}: actual-minus-stored token discrepancy is not uniformly +2"
                )
            summary = summarized_lengths(
                actual[representation]["full"],
                actual[representation]["prompt"],
                actual[representation]["completion"],
            )
            expected_summary = {"n": expected_rows, **{key: EXPECTED_AUDIT[key] for key in ("full_tokens", "prompt_tokens", "completion_tokens")}}
            if enforce_frozen_hashes and summary != expected_summary:
                raise ValidationError(f"{representation}: actual tokenizer audit changed: {summary}")

        token_report = {
            "status": "pass",
            "tokenizer_model": str(model),
            "typed_graph": summarized_lengths(
                actual["typed_graph"]["full"],
                actual["typed_graph"]["prompt"],
                actual["typed_graph"]["completion"],
            ),
            "linear_trace": summarized_lengths(
                actual["linear_trace"]["full"],
                actual["linear_trace"]["prompt"],
                actual["linear_trace"]["completion"],
            ),
            "pair_length_mismatches": pair_length_mismatches,
            "completion_token_ids": {"TRUE": [22369, 106, 107], "FALSE": [25874, 106, 107]},
            "actual_minus_stored": {
                representation: {
                    "unique_values": sorted(set(values)),
                    "total": sum(values),
                }
                for representation, values in discrepancy_values.items()
            },
            "max_length": 4096,
            "truncated_rows": 0,
        }

    return {
        "status": "pass",
        "rows_per_representation": expected_rows,
        "semantic_rows": len(semantic_rows),
        "unique_item_ids": {key: len(value) for key, value in seen.items()},
        "label_counts": dict(sorted(labels.items())),
        "hashes": hashes,
        "semantic_pair_mismatches": 0,
        "ordinary_pad_intervention": pad_summary,
        "token_audit": token_report,
    }


def read_safetensors_header(path: Path) -> dict[str, Any]:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValidationError(f"{path}: truncated SafeTensors prefix")
            header_size = struct.unpack("<Q", prefix)[0]
            if header_size <= 1 or header_size > min(file_size - 8, 128 * 1024 * 1024):
                raise ValidationError(f"{path}: implausible SafeTensors header size {header_size}")
            raw_header = handle.read(header_size)
            if len(raw_header) != header_size:
                raise ValidationError(f"{path}: truncated SafeTensors header")
        header = json.loads(raw_header)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValidationError(f"{path}: cannot read SafeTensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValidationError(f"{path}: SafeTensors header is not an object")
    return header


def read_tensor_schema(checkpoint: Path) -> TensorSchema:
    index_path = checkpoint / "model.safetensors.index.json"
    index = load_json(index_path)
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ValidationError(f"{index_path}: missing weight_map")
    weight_map = index["weight_map"]
    if not weight_map or not all(isinstance(key, str) and isinstance(value, str) for key, value in weight_map.items()):
        raise ValidationError(f"{index_path}: malformed weight_map")
    shard_names = sorted(set(weight_map.values()))
    schema: dict[str, tuple[str, tuple[int, ...]]] = {}
    tensor_data_bytes = 0
    tensor_elements = 0
    shard_sizes: dict[str, int] = {}
    shard_keys: dict[str, set[str]] = {}

    for shard_name in shard_names:
        if Path(shard_name).name != shard_name or not shard_name.endswith(".safetensors"):
            raise ValidationError(f"{index_path}: unsafe or malformed shard name {shard_name!r}")
        shard_path = checkpoint / shard_name
        if not shard_path.is_file():
            raise ValidationError(f"missing weight shard: {shard_path}")
        shard_sizes[shard_name] = shard_path.stat().st_size
        header = read_safetensors_header(shard_path)
        intervals: list[tuple[int, int, str]] = []
        shard_keys[shard_name] = set()
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(entry, dict):
                raise ValidationError(f"{shard_path}: tensor {key} entry is not an object")
            dtype = entry.get("dtype")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if not isinstance(dtype, str) or not isinstance(shape, list) or not all(
                isinstance(value, int) and value >= 0 for value in shape
            ):
                raise ValidationError(f"{shard_path}: malformed dtype/shape for {key}")
            if not isinstance(offsets, list) or len(offsets) != 2 or not all(
                isinstance(value, int) and value >= 0 for value in offsets
            ) or offsets[1] < offsets[0]:
                raise ValidationError(f"{shard_path}: malformed offsets for {key}")
            if key in schema:
                raise ValidationError(f"duplicate tensor key across shards: {key}")
            schema[key] = (dtype, tuple(shape))
            shard_keys[shard_name].add(key)
            tensor_elements += math.prod(shape)
            tensor_data_bytes += offsets[1] - offsets[0]
            intervals.append((offsets[0], offsets[1], key))
        intervals.sort()
        cursor = 0
        for start, end, key in intervals:
            if start != cursor:
                raise ValidationError(
                    f"{shard_path}: non-contiguous/overlapping tensor data before {key}: {cursor} -> {start}"
                )
            cursor = end
        with shard_path.open("rb") as handle:
            header_bytes = struct.unpack("<Q", handle.read(8))[0]
        if 8 + header_bytes + cursor != shard_sizes[shard_name]:
            raise ValidationError(
                f"{shard_path}: indexed tensor bytes do not cover file exactly"
            )

    if set(schema) != set(weight_map):
        missing = sorted(set(weight_map) - set(schema))[:5]
        extra = sorted(set(schema) - set(weight_map))[:5]
        raise ValidationError(f"index/header key mismatch; missing={missing}, extra={extra}")
    for key, shard_name in weight_map.items():
        if key not in shard_keys[shard_name]:
            raise ValidationError(f"index maps {key} to wrong shard {shard_name}")

    metadata = index.get("metadata") if isinstance(index.get("metadata"), dict) else {}
    return TensorSchema(
        schema=schema,
        weight_map=dict(weight_map),
        tensor_data_bytes=tensor_data_bytes,
        tensor_elements=tensor_elements,
        shard_sizes=shard_sizes,
        metadata=metadata,
    )


def validate_checkpoint(
    checkpoint: Path,
    base_schema: TensorSchema,
    *,
    enforce_frozen_constants: bool = True,
) -> dict[str, Any]:
    missing = [name for name in REQUIRED_OUTPUT_FILES if not (checkpoint / name).is_file()]
    if missing:
        raise ValidationError(f"{checkpoint}: missing output files: {missing}")
    schema = read_tensor_schema(checkpoint)
    if schema.schema != base_schema.schema:
        base_keys, output_keys = set(base_schema.schema), set(schema.schema)
        missing_keys = sorted(base_keys - output_keys)[:5]
        extra_keys = sorted(output_keys - base_keys)[:5]
        changed = sorted(
            key for key in base_keys & output_keys if base_schema.schema[key] != schema.schema[key]
        )[:5]
        raise ValidationError(
            f"{checkpoint}: tensor schema differs from base; missing={missing_keys}, "
            f"extra={extra_keys}, changed={changed}"
        )
    if any(dtype != "BF16" for dtype, _shape in schema.schema.values()):
        raise ValidationError(f"{checkpoint}: not every stored tensor is BF16")

    file_hashes = {
        "model.safetensors.index.json": sha256_file(checkpoint / "model.safetensors.index.json"),
        "config.json": sha256_file(checkpoint / "config.json"),
        "tokenizer.json": sha256_file(checkpoint / "tokenizer.json"),
        "chat_template.jinja": sha256_file(checkpoint / "chat_template.jinja"),
    }
    if enforce_frozen_constants:
        expected_hashes = {
            "model.safetensors.index.json": EXPECTED["output_index_sha256"],
            "config.json": EXPECTED["output_config_sha256"],
            "tokenizer.json": EXPECTED["output_tokenizer_sha256"],
            "chat_template.jinja": EXPECTED["output_chat_template_sha256"],
        }
        if file_hashes != expected_hashes:
            raise ValidationError(f"{checkpoint}: frozen output metadata hash mismatch: {file_hashes}")
        if len(schema.schema) != EXPECTED["tensor_count"]:
            raise ValidationError(f"{checkpoint}: tensor count {len(schema.schema)} != 1188")
        if schema.tensor_elements != EXPECTED["tensor_elements"]:
            raise ValidationError(f"{checkpoint}: stored element count changed")
        if schema.tensor_data_bytes != EXPECTED["tensor_data_bytes"]:
            raise ValidationError(f"{checkpoint}: tensor-data byte count changed")
        if schema.shard_sizes != EXPECTED["shard_sizes"]:
            raise ValidationError(f"{checkpoint}: shard sizes changed: {schema.shard_sizes}")
        if schema.metadata.get("total_size") != EXPECTED["tensor_data_bytes"]:
            raise ValidationError(f"{checkpoint}: index total_size changed")

    return {
        "status": "pass",
        "tensor_count": len(schema.schema),
        "all_dtype": "BF16",
        "tensor_elements": schema.tensor_elements,
        "tensor_data_bytes": schema.tensor_data_bytes,
        "shard_sizes": schema.shard_sizes,
        "required_files_present": list(REQUIRED_OUTPUT_FILES),
        "file_hashes": file_hashes,
        "index_metadata_total_size": schema.metadata.get("total_size"),
        "index_metadata_total_parameters": schema.metadata.get("total_parameters"),
        "metadata_total_parameters_usable": False,
        "validation_scope": "index and SafeTensors headers only; tensor payload bytes were not loaded or hashed",
    }


def validate_training_args(path: Path, seed: int) -> dict[str, Any]:
    try:
        import torch

        args = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # dependency and trusted-pickle errors must fail closed
        raise ValidationError(f"cannot load trusted local training_args {path}: {exc}") from exc

    expected = {
        "completion_only_loss": True,
        "assistant_only_loss": False,
        "packing": False,
        "max_length": 4096,
        "gradient_accumulation_steps": 8,
        "per_device_train_batch_size": 1,
        "num_train_epochs": 8.0,
        "seed": seed,
        "data_seed": seed,
        "bf16": True,
        "tf32": True,
        "save_only_model": True,
        "learning_rate": 1e-5,
        "warmup_ratio": 0.03,
    }
    observed = {key: getattr(args, key, None) for key in expected}
    for key, value in expected.items():
        if observed[key] != value:
            raise ValidationError(f"{path}: training argument {key}={observed[key]!r}, expected {value!r}")
    enum_values = {
        "save_strategy": getattr(getattr(args, "save_strategy", None), "value", getattr(args, "save_strategy", None)),
        "lr_scheduler_type": getattr(getattr(args, "lr_scheduler_type", None), "value", getattr(args, "lr_scheduler_type", None)),
    }
    if enum_values != {"save_strategy": "no", "lr_scheduler_type": "cosine"}:
        raise ValidationError(f"{path}: saved strategy settings changed: {enum_values}")
    return {
        "status": "pass",
        **observed,
        **enum_values,
        "training_args_sha256": sha256_file(path),
    }


def parse_training_log(path: Path, *, require_complete: bool) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ValidationError(f"cannot read log {path}: {exc}") from exc
    failures = sorted(name for name, pattern in FAILURE_PATTERNS.items() if pattern.search(text))
    if failures:
        raise ValidationError(f"{path}: failure/restart markers found: {failures}")

    steps = []
    for match in STEP_RE.finditer(text):
        values = [finite_number(value, f"{path} step metric") for value in match.groups()]
        steps.append(
            {
                key: value
                for key, value in zip(
                    ("loss", "grad_norm", "learning_rate", "entropy", "num_tokens", "mean_token_accuracy", "epoch"),
                    values,
                )
            }
        )
    if len(steps) > 120:
        raise ValidationError(f"{path}: {len(steps)} step records imply duplicate/restarted logging")
    complete_count = text.count("TRAIN COMPLETE ")
    if complete_count > 1:
        raise ValidationError(f"{path}: multiple TRAIN COMPLETE records")
    if require_complete and len(steps) != 120:
        raise ValidationError(f"{path}: expected 120 step records, found {len(steps)}")
    if require_complete and complete_count != 1:
        raise ValidationError(f"{path}: expected one TRAIN COMPLETE record, found {complete_count}")
    if steps:
        epochs = [step["epoch"] for step in steps]
        tokens = [step["num_tokens"] for step in steps]
        if any(right <= left for left, right in zip(epochs, epochs[1:])):
            raise ValidationError(f"{path}: epoch sequence is not strictly increasing")
        if any(right <= left for left, right in zip(tokens, tokens[1:])):
            raise ValidationError(f"{path}: cumulative token sequence is not strictly increasing")
        if require_complete and (steps[-1]["epoch"] != 8.0 or steps[-1]["num_tokens"] != 7.65e6):
            raise ValidationError(
                f"{path}: terminal epoch/tokens changed: {steps[-1]['epoch']}, {steps[-1]['num_tokens']}"
            )
    terminal_manifest = None
    if complete_count == 1:
        terminal_text = text.split("TRAIN COMPLETE ", 1)[1].splitlines()[0]
        try:
            terminal_manifest = json.loads(terminal_text)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"{path}: malformed TRAIN COMPLETE JSON: {exc}") from exc

    return {
        "status": "pass" if require_complete else "partial_pass",
        "sha256": sha256_file(path),
        "step_count": len(steps),
        "train_complete_count": complete_count,
        "failure_markers": [],
        "all_metrics_finite": True,
        "last_step": steps[-1] if steps else None,
        "learning_rate_sequence": [step["learning_rate"] for step in steps],
        "epoch_sequence": [step["epoch"] for step in steps],
        "cumulative_token_sequence": [step["num_tokens"] for step in steps],
        "terminal_manifest": terminal_manifest,
    }


def validate_manifest(
    root: Path,
    model: Path,
    representation: str,
    seed: int,
    manifest_path: Path,
    *,
    paper_snapshot: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    manifest = load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ValidationError(f"{manifest_path}: manifest is not an object")
    expected_fields = {
        "schema_version": "livegraph.paired_sft_run.v1",
        "model": str(model),
        "model_config_sha256": EXPECTED["model_config_sha256"],
        "data": str(data_path(root, representation)),
        "data_sha256": EXPECTED["data_sha256"][representation],
        "output": str(root / "checkpoints" / run_name(representation, seed)),
        "representation": representation,
        "seed": seed,
        "epochs": 8.0,
        "max_steps": -1,
        "max_length": 4096,
        "learning_rate": 1e-5,
        "global_batch_size": 32,
        "loss_scope": "completion_only",
        "model_saved": True,
        "torch_version": "2.11.0+cu130",
    }
    for field, expected_value in expected_fields.items():
        if manifest.get(field) != expected_value:
            raise ValidationError(
                f"{manifest_path}: {field}={manifest.get(field)!r}, expected {expected_value!r}"
            )
    if manifest.get("audit") != EXPECTED_AUDIT:
        raise ValidationError(f"{manifest_path}: runner token audit differs from frozen expectation")
    metrics = manifest.get("train_metrics")
    if not isinstance(metrics, dict):
        raise ValidationError(f"{manifest_path}: missing train_metrics")
    for field in ("train_runtime", "train_samples_per_second", "train_steps_per_second", "total_flos"):
        if finite_number(metrics.get(field), f"{manifest_path} {field}") <= 0:
            raise ValidationError(f"{manifest_path}: {field} is not positive")
    finite_number(metrics.get("train_loss"), f"{manifest_path} train_loss")
    if finite_number(metrics.get("epoch"), f"{manifest_path} epoch") != 8.0:
        raise ValidationError(f"{manifest_path}: final epoch is not 8")

    warnings: list[str] = []
    if paper_snapshot and seed == 11:
        timestamp_fields = (
            "train_started_utc",
            "train_ended_utc",
            "train_wall_seconds_observed",
            "runner_sha256",
        )
        present = [field for field in timestamp_fields if field in manifest]
        if present:
            raise ValidationError(f"{manifest_path}: partial/unexpected seed-11 timestamp fields: {present}")
        warnings.append(
            "seed 11 predates timestamped runner manifests; exact executed runner SHA and internal start/end are unavailable"
        )
    else:
        start = parse_utc(manifest.get("train_started_utc"), f"{manifest_path} start")
        end = parse_utc(manifest.get("train_ended_utc"), f"{manifest_path} end")
        if end <= start:
            raise ValidationError(f"{manifest_path}: end time does not follow start time")
        wall = finite_number(manifest.get("train_wall_seconds_observed"), f"{manifest_path} wall")
        if wall <= 0 or abs((end - start).total_seconds() - wall) > 2.0:
            raise ValidationError(f"{manifest_path}: observed wall time disagrees with UTC interval")
        if paper_snapshot and manifest.get("runner_sha256") != EXPECTED["runner_sha256"]:
            raise ValidationError(f"{manifest_path}: timestamped runner SHA mismatch")
        started_path = manifest_path.parent / "RUN_STARTED.json"
        started = load_json(started_path)
        expected_started = {
            "schema_version": "livegraph.paired_sft_started.v1",
            "representation": representation,
            "seed": seed,
            "train_started_utc": manifest["train_started_utc"],
        }
        if started != expected_started:
            raise ValidationError(f"{started_path}: does not match final manifest")
        runner_path = root / "scripts" / "train_paired_sft.py"
        if sha256_file(runner_path) != manifest["runner_sha256"]:
            raise ValidationError(f"{manifest_path}: current runner no longer matches recorded runner")
        runner_mtime = datetime.fromtimestamp(runner_path.stat().st_mtime, timezone.utc)
        if runner_mtime > start:
            raise ValidationError(f"{manifest_path}: runner mtime is after recorded training start")

    return {
        "status": "pass",
        "sha256": sha256_file(manifest_path),
        "train_runtime": metrics["train_runtime"],
        "train_loss": metrics["train_loss"],
        "total_flos": metrics["total_flos"],
        "timestamps_recorded": not (paper_snapshot and seed == 11),
        "runner_sha256_recorded": manifest.get("runner_sha256"),
        "payload": manifest,
    }, warnings


def classify_incomplete(checkpoint: Path, log_path: Path) -> str:
    if (checkpoint / "RUN_STARTED.json").is_file() or log_path.is_file():
        return "in_progress"
    return "not_started"


def validate_global_files(
    root: Path, model: Path, *, paper_snapshot: bool = False
) -> list[dict[str, Any]]:
    specs = (
        ("benchmark_manifest", root / "manifest.json", EXPECTED["manifest_sha256"]),
        ("model_config", model / "config.json", EXPECTED["model_config_sha256"]),
        ("timestamped_runner", root / "scripts" / "train_paired_sft.py", EXPECTED["runner_sha256"]),
        ("deepspeed_config", root / "configs" / "ds_zero3_4gpu.yaml", EXPECTED["deepspeed_sha256"]),
        ("matrix_controller", root / "scripts" / "run_paired_sft_matrix.sh", EXPECTED["controller_sha256"]),
    )
    results = []
    for name, path, expected_hash in specs:
        if not path.is_file():
            results.append({"name": name, "status": "fail", "path": str(path), "error": "missing"})
            continue
        observed = sha256_file(path)
        enforce_hash = paper_snapshot or name in {"model_config", "deepspeed_config"}
        results.append(
            {
                "name": name,
                "status": "pass" if not enforce_hash or observed == expected_hash else "fail",
                "path": str(path),
                "sha256": observed,
                "expected_sha256": expected_hash if enforce_hash else None,
                "hash_policy": "paper_snapshot" if enforce_hash else "record_only",
            }
        )
    return results


def compact_log(log_report: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in log_report.items() if not key.endswith("_sequence") and key != "terminal_manifest"}


def build_report(
    root: Path,
    model: Path,
    *,
    require_complete: bool,
    tokenizer: Any,
    paper_snapshot: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    global_checks = validate_global_files(root, model, paper_snapshot=paper_snapshot)
    errors.extend(
        f"global {check['name']}: hash/missing-file validation failed"
        for check in global_checks
        if check["status"] == "fail"
    )

    try:
        dataset = validate_dataset_pair(root, model, tokenizer=tokenizer)
    except ValidationError as exc:
        dataset = {"status": "fail", "error": str(exc)}
        errors.append(f"dataset: {exc}")

    try:
        base_schema = read_tensor_schema(model)
        if len(base_schema.schema) != EXPECTED["tensor_count"]:
            raise ValidationError(f"base checkpoint tensor count is {len(base_schema.schema)}, expected 1188")
        base_report = {
            "status": "pass",
            "path": str(model),
            "tensor_count": len(base_schema.schema),
            "tensor_elements": base_schema.tensor_elements,
            "tensor_data_bytes": base_schema.tensor_data_bytes,
            "all_dtype": "BF16" if all(dtype == "BF16" for dtype, _ in base_schema.schema.values()) else "mixed",
        }
    except ValidationError as exc:
        base_schema = None
        base_report = {"status": "fail", "path": str(model), "error": str(exc)}
        errors.append(f"base checkpoint: {exc}")

    runs: dict[str, dict[str, Any]] = {}
    full_logs: dict[str, dict[str, Any]] = {}
    for representation, seed in RUN_SPECS:
        name = run_name(representation, seed)
        checkpoint = root / "checkpoints" / name
        manifest_path = checkpoint / "RUN_MANIFEST.json"
        log_path = root / "logs" / f"train_{name}.log"
        run_errors: list[str] = []
        warnings: list[str] = []
        if not manifest_path.is_file():
            state = classify_incomplete(checkpoint, log_path)
            partial_log = None
            if log_path.is_file():
                try:
                    parsed = parse_training_log(log_path, require_complete=False)
                    full_logs[name] = parsed
                    partial_log = compact_log(parsed)
                except ValidationError as exc:
                    run_errors.append(str(exc))
            runs[name] = {
                "state": "failed" if run_errors else state,
                "validation_status": "fail" if run_errors else "incomplete",
                "representation": representation,
                "seed": seed,
                "checkpoint": str(checkpoint),
                "log": partial_log,
                "errors": run_errors,
                "warnings": warnings,
            }
            errors.extend(f"{name}: {error}" for error in run_errors)
            continue

        manifest_report = log_report = checkpoint_report = training_args_report = None
        try:
            manifest_report, manifest_warnings = validate_manifest(
                root,
                model,
                representation,
                seed,
                manifest_path,
                paper_snapshot=paper_snapshot,
            )
            warnings.extend(manifest_warnings)
        except ValidationError as exc:
            run_errors.append(str(exc))
        try:
            log_report = parse_training_log(log_path, require_complete=True)
            full_logs[name] = log_report
        except ValidationError as exc:
            run_errors.append(str(exc))
        if manifest_report is not None and log_report is not None:
            if log_report["terminal_manifest"] != manifest_report["payload"]:
                run_errors.append("TRAIN COMPLETE payload differs from RUN_MANIFEST.json")
        try:
            if base_schema is None:
                raise ValidationError("base tensor schema unavailable")
            checkpoint_report = validate_checkpoint(checkpoint, base_schema)
        except ValidationError as exc:
            run_errors.append(str(exc))
        try:
            training_args_report = validate_training_args(checkpoint / "training_args.bin", seed)
        except ValidationError as exc:
            run_errors.append(str(exc))

        runs[name] = {
            "state": "failed" if run_errors else "complete",
            "validation_status": "fail" if run_errors else "pass",
            "representation": representation,
            "seed": seed,
            "checkpoint": str(checkpoint),
            "manifest": None if manifest_report is None else {key: value for key, value in manifest_report.items() if key != "payload"},
            "log": None if log_report is None else compact_log(log_report),
            "saved_training_args": training_args_report,
            "checkpoint_schema": checkpoint_report,
            "errors": run_errors,
            "warnings": warnings,
        }
        errors.extend(f"{name}: {error}" for error in run_errors)

    canonical = full_logs.get("typed_graph_seed11")
    pair_checks: dict[str, dict[str, Any]] = {}
    for seed in (11, 23, 37):
        graph_name = run_name("typed_graph", seed)
        linear_name = run_name("linear_trace", seed)
        if runs[graph_name]["validation_status"] != "pass" or runs[linear_name]["validation_status"] != "pass":
            pair_checks[str(seed)] = {"status": "incomplete", "reason": "both arms have not passed"}
            continue
        graph_log, linear_log = full_logs[graph_name], full_logs[linear_name]
        pair_errors = []
        for sequence in ("learning_rate_sequence", "epoch_sequence", "cumulative_token_sequence"):
            if graph_log[sequence] != linear_log[sequence]:
                pair_errors.append(f"graph/linear {sequence} mismatch")
        if canonical is not None:
            for name, report in ((graph_name, graph_log), (linear_name, linear_log)):
                for sequence in ("learning_rate_sequence", "epoch_sequence"):
                    if report[sequence] != canonical[sequence]:
                        pair_errors.append(f"{name} {sequence} differs from frozen seed-11 schedule")
        pair_checks[str(seed)] = {
            "status": "fail" if pair_errors else "pass",
            "graph_run": graph_name,
            "linear_run": linear_name,
            "step_count": 120,
            "matched_learning_rate_schedule": not any("learning_rate" in item for item in pair_errors),
            "matched_epoch_schedule": not any("epoch" in item for item in pair_errors),
            "matched_cumulative_token_schedule": not any("cumulative_token" in item for item in pair_errors),
            "errors": pair_errors,
        }
        errors.extend(f"seed {seed} pair: {error}" for error in pair_errors)

    complete = sorted(name for name, run in runs.items() if run["validation_status"] == "pass")
    incomplete = sorted(name for name, run in runs.items() if run["validation_status"] == "incomplete")
    failed = sorted(name for name, run in runs.items() if run["validation_status"] == "fail")
    all_pairs_pass = all(pair_checks[str(seed)]["status"] == "pass" for seed in (11, 23, 37))
    if require_complete and (len(complete) != len(RUN_SPECS) or not all_pairs_pass):
        errors.append(
            f"require-complete gate: passed_runs={len(complete)}/6, "
            f"passed_pairs={sum(value['status'] == 'pass' for value in pair_checks.values())}/3"
        )

    status = "fail" if errors else ("complete_pass" if len(complete) == 6 and all_pairs_pass else "incomplete_pass")
    return {
        "schema_version": "livegraph.sft_matrix_integrity.v1",
        "status": status,
        "mode": "require_complete" if require_complete else "allow_incomplete",
        "source_profile": "paper-snapshot" if paper_snapshot else "portable",
        "root": str(root),
        "model": str(model),
        "validator": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "summary": {
            "expected_runs": 6,
            "passed_runs": len(complete),
            "incomplete_runs": len(incomplete),
            "failed_runs": len(failed),
            "passed_pairs": sum(value["status"] == "pass" for value in pair_checks.values()),
            "complete": complete,
            "incomplete": incomplete,
            "failed": failed,
        },
        "global_checks": global_checks,
        "dataset": dataset,
        "base_checkpoint_schema": base_report,
        "runs": runs,
        "pair_checks": pair_checks,
        "known_limitations": [
            {
                "id": "graph_only_ordinary_pad",
                "disposition": "disclosed_not_failure",
                "detail": "typed-graph inputs contain 148--400 visible ordinary PAD strings (mean 274); linear inputs contain none",
            },
            {
                "id": "stored_token_count_plus_two",
                "disposition": "disclosed_not_failure",
                "detail": "the actual runner chat template inserts <|think|> and newline, making every actual sequence exactly two tokens longer than model_token_count",
            },
            {
                "id": "fixed_graph_first_order",
                "disposition": "disclosed_not_failure",
                "detail": "each seed is scheduled typed_graph then linear_trace; execution order is not counterbalanced",
            },
            {
                "id": "seed11_runner_provenance",
                "disposition": "disclosed_not_failure",
                "applies": paper_snapshot,
                "detail": "seed-11 manifests predate RUN_STARTED/timestamp/runner-SHA recording, so the current timestamped runner SHA must not be attributed retroactively",
            },
            {
                "id": "checkpoint_payload_scope",
                "disposition": "scope_note",
                "detail": "checkpoint validation covers indexes and SafeTensors headers without hashing or loading approximately 59 GiB of tensor payload per arm",
            },
        ],
        "errors": errors,
    }


def load_tokenizer(model: Path) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ValidationError(
            "transformers is required for the actual token audit; run with the experiment venv Python"
        ) from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    except Exception as exc:
        raise ValidationError(f"cannot load frozen tokenizer from {model}: {exc}") from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "sft_matrix_integrity.json")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument(
        "--profile",
        choices=("portable", "paper-snapshot"),
        default="portable",
        help="portable validates the current sanitized source; paper-snapshot enforces 2026-07-18 source hashes",
    )
    args = parser.parse_args(argv)
    if args.model is None:
        parser.error("--model is required unless LIVEGRAPH_MODEL is set")
    root = args.root.resolve()
    model = args.model.resolve()
    try:
        tokenizer = load_tokenizer(model)
        report = build_report(
            root,
            model,
            require_complete=args.require_complete,
            tokenizer=tokenizer,
            paper_snapshot=args.profile == "paper-snapshot",
        )
    except ValidationError as exc:
        report = {
            "schema_version": "livegraph.sft_matrix_integrity.v1",
            "status": "fail",
            "mode": "require_complete" if args.require_complete else "allow_incomplete",
            "source_profile": args.profile,
            "root": str(root),
            "model": str(model),
            "validator": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "errors": [str(exc)],
        }
    write_json(args.output, report)
    summary = report.get("summary", {})
    print(
        json.dumps(
            {
                "status": report["status"],
                "mode": report["mode"],
                "passed_runs": summary.get("passed_runs"),
                "incomplete_runs": summary.get("incomplete_runs"),
                "failed_runs": summary.get("failed_runs"),
                "passed_pairs": summary.get("passed_pairs"),
                "output": str(args.output.resolve()),
                "errors": report.get("errors", []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["status"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())

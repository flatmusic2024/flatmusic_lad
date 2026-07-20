#!/usr/bin/env python3
"""Shared integrity, parsing, and SQLite utilities for RelAssum v3 eval."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

from livegraph_eval_common import (
    canonical_json,
    exact_mcnemar_pvalue,
    iter_jsonl,
    percentile,
    rounded_rate,
    sha256_json,
    wilson_interval,
)


DATASET_SCHEMA = "livegraph.relassum_frozen.v3"
FREEZE_MANIFEST_SCHEMA = "livegraph.freeze_manifest.v1"
PREDICTION_SCHEMA = "livegraph.relassum_prediction.v1"
EVAL_MANIFEST_SCHEMA = "livegraph.relassum_eval_manifest.v1"
SUMMARY_SCHEMA = "livegraph.relassum_eval_summary.v1"
COMPARISON_SCHEMA = "livegraph.relassum_eval_comparison.v1"
RELATION_LABELS: Tuple[str, ...] = ("supports", "challenges", "refutes", "depends_on")
ASSUMPTION_LABELS: Tuple[str, ...] = ("A", "B", "C", "D")
TASK_LABELS = {"relation": RELATION_LABELS, "assumption": ASSUMPTION_LABELS}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def strict_task_label(task: str, prediction: Any) -> str | None:
    """Whitespace-tolerant but otherwise exact task-aware label parser."""

    labels = TASK_LABELS.get(task)
    if labels is None or not isinstance(prediction, str):
        return None
    stripped = prediction.strip()
    return stripped if stripped in labels else None


def _required_string(row: Mapping[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}: {key} must be a non-empty string")
    return value


@dataclass(frozen=True)
class RelAssumItem:
    item_id: str
    item_sha256: str
    prompt: str
    prompt_sha256: str
    cluster_id: str
    topic: str
    task: str
    gold: str

    def identity_fields(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "item_sha256": self.item_sha256,
            "prompt_sha256": self.prompt_sha256,
            "cluster_id": self.cluster_id,
            "topic": self.topic,
            "task": self.task,
            "gold": self.gold,
        }


@dataclass(frozen=True)
class RelAssumDataset:
    path: Path
    schema_version: str
    file_sha256: str
    file_bytes: int
    generation_sha256: str
    item_identity_set_sha256: str
    items: Sequence[RelAssumItem]
    cluster_count: int
    task_counts: Mapping[str, int]
    freeze_manifest_path: Path | None
    freeze_manifest_sha256: str | None


def load_dataset(path: Path, freeze_manifest_path: Path | None = None) -> RelAssumDataset:
    dataset_sha = file_sha256(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: top level must be an object")
    if payload.get("schema_version") != DATASET_SCHEMA:
        raise ValueError(
            f"{path}: expected schema_version={DATASET_SCHEMA!r}, "
            f"got {payload.get('schema_version')!r}"
        )
    generation = payload.get("generation")
    if not isinstance(generation, Mapping):
        raise ValueError(f"{path}: generation must be an object")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"{path}: items must be a non-empty array")

    items: list[RelAssumItem] = []
    item_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    task_counts = {task: 0 for task in TASK_LABELS}
    for index, row in enumerate(raw_items):
        context = f"{path}:items[{index}]"
        if not isinstance(row, Mapping):
            raise ValueError(f"{context}: item must be an object")
        item_id = _required_string(row, "item_id", context)
        cluster_id = _required_string(row, "cluster_id", context)
        topic = _required_string(row, "topic", context)
        task = _required_string(row, "task", context)
        prompt = _required_string(row, "prompt", context)
        gold = _required_string(row, "gold", context)
        if task not in TASK_LABELS:
            raise ValueError(f"{context}: unsupported task {task!r}")
        if gold not in TASK_LABELS[task]:
            raise ValueError(f"{context}: invalid {task} gold label {gold!r}")
        if item_id in item_ids:
            raise ValueError(f"{context}: duplicate item_id {item_id!r}")
        item_ids.add(item_id)
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if prompt_hash in prompt_hashes:
            raise ValueError(f"{context}: duplicate frozen prompt")
        prompt_hashes.add(prompt_hash)
        item_hash = sha256_json(row)
        items.append(
            RelAssumItem(
                item_id=item_id,
                item_sha256=item_hash,
                prompt=prompt,
                prompt_sha256=prompt_hash,
                cluster_id=cluster_id,
                topic=topic,
                task=task,
                gold=gold,
            )
        )
        task_counts[task] += 1

    freeze_sha: str | None = None
    if freeze_manifest_path is not None:
        freeze_sha = file_sha256(freeze_manifest_path)
        with freeze_manifest_path.open("r", encoding="utf-8") as handle:
            freeze = json.load(handle)
        if not isinstance(freeze, Mapping) or freeze.get("schema_version") != FREEZE_MANIFEST_SCHEMA:
            raise ValueError(f"{freeze_manifest_path}: invalid freeze manifest schema")
        declared_sha = freeze.get("frozen_sha256")
        if declared_sha != dataset_sha:
            raise ValueError(
                f"{freeze_manifest_path}: frozen_sha256 mismatch: "
                f"declared={declared_sha}, observed={dataset_sha}"
            )
        declared_items = freeze.get("n_items")
        if declared_items != len(items):
            raise ValueError(
                f"{freeze_manifest_path}: n_items mismatch: "
                f"declared={declared_items}, observed={len(items)}"
            )

    item_set_hash = sha256_json(
        [{"item_id": item.item_id, "item_sha256": item.item_sha256} for item in sorted(items, key=lambda x: x.item_id)]
    )
    return RelAssumDataset(
        path=path,
        schema_version=DATASET_SCHEMA,
        file_sha256=dataset_sha,
        file_bytes=path.stat().st_size,
        generation_sha256=sha256_json(generation),
        item_identity_set_sha256=item_set_hash,
        items=items,
        cluster_count=len({item.cluster_id for item in items}),
        task_counts=task_counts,
        freeze_manifest_path=freeze_manifest_path,
        freeze_manifest_sha256=freeze_sha,
    )


def seal_evaluation_manifest(payload: Mapping[str, Any]) -> Dict[str, Any]:
    if "manifest_sha256" in payload:
        raise ValueError("manifest payload must not already contain manifest_sha256")
    sealed = dict(payload)
    sealed["manifest_sha256"] = sha256_json(payload)
    return sealed


def validate_evaluation_manifest(payload: Mapping[str, Any], context: str) -> None:
    if payload.get("schema_version") != EVAL_MANIFEST_SCHEMA:
        raise ValueError(f"{context}: invalid evaluation manifest schema")
    observed = payload.get("manifest_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    expected = sha256_json(unsigned)
    if observed != expected:
        raise ValueError(
            f"{context}: evaluation manifest hash mismatch: declared={observed}, expected={expected}"
        )


RESULT_COLUMNS = (
    "run_id",
    "run_name",
    "model",
    "dataset_sha256",
    "dataset_item_count",
    "item_identity_set_sha256",
    "model_identity_sha256",
    "settings_sha256",
    "evaluation_manifest_sha256",
    "item_id",
    "item_sha256",
    "prompt_sha256",
    "cluster_id",
    "topic",
    "task",
    "gold",
    "status",
    "prediction",
    "parsed_prediction",
    "correct",
    "source_file",
    "source_line",
)


def create_result_table(connection: sqlite3.Connection, table: str) -> None:
    if not table.replace("_", "").isalnum():
        raise ValueError(f"unsafe table name {table!r}")
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            run_id TEXT NOT NULL,
            run_name TEXT NOT NULL,
            model TEXT NOT NULL,
            dataset_sha256 TEXT NOT NULL,
            dataset_item_count INTEGER NOT NULL,
            item_identity_set_sha256 TEXT NOT NULL,
            model_identity_sha256 TEXT NOT NULL,
            settings_sha256 TEXT NOT NULL,
            evaluation_manifest_sha256 TEXT NOT NULL,
            item_id TEXT NOT NULL,
            item_sha256 TEXT NOT NULL,
            prompt_sha256 TEXT NOT NULL,
            cluster_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            task TEXT NOT NULL,
            gold TEXT NOT NULL,
            status TEXT NOT NULL,
            prediction TEXT,
            parsed_prediction TEXT,
            correct INTEGER NOT NULL,
            source_file TEXT NOT NULL,
            source_line INTEGER NOT NULL,
            PRIMARY KEY(run_id, item_id)
        )
        """
    )
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS {table}_metric_idx ON {table}(run_id,task,cluster_id)"
    )


def _normalize_result(row: Mapping[str, Any], path: Path, line_number: int) -> Tuple[Any, ...]:
    context = f"{path}:{line_number}"
    if row.get("schema_version") != PREDICTION_SCHEMA:
        raise ValueError(f"{context}: invalid prediction schema")
    strings = {}
    for key in (
        "run_id",
        "run_name",
        "model",
        "dataset_sha256",
        "item_identity_set_sha256",
        "model_identity_sha256",
        "settings_sha256",
        "evaluation_manifest_sha256",
        "item_id",
        "item_sha256",
        "prompt_sha256",
        "cluster_id",
        "topic",
        "task",
        "gold",
    ):
        strings[key] = _required_string(row, key, context)
    item_count = row.get("dataset_item_count")
    if not isinstance(item_count, int) or isinstance(item_count, bool) or item_count <= 0:
        raise ValueError(f"{context}: dataset_item_count must be positive")
    task = strings["task"]
    if task not in TASK_LABELS or strings["gold"] not in TASK_LABELS[task]:
        raise ValueError(f"{context}: invalid task/gold contract")
    status = row.get("status")
    if status not in {"ok", "error"}:
        raise ValueError(f"{context}: invalid status")
    raw_prediction = row.get("raw_prediction")
    prediction = raw_prediction if isinstance(raw_prediction, str) else None
    parsed = strict_task_label(task, raw_prediction) if status == "ok" else None
    correct = int(parsed == strings["gold"])
    return (
        strings["run_id"],
        strings["run_name"],
        strings["model"],
        strings["dataset_sha256"],
        item_count,
        strings["item_identity_set_sha256"],
        strings["model_identity_sha256"],
        strings["settings_sha256"],
        strings["evaluation_manifest_sha256"],
        strings["item_id"],
        strings["item_sha256"],
        strings["prompt_sha256"],
        strings["cluster_id"],
        strings["topic"],
        task,
        strings["gold"],
        status,
        prediction,
        parsed,
        correct,
        str(path),
        line_number,
    )


def ingest_results(
    connection: sqlite3.Connection, table: str, paths: Iterable[Path]
) -> Dict[str, int]:
    create_result_table(connection, table)
    applied = duplicates = retained = 0
    identity_columns = (
        "run_name",
        "model",
        "dataset_sha256",
        "dataset_item_count",
        "item_identity_set_sha256",
        "model_identity_sha256",
        "settings_sha256",
        "evaluation_manifest_sha256",
        "item_sha256",
        "prompt_sha256",
        "cluster_id",
        "topic",
        "task",
        "gold",
    )
    placeholders = ",".join("?" for _ in RESULT_COLUMNS)
    insert_sql = f"INSERT OR REPLACE INTO {table} ({','.join(RESULT_COLUMNS)}) VALUES ({placeholders})"
    for path in paths:
        for line_number, row in iter_jsonl(path):
            values = _normalize_result(row, path, line_number)
            current = dict(zip(RESULT_COLUMNS, values))
            existing_row = connection.execute(
                f"SELECT {','.join(identity_columns)},status,prediction FROM {table} "
                "WHERE run_id=? AND item_id=?",
                (current["run_id"], current["item_id"]),
            ).fetchone()
            if existing_row is not None:
                duplicates += 1
                existing = dict(
                    zip(identity_columns + ("status", "prediction"), existing_row)
                )
                mismatches = [
                    key for key in identity_columns if existing[key] != current[key]
                ]
                if mismatches:
                    raise ValueError(
                        f"{path}:{line_number}: conflicting item/run identity for "
                        f"{current['item_id']!r}: {mismatches}"
                    )
                if existing["status"] == "ok" and current["status"] != "ok":
                    retained += 1
                    continue
                if (
                    existing["status"] == "ok"
                    and current["status"] == "ok"
                    and existing["prediction"] != current["prediction"]
                ):
                    raise ValueError(
                        f"{path}:{line_number}: conflicting successful predictions for "
                        f"{current['item_id']!r}"
                    )
            connection.execute(insert_sql, values)
            applied += 1
    connection.commit()
    distinct = int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    return {
        "rows_applied": applied,
        "duplicate_attempts": duplicates,
        "retained_successes": retained,
        "distinct_run_items": distinct,
    }


RUN_METADATA_COLUMNS = (
    "run_id",
    "run_name",
    "model",
    "dataset_sha256",
    "dataset_item_count",
    "item_identity_set_sha256",
    "model_identity_sha256",
    "settings_sha256",
    "evaluation_manifest_sha256",
)


def single_run_metadata(connection: sqlite3.Connection, table: str) -> Dict[str, Any]:
    rows = connection.execute(
        f"SELECT DISTINCT {','.join(RUN_METADATA_COLUMNS)} FROM {table}"
    ).fetchall()
    if len(rows) != 1:
        raise ValueError(f"expected one run in {table}, found {len(rows)}")
    return dict(zip(RUN_METADATA_COLUMNS, rows[0]))


__all__ = [
    "ASSUMPTION_LABELS",
    "COMPARISON_SCHEMA",
    "DATASET_SCHEMA",
    "EVAL_MANIFEST_SCHEMA",
    "PREDICTION_SCHEMA",
    "RELATION_LABELS",
    "SUMMARY_SCHEMA",
    "TASK_LABELS",
    "RelAssumDataset",
    "RelAssumItem",
    "atomic_json_write",
    "canonical_json",
    "exact_mcnemar_pvalue",
    "file_sha256",
    "ingest_results",
    "load_dataset",
    "percentile",
    "rounded_rate",
    "seal_evaluation_manifest",
    "sha256_json",
    "single_run_metadata",
    "strict_task_label",
    "validate_evaluation_manifest",
    "wilson_interval",
]

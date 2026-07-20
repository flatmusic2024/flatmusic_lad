#!/usr/bin/env python3
"""Shared, dependency-free utilities for LiveGraph benchmark v3 evaluation.

The evaluation files are intentionally large.  This module therefore exposes
streaming JSONL readers and a small SQLite result index instead of list-based
loaders.  The SQLite index also gives the summary and comparison programs one
place to enforce the item/semantic identity contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Sequence, Tuple


LABELS: Tuple[str, ...] = ("TRUE", "FALSE", "UNKNOWN")
PREDICTION_SCHEMA = "livegraph.eval_prediction.v1"
SUMMARY_SCHEMA = "livegraph.eval_summary.v1"
COMPARISON_SCHEMA = "livegraph.eval_comparison.v1"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def iter_jsonl(
    path: Path, *, allow_truncated_final_line: bool = False
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield JSON objects without reading the entire file into memory.

    A runner killed between ``write`` and ``flush`` can leave one partial final
    record.  Resume indexing may explicitly tolerate that one record; benchmark
    inputs and analysis inputs remain strict by default.
    """

    with path.open("r", encoding="utf-8") as handle:
        line_number = 0
        while True:
            line = handle.readline()
            if not line:
                return
            line_number += 1
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                if allow_truncated_final_line and not line.endswith("\n") and not handle.read(1):
                    return
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            yield line_number, value


def strict_label(text: Any) -> str | None:
    """Parse only a complete exact benchmark label.

    Leading/trailing transport whitespace is harmless.  Explanations, markdown,
    thinking traces, punctuation, lowercase, and multiple labels are rejected.
    """

    if not isinstance(text, str):
        return None
    stripped = text.strip()
    return stripped if stripped in LABELS else None


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float] | None:
    """Return a two-sided Wilson score interval (95% for the default z)."""

    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"invalid binomial counts: {successes=}, {total=}")
    if total == 0:
        return None
    proportion = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z2 / (4.0 * total * total))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def rounded_rate(successes: int, total: int) -> Dict[str, Any]:
    interval = wilson_interval(successes, total)
    return {
        "count": successes,
        "total": total,
        "rate": round(successes / total, 8) if total else None,
        "wilson95": [round(interval[0], 8), round(interval[1], 8)] if interval else None,
    }


def require_string(row: Mapping[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}: {key} must be a non-empty string")
    return value


def _hash_messages(messages: Any, context: str) -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{context}: messages must be a non-empty list")
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"{context}: messages[{index}] must be an object")
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"{context}: messages[{index}].role is invalid")
        if not isinstance(message.get("content"), str):
            raise ValueError(f"{context}: messages[{index}].content must be a string")
    return sha256_json(messages)


@dataclass(frozen=True)
class SourceItem:
    item_id: str
    item_sha256: str
    messages_sha256: str
    messages: Sequence[Mapping[str, str]]
    label: str
    depth: int
    variant: str
    representation: str
    base_record_id: str
    semantic_record_id: str
    semantic_sha256: str
    base_semantic_sha256: str
    render_sha256: str

    def identity_fields(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "item_sha256": self.item_sha256,
            "messages_sha256": self.messages_sha256,
            "label": self.label,
            "depth": self.depth,
            "variant": self.variant,
            "representation": self.representation,
            "base_record_id": self.base_record_id,
            "semantic_record_id": self.semantic_record_id,
            "semantic_sha256": self.semantic_sha256,
            "base_semantic_sha256": self.base_semantic_sha256,
            "render_sha256": self.render_sha256,
        }


def source_item(row: Mapping[str, Any], context: str) -> SourceItem:
    """Validate an eval row and derive a representation-sensitive item hash."""

    item_id = require_string(row, "item_id", context)
    label = require_string(row, "label", context)
    if label not in LABELS:
        raise ValueError(f"{context}: invalid label {label!r}")
    depth = row.get("depth")
    if not isinstance(depth, int) or isinstance(depth, bool) or depth <= 0:
        provenance = row.get("provenance")
        if isinstance(provenance, Mapping):
            depth = provenance.get("depth")
    if not isinstance(depth, int) or isinstance(depth, bool) or depth <= 0:
        raise ValueError(f"{context}: depth must be a positive integer")

    messages = row.get("messages")
    messages_sha256 = _hash_messages(messages, context)
    variant = require_string(row, "variant", context)
    representation = require_string(row, "representation", context)
    base_record_id = require_string(row, "base_record_id", context)
    semantic_record_id = require_string(row, "semantic_record_id", context)
    semantic_sha256 = require_string(row, "semantic_sha256", context)
    base_semantic_sha256 = require_string(row, "base_semantic_sha256", context)
    render_sha256 = require_string(row, "render_sha256", context)

    identity = {
        "item_id": item_id,
        "messages_sha256": messages_sha256,
        "label": label,
        "depth": depth,
        "variant": variant,
        "representation": representation,
        "base_record_id": base_record_id,
        "semantic_record_id": semantic_record_id,
        "semantic_sha256": semantic_sha256,
        "base_semantic_sha256": base_semantic_sha256,
        "render_sha256": render_sha256,
    }
    return SourceItem(
        item_id=item_id,
        item_sha256=sha256_json(identity),
        messages_sha256=messages_sha256,
        messages=messages,
        label=label,
        depth=depth,
        variant=variant,
        representation=representation,
        base_record_id=base_record_id,
        semantic_record_id=semantic_record_id,
        semantic_sha256=semantic_sha256,
        base_semantic_sha256=base_semantic_sha256,
        render_sha256=render_sha256,
    )


RESULT_COLUMNS = (
    "run_id",
    "run_name",
    "model",
    "request_config_sha256",
    "item_id",
    "item_sha256",
    "messages_sha256",
    "label",
    "depth",
    "variant",
    "representation",
    "base_record_id",
    "semantic_record_id",
    "semantic_sha256",
    "base_semantic_sha256",
    "render_sha256",
    "status",
    "prediction",
    "parsed_prediction",
    "correct",
    "raw_json_sha256",
    "source_file",
    "source_line",
)


def create_result_table(connection: sqlite3.Connection, table: str) -> None:
    if not table.replace("_", "").isalnum():
        raise ValueError(f"unsafe table name: {table!r}")
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            run_id TEXT NOT NULL,
            run_name TEXT NOT NULL,
            model TEXT NOT NULL,
            request_config_sha256 TEXT NOT NULL,
            item_id TEXT NOT NULL,
            item_sha256 TEXT NOT NULL,
            messages_sha256 TEXT NOT NULL,
            label TEXT NOT NULL,
            depth INTEGER NOT NULL,
            variant TEXT NOT NULL,
            representation TEXT NOT NULL,
            base_record_id TEXT NOT NULL,
            semantic_record_id TEXT NOT NULL,
            semantic_sha256 TEXT NOT NULL,
            base_semantic_sha256 TEXT NOT NULL,
            render_sha256 TEXT NOT NULL,
            status TEXT NOT NULL,
            prediction TEXT,
            parsed_prediction TEXT,
            correct INTEGER NOT NULL,
            raw_json_sha256 TEXT NOT NULL,
            source_file TEXT NOT NULL,
            source_line INTEGER NOT NULL,
            PRIMARY KEY (run_id, item_id)
        )
        """
    )
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS {table}_group_idx "
        f"ON {table}(run_id, representation, variant, depth)"
    )
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS {table}_pair_idx "
        f"ON {table}(run_id, representation, base_record_id, variant)"
    )


def _normalize_result_record(
    row: Mapping[str, Any], path: Path, line_number: int
) -> Tuple[Any, ...]:
    context = f"{path}:{line_number}"
    if row.get("schema_version") != PREDICTION_SCHEMA:
        raise ValueError(
            f"{context}: schema_version must be {PREDICTION_SCHEMA!r}, "
            f"got {row.get('schema_version')!r}"
        )
    values: Dict[str, Any] = {}
    for key in (
        "run_id",
        "run_name",
        "model",
        "request_config_sha256",
        "item_id",
        "item_sha256",
        "messages_sha256",
        "label",
        "variant",
        "representation",
        "base_record_id",
        "semantic_record_id",
        "semantic_sha256",
        "base_semantic_sha256",
        "render_sha256",
    ):
        values[key] = require_string(row, key, context)
    if values["label"] not in LABELS:
        raise ValueError(f"{context}: invalid gold label {values['label']!r}")
    depth = row.get("depth")
    if not isinstance(depth, int) or isinstance(depth, bool) or depth <= 0:
        raise ValueError(f"{context}: depth must be a positive integer")
    status = row.get("status")
    if status not in {"ok", "error"}:
        raise ValueError(f"{context}: status must be 'ok' or 'error'")
    raw_prediction = row.get("raw_prediction")
    prediction = raw_prediction if isinstance(raw_prediction, str) else None
    parsed = strict_label(raw_prediction) if status == "ok" else None
    correct = int(parsed == values["label"])
    raw_json_sha256 = sha256_json(row)
    return (
        values["run_id"],
        values["run_name"],
        values["model"],
        values["request_config_sha256"],
        values["item_id"],
        values["item_sha256"],
        values["messages_sha256"],
        values["label"],
        depth,
        values["variant"],
        values["representation"],
        values["base_record_id"],
        values["semantic_record_id"],
        values["semantic_sha256"],
        values["base_semantic_sha256"],
        values["render_sha256"],
        status,
        prediction,
        parsed,
        correct,
        raw_json_sha256,
        str(path),
        line_number,
    )


def ingest_result_files(
    connection: sqlite3.Connection, table: str, paths: Iterable[Path]
) -> Dict[str, int]:
    """Stream result JSONL files into a deduplicated integrity-checked table.

    A later successful retry replaces an earlier error.  A later error never
    masks an already successful prediction.  Conflicting source identities for
    one ``(run_id, item_id)`` are always fatal.
    """

    create_result_table(connection, table)
    inserted = 0
    duplicate_attempts = 0
    retained_successes = 0
    identity_columns = (
        "run_name",
        "model",
        "request_config_sha256",
        "item_sha256",
        "messages_sha256",
        "label",
        "depth",
        "variant",
        "representation",
        "base_record_id",
        "semantic_record_id",
        "semantic_sha256",
        "base_semantic_sha256",
        "render_sha256",
    )
    placeholders = ",".join("?" for _ in RESULT_COLUMNS)
    insert_sql = f"INSERT OR REPLACE INTO {table} ({','.join(RESULT_COLUMNS)}) VALUES ({placeholders})"
    for path in paths:
        for line_number, row in iter_jsonl(path):
            normalized = _normalize_result_record(row, path, line_number)
            current = dict(zip(RESULT_COLUMNS, normalized))
            existing_row = connection.execute(
                f"SELECT {','.join(identity_columns)}, status, prediction FROM {table} "
                "WHERE run_id=? AND item_id=?",
                (current["run_id"], current["item_id"]),
            ).fetchone()
            if existing_row is not None:
                duplicate_attempts += 1
                existing = dict(zip(identity_columns + ("status", "prediction"), existing_row))
                mismatches = [
                    key for key in identity_columns if existing[key] != current[key]
                ]
                if mismatches:
                    raise ValueError(
                        f"{path}:{line_number}: conflicting identity for item "
                        f"{current['item_id']!r}: {', '.join(mismatches)}"
                    )
                if existing["status"] == "ok" and current["status"] != "ok":
                    retained_successes += 1
                    continue
                if (
                    existing["status"] == "ok"
                    and current["status"] == "ok"
                    and existing["prediction"] != current["prediction"]
                ):
                    raise ValueError(
                        f"{path}:{line_number}: conflicting successful predictions for "
                        f"item {current['item_id']!r}"
                    )
            connection.execute(insert_sql, normalized)
            inserted += 1
    connection.commit()
    distinct_items = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return {
        "rows_applied": inserted,
        "duplicate_attempts": duplicate_attempts,
        "retained_successes": retained_successes,
        "distinct_run_items": int(distinct_items),
    }


def single_run_metadata(connection: sqlite3.Connection, table: str) -> Dict[str, str]:
    rows = connection.execute(
        f"SELECT DISTINCT run_id, run_name, model, request_config_sha256 FROM {table}"
    ).fetchall()
    if len(rows) != 1:
        descriptions = [f"{row[1]} ({row[0][:12]})" for row in rows]
        raise ValueError(
            f"expected exactly one run in {table}, found {len(rows)}: {descriptions}"
        )
    return dict(zip(("run_id", "run_name", "model", "request_config_sha256"), rows[0]))


def exact_mcnemar_pvalue(a_wrong_b_right: int, a_right_b_wrong: int) -> float:
    """Two-sided exact McNemar p-value via a stable binomial log-sum."""

    if a_wrong_b_right < 0 or a_right_b_wrong < 0:
        raise ValueError("McNemar counts cannot be negative")
    discordant = a_wrong_b_right + a_right_b_wrong
    if discordant == 0:
        return 1.0
    tail = min(a_wrong_b_right, a_right_b_wrong)
    logs = [
        math.lgamma(discordant + 1)
        - math.lgamma(k + 1)
        - math.lgamma(discordant - k + 1)
        - discordant * math.log(2.0)
        for k in range(tail + 1)
    ]
    maximum = max(logs)
    cdf = math.exp(maximum) * math.fsum(math.exp(value - maximum) for value in logs)
    return min(1.0, 2.0 * cdf)


def percentile(values: Sequence[float], probability: float) -> float | None:
    """Linearly interpolated percentile matching the common type-7 definition."""

    if not values:
        return None
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction

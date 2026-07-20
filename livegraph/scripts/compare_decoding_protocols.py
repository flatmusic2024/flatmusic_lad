#!/usr/bin/env python3
"""Auditable decoding-protocol sensitivity analysis for LiveGraph benchmark v3.

The comparator freezes one paired semantic subset and evaluates three decoding
protocols on exactly those records:

* ``direct``: the primary short, unconstrained completion;
* ``structured``: server-side choice-constrained decoding; and
* ``native``: native-thinking decoding with a long completion budget.

This is a protocol-sensitivity analysis, not evidence that one protocol changes
the model's underlying capability.  Every selected result identity is checked
against an identity recomputed from the frozen source messages.  Result files
may be larger than the frozen subset (the direct and structured runs are), but
the selected semantic intersection must be complete and exact.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Sequence

from livegraph_eval_common import (
    PREDICTION_SCHEMA,
    exact_mcnemar_pvalue,
    percentile,
    rounded_rate,
    sha256_json,
    source_item,
    strict_label,
)


SCHEMA_VERSION = "livegraph.decoding_protocol_comparison.v1"
READINESS_SCHEMA_VERSION = "livegraph.decoding_protocol_readiness.v1"
PROTOCOLS = ("direct", "structured", "native")
VIEWS = ("typed_graph", "linear_trace")
PROTOCOL_PAIRS = (
    ("direct", "structured"),
    ("direct", "native"),
    ("structured", "native"),
)
BANDS: tuple[tuple[str, int, int], ...] = (
    ("id_1_10", 1, 10),
    ("ood_11_32", 11, 32),
    ("all_1_32", 1, 32),
)
IDENTITY_FIELDS = (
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
)
SEMANTIC_PAIR_FIELDS = (
    "base_record_id",
    "semantic_record_id",
    "semantic_sha256",
    "base_semantic_sha256",
    "label",
    "depth",
    "variant",
)


class ProtocolComparisonError(RuntimeError):
    """Base class for auditable input-gate failures."""

    def __init__(self, message: str, readiness: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.readiness = readiness


class InputNotReadyError(ProtocolComparisonError):
    """A result is absent, actively growing, or does not yet cover the subset."""


class IntegrityError(ProtocolComparisonError):
    """A frozen identity, result identity, or declared scope is inconsistent."""


@dataclass(frozen=True)
class ComparisonConfig:
    subset_paths: Mapping[str, Path]
    result_paths: Mapping[str, Mapping[str, Path]]
    expected_subset_items: int = 320
    expected_result_items: Mapping[str, int] = field(
        default_factory=lambda: {
            "direct": 19_200,
            "structured": 3_200,
            "native": 320,
        }
    )
    expected_depths: tuple[int, ...] | None = tuple(range(1, 33))
    expected_per_depth: int | None = 10
    expected_per_depth_label: int | None = 5


@dataclass(frozen=True)
class Observation:
    protocol: str
    view: str
    base_record_id: str
    semantic_record_id: str
    semantic_sha256: str
    item_id: str
    label: str
    depth: int
    status: str
    raw_prediction: str | None
    parsed_prediction: str | None
    correct: bool
    completion_tokens: float | None
    latency_seconds: float | None
    finish_reason: str | None


def default_config(root: Path) -> ComparisonConfig:
    return ComparisonConfig(
        subset_paths={
            "typed_graph": root / "data/subsets_v3/native_thinking_320_typed_graph.jsonl",
            "linear_trace": root
            / "data/subsets_v3/native_thinking_320_linear_trace.jsonl",
        },
        result_paths={
            "direct": {
                "typed_graph": root / "results/base_gemma_typed_graph.predictions.jsonl",
                "linear_trace": root / "results/base_gemma_linear_trace.predictions.jsonl",
            },
            "structured": {
                "typed_graph": root
                / "results/base_gemma_structured_clean_typed_graph.predictions.jsonl",
                "linear_trace": root
                / "results/base_gemma_structured_clean_linear_trace.predictions.jsonl",
            },
            "native": {
                "typed_graph": root
                / "results/base_gemma_native_thinking_320_typed_graph.predictions.jsonl",
                "linear_trace": root
                / "results/base_gemma_native_thinking_320_linear_trace.predictions.jsonl",
            },
        },
    )


def _string(value: Any, *, context: str, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}: {field_name} must be a non-empty string")
    return value


def _finite_nonnegative(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        return None
    return result


def _add_issue(
    collection: list[dict[str, Any]],
    *,
    code: str,
    input_name: str,
    path: Path,
    message: str,
    **details: Any,
) -> None:
    collection.append(
        {
            "code": code,
            "input": input_name,
            "path": str(path),
            "message": message,
            **details,
        }
    )


def _scan_jsonl_snapshot(
    path: Path,
    callback: Callable[[int, Mapping[str, Any]], None],
    *,
    tolerate_partial_final_line: bool,
) -> dict[str, Any]:
    """Scan and hash one filesystem snapshot without loading it into memory."""

    before = path.stat()
    digest = hashlib.sha256()
    rows = 0
    blank_lines = 0
    partial_final_line: dict[str, Any] | None = None
    with path.open("rb") as handle:
        line_number = 0
        while True:
            raw = handle.readline()
            if not raw:
                break
            line_number += 1
            digest.update(raw)
            if not raw.strip():
                blank_lines += 1
                continue
            try:
                row = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if tolerate_partial_final_line and not raw.endswith(b"\n"):
                    partial_final_line = {
                        "line": line_number,
                        "bytes": len(raw),
                        "error": str(exc),
                    }
                    break
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            callback(line_number, row)
            rows += 1
    after = path.stat()
    changed = (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ino != after.st_ino
    )
    return {
        "path": str(path),
        "bytes_scanned": before.st_size,
        "bytes_after_scan": after.st_size,
        "mtime_ns_before": before.st_mtime_ns,
        "mtime_ns_after": after.st_mtime_ns,
        "rows": rows,
        "blank_lines": blank_lines,
        "sha256_snapshot": digest.hexdigest(),
        "changed_during_scan": changed,
        "partial_final_line": partial_final_line,
    }


def _load_frozen_source(
    path: Path,
    view: str,
    config: ComparisonConfig,
    incomplete: list[dict[str, Any]],
    integrity: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    input_name = f"subset.{view}"
    report: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "expected_items": config.expected_subset_items,
    }
    items_by_id: dict[str, Any] = {}
    if not path.is_file():
        _add_issue(
            incomplete,
            code="missing_file",
            input_name=input_name,
            path=path,
            message="frozen subset file does not exist",
        )
        return report, items_by_id

    try:
        def accept(line_number: int, row: Mapping[str, Any]) -> None:
            item = source_item(row, f"{path}:{line_number}")
            if item.representation != view:
                raise ValueError(
                    f"{path}:{line_number}: representation={item.representation!r}, expected {view!r}"
                )
            if item.variant != "clean":
                raise ValueError(f"{path}:{line_number}: frozen protocol subset must be clean")
            if item.item_id in items_by_id:
                raise ValueError(f"{path}:{line_number}: duplicate item_id {item.item_id!r}")
            items_by_id[item.item_id] = item

        snapshot = _scan_jsonl_snapshot(
            path, accept, tolerate_partial_final_line=False
        )
        report.update(snapshot)
    except (OSError, ValueError) as exc:
        _add_issue(
            integrity,
            code="invalid_frozen_subset",
            input_name=input_name,
            path=path,
            message=str(exc),
        )
        report["scan_error"] = str(exc)
        return report, items_by_id

    observed = len(items_by_id)
    report["unique_items"] = observed
    if observed != config.expected_subset_items:
        target = incomplete if observed < config.expected_subset_items else integrity
        _add_issue(
            target,
            code="subset_cardinality_mismatch",
            input_name=input_name,
            path=path,
            message=(
                f"frozen subset has {observed} unique items; expected "
                f"{config.expected_subset_items}"
            ),
            observed=observed,
            expected=config.expected_subset_items,
        )

    base_counts = Counter(item.base_record_id for item in items_by_id.values())
    duplicate_bases = sorted(base for base, count in base_counts.items() if count != 1)
    report["unique_base_records"] = len(base_counts)
    report["duplicate_base_record_ids"] = duplicate_bases
    if duplicate_bases:
        _add_issue(
            integrity,
            code="non_unique_frozen_semantic_records",
            input_name=input_name,
            path=path,
            message=f"{len(duplicate_bases)} base records occur more than once",
            base_record_ids=duplicate_bases,
        )

    depth_counts = Counter(item.depth for item in items_by_id.values())
    label_counts = Counter(item.label for item in items_by_id.values())
    depth_label_counts = Counter((item.depth, item.label) for item in items_by_id.values())
    report["depth_counts"] = {str(key): depth_counts[key] for key in sorted(depth_counts)}
    report["label_counts"] = {key: label_counts[key] for key in sorted(label_counts)}
    if config.expected_depths is not None:
        expected_depth_set = set(config.expected_depths)
        if set(depth_counts) != expected_depth_set:
            _add_issue(
                integrity,
                code="frozen_depth_set_mismatch",
                input_name=input_name,
                path=path,
                message="frozen subset depth set does not match the declared profile",
                expected=sorted(expected_depth_set),
                observed=sorted(depth_counts),
            )
        if config.expected_per_depth is not None:
            bad = {
                str(depth): depth_counts.get(depth, 0)
                for depth in config.expected_depths
                if depth_counts.get(depth, 0) != config.expected_per_depth
            }
            if bad:
                _add_issue(
                    integrity,
                    code="frozen_depth_balance_mismatch",
                    input_name=input_name,
                    path=path,
                    message="frozen subset is not balanced at the declared items/depth",
                    expected_per_depth=config.expected_per_depth,
                    observed_bad_depths=bad,
                )
        if config.expected_per_depth_label is not None:
            bad_labels = {
                f"{depth}:{label}": depth_label_counts.get((depth, label), 0)
                for depth in config.expected_depths
                for label in ("TRUE", "FALSE")
                if depth_label_counts.get((depth, label), 0)
                != config.expected_per_depth_label
            }
            unexpected_labels = sorted(set(label_counts) - {"TRUE", "FALSE"})
            if bad_labels or unexpected_labels:
                _add_issue(
                    integrity,
                    code="frozen_label_balance_mismatch",
                    input_name=input_name,
                    path=path,
                    message="frozen subset is not balanced by binary label within depth",
                    expected_per_depth_label=config.expected_per_depth_label,
                    observed_bad_cells=bad_labels,
                    unexpected_labels=unexpected_labels,
                )
    return report, items_by_id


def _cross_view_source_gate(
    sources: Mapping[str, Mapping[str, Any]],
    config: ComparisonConfig,
    integrity: list[dict[str, Any]],
) -> dict[str, Any]:
    typed = {item.base_record_id: item for item in sources.get("typed_graph", {}).values()}
    linear = {item.base_record_id: item for item in sources.get("linear_trace", {}).values()}
    common = sorted(set(typed).intersection(linear))
    missing_typed = sorted(set(linear) - set(typed))
    missing_linear = sorted(set(typed) - set(linear))
    mismatches: list[dict[str, Any]] = []
    for base in common:
        a = typed[base]
        b = linear[base]
        different = [field for field in SEMANTIC_PAIR_FIELDS if getattr(a, field) != getattr(b, field)]
        if different:
            mismatches.append({"base_record_id": base, "fields": different})
    if missing_typed or missing_linear or mismatches:
        path = config.subset_paths["typed_graph"]
        _add_issue(
            integrity,
            code="cross_view_semantic_pair_mismatch",
            input_name="subset.cross_view",
            path=path,
            message="frozen renderers do not contain the same semantic records",
            missing_from_typed_graph=missing_typed,
            missing_from_linear_trace=missing_linear,
            semantic_field_mismatches=mismatches,
        )
    semantic_rows = [
        {
            "base_record_id": typed[base].base_record_id,
            "semantic_record_id": typed[base].semantic_record_id,
            "semantic_sha256": typed[base].semantic_sha256,
            "base_semantic_sha256": typed[base].base_semantic_sha256,
            "label": typed[base].label,
            "depth": typed[base].depth,
            "variant": typed[base].variant,
        }
        for base in common
        if base in typed
    ]
    return {
        "typed_graph_items": len(typed),
        "linear_trace_items": len(linear),
        "intersection": len(common),
        "missing_from_typed_graph": missing_typed,
        "missing_from_linear_trace": missing_linear,
        "semantic_field_mismatches": mismatches,
        "semantic_record_set_sha256": sha256_json(semantic_rows),
    }


def _selected_identity_mismatches(row: Mapping[str, Any], expected: Any) -> list[str]:
    expected_fields = expected.identity_fields()
    mismatches: list[str] = []
    for field_name in IDENTITY_FIELDS:
        if row.get(field_name) != expected_fields[field_name]:
            mismatches.append(field_name)
    return mismatches


def _scan_result(
    path: Path,
    protocol: str,
    view: str,
    expected_items: Mapping[str, Any],
    expected_total: int,
    incomplete: list[dict[str, Any]],
    integrity: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]]:
    input_name = f"results.{protocol}.{view}"
    report: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "expected_total_unique_items": expected_total,
        "expected_selected_items": len(expected_items),
    }
    selected: dict[str, Mapping[str, Any]] = {}
    all_item_ids: set[str] = set()
    duplicate_attempts = 0
    metadata: MutableMapping[str, set[str]] = {
        key: set()
        for key in (
            "run_id",
            "run_name",
            "model",
            "request_config_sha256",
            "endpoint",
        )
    }
    statuses: Counter[str] = Counter()
    variants: Counter[str] = Counter()
    if not path.is_file():
        _add_issue(
            incomplete,
            code="missing_file",
            input_name=input_name,
            path=path,
            message="result file does not exist",
        )
        return report, selected

    def accept(line_number: int, row: Mapping[str, Any]) -> None:
        nonlocal duplicate_attempts
        context = f"{path}:{line_number}"
        if row.get("schema_version") != PREDICTION_SCHEMA:
            raise ValueError(
                f"{context}: schema_version must be {PREDICTION_SCHEMA!r}"
            )
        item_id = _string(row.get("item_id"), context=context, field_name="item_id")
        representation = _string(
            row.get("representation"), context=context, field_name="representation"
        )
        if representation != view:
            raise ValueError(
                f"{context}: representation={representation!r}, expected {view!r}"
            )
        status = row.get("status")
        if status not in {"ok", "error"}:
            raise ValueError(f"{context}: status must be 'ok' or 'error'")
        statuses[str(status)] += 1
        variant = _string(row.get("variant"), context=context, field_name="variant")
        variants[variant] += 1
        for field_name in metadata:
            metadata[field_name].add(
                _string(row.get(field_name), context=context, field_name=field_name)
            )

        if item_id in all_item_ids:
            duplicate_attempts += 1
        else:
            all_item_ids.add(item_id)
        expected = expected_items.get(item_id)
        if expected is None:
            return
        # The estimand is the frozen clean semantic intersection, not the
        # physical scope of the result shard.  Direct and structured shards
        # may contain the full six-variant benchmark; selected rows are still
        # required to be clean by the recomputed identity gate below.
        mismatches = _selected_identity_mismatches(row, expected)
        if mismatches:
            raise ValueError(
                f"{context}: recomputed identity gate failed for {item_id!r}: "
                + ", ".join(mismatches)
            )
        raw_prediction = row.get("raw_prediction")
        parsed = strict_label(raw_prediction) if status == "ok" else None
        if "parsed_prediction" in row and row.get("parsed_prediction") != parsed:
            raise ValueError(
                f"{context}: stored parsed_prediction disagrees with strict recomputation"
            )
        recomputed_correct = parsed == expected.label
        if "correct" in row and (
            not isinstance(row.get("correct"), bool)
            or row.get("correct") is not recomputed_correct
        ):
            raise ValueError(f"{context}: stored correct disagrees with recomputation")

        previous = selected.get(item_id)
        if previous is None:
            selected[item_id] = row
            return
        previous_status = previous.get("status")
        if previous_status == "ok" and status == "error":
            return
        if previous_status == "ok" and status == "ok":
            if previous.get("raw_prediction") != raw_prediction:
                raise ValueError(
                    f"{context}: conflicting successful predictions for {item_id!r}"
                )
            return
        selected[item_id] = row

    try:
        snapshot = _scan_jsonl_snapshot(
            path, accept, tolerate_partial_final_line=True
        )
        report.update(snapshot)
    except (OSError, ValueError) as exc:
        _add_issue(
            integrity,
            code="invalid_result_file",
            input_name=input_name,
            path=path,
            message=str(exc),
        )
        report["scan_error"] = str(exc)
        return report, selected

    if report.get("partial_final_line") is not None:
        _add_issue(
            incomplete,
            code="partial_final_line",
            input_name=input_name,
            path=path,
            message="result file ends in a partial JSON record",
            partial_final_line=report["partial_final_line"],
        )
    if report.get("changed_during_scan"):
        _add_issue(
            incomplete,
            code="file_changed_during_scan",
            input_name=input_name,
            path=path,
            message="result file changed while readiness was being measured",
            bytes_before=report.get("bytes_scanned"),
            bytes_after=report.get("bytes_after_scan"),
        )

    for field_name, values in metadata.items():
        report[field_name] = sorted(values)
        if len(values) != 1:
            _add_issue(
                integrity,
                code="mixed_result_metadata",
                input_name=input_name,
                path=path,
                message=f"result file has {len(values)} distinct {field_name} values",
                field=field_name,
                values=sorted(values),
            )
    observed_total = len(all_item_ids)
    report["observed_total_unique_items"] = observed_total
    report["duplicate_attempts"] = duplicate_attempts
    report["status_attempt_counts"] = dict(sorted(statuses.items()))
    report["variant_attempt_counts"] = dict(sorted(variants.items()))
    if observed_total != expected_total:
        target = incomplete if observed_total < expected_total else integrity
        _add_issue(
            target,
            code="result_cardinality_mismatch",
            input_name=input_name,
            path=path,
            message=f"result has {observed_total} unique items; expected {expected_total}",
            observed=observed_total,
            expected=expected_total,
            shortfall=max(0, expected_total - observed_total),
            excess=max(0, observed_total - expected_total),
        )

    missing_ids = sorted(set(expected_items) - set(selected))
    report["selected_observed"] = len(selected)
    report["selected_missing_count"] = len(missing_ids)
    report["selected_missing_item_ids"] = missing_ids
    if missing_ids:
        _add_issue(
            incomplete,
            code="selected_semantic_records_missing",
            input_name=input_name,
            path=path,
            message=(
                f"result covers {len(selected)} of {len(expected_items)} frozen semantic records"
            ),
            observed=len(selected),
            expected=len(expected_items),
            missing_count=len(missing_ids),
            missing_item_ids=missing_ids,
        )

    # Native-thinking is exactly the frozen subset.  An unexpected ID at the
    # same scope is evidence of replacement/tampering, not just an extra shard.
    if expected_total == len(expected_items):
        unexpected = sorted(all_item_ids - set(expected_items))
        report["unexpected_item_count"] = len(unexpected)
        report["unexpected_item_ids"] = unexpected
        if unexpected:
            _add_issue(
                integrity,
                code="unexpected_exact_scope_items",
                input_name=input_name,
                path=path,
                message=f"exact-scope result contains {len(unexpected)} unexpected item IDs",
                item_ids=unexpected,
            )
    return report, selected


def _observation(protocol: str, view: str, row: Mapping[str, Any]) -> Observation:
    status = str(row["status"])
    raw = row.get("raw_prediction") if isinstance(row.get("raw_prediction"), str) else None
    parsed = strict_label(raw) if status == "ok" else None
    usage = row.get("usage")
    completion_tokens = None
    if isinstance(usage, Mapping):
        completion_tokens = _finite_nonnegative(usage.get("completion_tokens"))
    return Observation(
        protocol=protocol,
        view=view,
        base_record_id=str(row["base_record_id"]),
        semantic_record_id=str(row["semantic_record_id"]),
        semantic_sha256=str(row["semantic_sha256"]),
        item_id=str(row["item_id"]),
        label=str(row["label"]),
        depth=int(row["depth"]),
        status=status,
        raw_prediction=raw,
        parsed_prediction=parsed,
        correct=parsed == row["label"],
        completion_tokens=completion_tokens,
        latency_seconds=_finite_nonnegative(row.get("latency_seconds")),
        finish_reason=(
            str(row["finish_reason"])
            if isinstance(row.get("finish_reason"), str)
            else None
        ),
    )


def inspect_inputs(
    config: ComparisonConfig,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Observation]]]]:
    """Return a complete readiness report and any observations that passed gates."""

    incomplete: list[dict[str, Any]] = []
    integrity: list[dict[str, Any]] = []
    input_reports: dict[str, Any] = {"subsets": {}, "results": {}}
    sources: dict[str, dict[str, Any]] = {}
    for view in VIEWS:
        path = config.subset_paths[view]
        report, items = _load_frozen_source(path, view, config, incomplete, integrity)
        input_reports["subsets"][view] = report
        sources[view] = items

    semantic_gate = _cross_view_source_gate(sources, config, integrity)
    observations: dict[str, dict[str, dict[str, Observation]]] = {
        protocol: {view: {} for view in VIEWS} for protocol in PROTOCOLS
    }
    protocol_metadata: dict[str, dict[str, Any]] = {}
    for protocol in PROTOCOLS:
        input_reports["results"][protocol] = {}
        for view in VIEWS:
            path = config.result_paths[protocol][view]
            report, selected = _scan_result(
                path,
                protocol,
                view,
                sources[view],
                config.expected_result_items[protocol],
                incomplete,
                integrity,
            )
            input_reports["results"][protocol][view] = report
            observations[protocol][view] = {
                str(row["base_record_id"]): _observation(protocol, view, row)
                for row in selected.values()
            }

        typed_meta = input_reports["results"][protocol]["typed_graph"]
        linear_meta = input_reports["results"][protocol]["linear_trace"]
        for field_name in (
            "run_id",
            "run_name",
            "model",
            "request_config_sha256",
            "endpoint",
        ):
            typed_values = typed_meta.get(field_name, [])
            linear_values = linear_meta.get(field_name, [])
            if (
                len(typed_values) == 1
                and len(linear_values) == 1
                and typed_values != linear_values
            ):
                _add_issue(
                    integrity,
                    code="cross_view_run_metadata_mismatch",
                    input_name=f"results.{protocol}.cross_view",
                    path=config.result_paths[protocol]["typed_graph"],
                    message=f"{field_name} differs between paired renderers",
                    field=field_name,
                    typed_graph=typed_values,
                    linear_trace=linear_values,
                )
        protocol_metadata[protocol] = {
            field_name: (
                typed_meta.get(field_name, [None])[0]
                if len(typed_meta.get(field_name, [])) == 1
                else None
            )
            for field_name in (
                "run_id",
                "run_name",
                "model",
                "request_config_sha256",
                "endpoint",
            )
        }

    complete_protocols = [
        protocol
        for protocol in PROTOCOLS
        if protocol_metadata[protocol].get("model") is not None
        and protocol_metadata[protocol].get("request_config_sha256") is not None
    ]
    models = {protocol_metadata[p]["model"] for p in complete_protocols}
    if len(models) > 1:
        _add_issue(
            integrity,
            code="cross_protocol_model_mismatch",
            input_name="results.cross_protocol",
            path=config.result_paths["direct"]["typed_graph"],
            message="decoding protocols were not run on the same model identifier",
            models=sorted(models),
        )
    request_hashes = [protocol_metadata[p]["request_config_sha256"] for p in complete_protocols]
    if len(request_hashes) == len(PROTOCOLS) and len(set(request_hashes)) != len(PROTOCOLS):
        _add_issue(
            integrity,
            code="protocol_request_configs_not_distinct",
            input_name="results.cross_protocol",
            path=config.result_paths["direct"]["typed_graph"],
            message="two named decoding protocols have the same request_config_sha256",
            request_config_sha256={
                protocol: protocol_metadata[protocol]["request_config_sha256"]
                for protocol in PROTOCOLS
            },
        )

    ready = not incomplete and not integrity
    readiness = {
        "schema_version": READINESS_SCHEMA_VERSION,
        "ready": ready,
        "expected": {
            "semantic_records_per_view": config.expected_subset_items,
            "result_unique_items_per_view": dict(config.expected_result_items),
            "views": list(VIEWS),
            "protocols": list(PROTOCOLS),
        },
        "frozen_cross_view_semantic_gate": semantic_gate,
        "protocol_metadata": protocol_metadata,
        "inputs": input_reports,
        "incomplete_issue_count": len(incomplete),
        "integrity_issue_count": len(integrity),
        "incomplete_inputs": incomplete,
        "integrity_errors": integrity,
    }
    return readiness, observations


def _band_rows(
    rows: Iterable[Observation], lower: int, upper: int
) -> list[Observation]:
    return [row for row in rows if lower <= row.depth <= upper]


def _distribution(values: Iterable[float | None], n_total: int) -> dict[str, Any]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {
            "available": 0,
            "missing": n_total,
            "sum": None,
            "mean": None,
            "min": None,
            "p05": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "max": None,
        }

    def rounded(value: float | None) -> float | None:
        return round(value, 8) if value is not None else None

    return {
        "available": len(present),
        "missing": n_total - len(present),
        "sum": rounded(math.fsum(present)),
        "mean": rounded(statistics.fmean(present)),
        "min": rounded(min(present)),
        "p05": rounded(percentile(present, 0.05)),
        "p25": rounded(percentile(present, 0.25)),
        "median": rounded(percentile(present, 0.50)),
        "p75": rounded(percentile(present, 0.75)),
        "p95": rounded(percentile(present, 0.95)),
        "max": rounded(max(present)),
    }


def _cell_metrics(rows: Sequence[Observation]) -> dict[str, Any]:
    n = len(rows)
    endpoint = sum(row.status == "ok" for row in rows)
    parsed = sum(row.parsed_prediction is not None for row in rows)
    correct = sum(row.correct for row in rows)
    return {
        "n": n,
        "endpoint_success": rounded_rate(endpoint, n),
        "strict_parse": rounded_rate(parsed, n),
        "strict_accuracy": rounded_rate(correct, n),
        "accuracy_given_strict_parse": rounded_rate(correct, parsed),
        "status_counts": dict(sorted(Counter(row.status for row in rows).items())),
        "finish_reason_counts": dict(
            sorted(Counter(row.finish_reason or "MISSING" for row in rows).items())
        ),
        "raw_completion_tokens": _distribution(
            (row.completion_tokens for row in rows), n
        ),
        "raw_request_latency_seconds": _distribution(
            (row.latency_seconds for row in rows), n
        ),
    }


def _paired_binary(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    if len(a) != len(b):
        raise ValueError("paired binary vectors have different lengths")
    n = len(a)
    a_count = sum(a)
    b_count = sum(b)
    a_negative_b_positive = sum((not left) and right for left, right in zip(a, b))
    a_positive_b_negative = sum(left and (not right) for left, right in zip(a, b))
    return {
        "n": n,
        "a": rounded_rate(a_count, n),
        "b": rounded_rate(b_count, n),
        "delta_b_minus_a": round((b_count - a_count) / n, 8) if n else None,
        "mcnemar": {
            "a_negative_b_positive": a_negative_b_positive,
            "a_positive_b_negative": a_positive_b_negative,
            "discordant": a_negative_b_positive + a_positive_b_negative,
            "exact_two_sided_p": exact_mcnemar_pvalue(
                a_negative_b_positive, a_positive_b_negative
            ),
        },
    }


def _stable_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _interval(values: Sequence[float]) -> list[float] | None:
    lower = percentile(values, 0.025)
    upper = percentile(values, 0.975)
    if lower is None or upper is None:
        return None
    return [round(lower, 8), round(upper, 8)]


def _depth_stratified_cluster_bootstrap(
    pairs: Sequence[tuple[int, str, float]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap base-record clusters within depth strata.

    The current frozen clean subset has one item per base-record cluster.  The
    implementation nevertheless aggregates arbitrary repeated items within a
    base record, making the declared cluster unit explicit and future-proof.
    """

    by_depth_base: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for depth, base_record_id, delta in pairs:
        by_depth_base[depth][base_record_id].append(delta)
    if not by_depth_base:
        raise ValueError("cannot bootstrap an empty paired comparison")
    clusters_by_depth: dict[int, list[tuple[float, int]]] = {}
    for depth, bases in by_depth_base.items():
        clusters_by_depth[depth] = [
            (math.fsum(values), len(values)) for _, values in sorted(bases.items())
        ]
    depths = sorted(clusters_by_depth)
    observed_by_depth = {
        depth: math.fsum(value for value, _ in clusters_by_depth[depth])
        / sum(size for _, size in clusters_by_depth[depth])
        for depth in depths
    }
    total_delta = math.fsum(
        value for clusters in clusters_by_depth.values() for value, _ in clusters
    )
    total_n = sum(size for clusters in clusters_by_depth.values() for _, size in clusters)
    observed_item = total_delta / total_n
    observed_macro = statistics.fmean(observed_by_depth.values())

    rng = random.Random(seed)
    item_samples: list[float] = []
    macro_samples: list[float] = []
    for _ in range(samples):
        sampled_total = 0.0
        sampled_n = 0
        sampled_depths: list[float] = []
        for depth in depths:
            clusters = clusters_by_depth[depth]
            depth_total = 0.0
            depth_n = 0
            for _draw in range(len(clusters)):
                value, size = clusters[rng.randrange(len(clusters))]
                depth_total += value
                depth_n += size
            sampled_total += depth_total
            sampled_n += depth_n
            sampled_depths.append(depth_total / depth_n)
        item_samples.append(sampled_total / sampled_n)
        macro_samples.append(statistics.fmean(sampled_depths))

    return {
        "estimand": "paired_strict_accuracy_delta_b_minus_a",
        "resampling_unit": "base_record_id",
        "strata": "depth",
        "samples": samples,
        "seed": seed,
        "clusters": sum(len(clusters) for clusters in clusters_by_depth.values()),
        "depth_strata": len(depths),
        "observed_item_weighted": round(observed_item, 8),
        "item_weighted_percentile95": _interval(item_samples),
        "observed_macro_depth": round(observed_macro, 8),
        "macro_depth_percentile95": _interval(macro_samples),
    }


def _aligned_pairs(
    a: Mapping[str, Observation],
    b: Mapping[str, Observation],
    lower: int,
    upper: int,
) -> list[tuple[Observation, Observation]]:
    keys_a = {key for key, row in a.items() if lower <= row.depth <= upper}
    keys_b = {key for key, row in b.items() if lower <= row.depth <= upper}
    if keys_a != keys_b:
        raise IntegrityError(
            f"post-gate paired record sets differ: missing_a={sorted(keys_b-keys_a)}, "
            f"missing_b={sorted(keys_a-keys_b)}"
        )
    pairs = [(a[key], b[key]) for key in sorted(keys_a)]
    for left, right in pairs:
        if (
            left.semantic_record_id != right.semantic_record_id
            or left.semantic_sha256 != right.semantic_sha256
            or left.label != right.label
            or left.depth != right.depth
        ):
            raise IntegrityError(
                f"post-gate semantic mismatch for base_record_id={left.base_record_id}"
            )
    return pairs


def _pair_summary(
    pairs: Sequence[tuple[Observation, Observation]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    a_endpoint = [left.status == "ok" for left, _ in pairs]
    b_endpoint = [right.status == "ok" for _, right in pairs]
    a_parse = [left.parsed_prediction is not None for left, _ in pairs]
    b_parse = [right.parsed_prediction is not None for _, right in pairs]
    a_correct = [left.correct for left, _ in pairs]
    b_correct = [right.correct for _, right in pairs]
    both_parsed_pairs = [
        (left, right)
        for left, right in pairs
        if left.parsed_prediction is not None and right.parsed_prediction is not None
    ]
    strict_agree = sum(
        left.parsed_prediction is not None
        and right.parsed_prediction is not None
        and left.parsed_prediction == right.parsed_prediction
        for left, right in pairs
    )
    raw_agree = sum(left.raw_prediction == right.raw_prediction for left, right in pairs)
    correctness_agree = sum(left.correct == right.correct for left, right in pairs)
    n = len(pairs)
    both_n = len(both_parsed_pairs)
    conditional = _paired_binary(
        [left.correct for left, _ in both_parsed_pairs],
        [right.correct for _, right in both_parsed_pairs],
    )
    bootstrap_pairs = [
        (left.depth, left.base_record_id, float(right.correct) - float(left.correct))
        for left, right in pairs
    ]
    return {
        "n": n,
        "endpoint_success": _paired_binary(a_endpoint, b_endpoint),
        "strict_parse": _paired_binary(a_parse, b_parse),
        "strict_accuracy": _paired_binary(a_correct, b_correct),
        "accuracy_given_both_strictly_parsed": {
            "selection_note": (
                "Descriptive paired analysis on the post-protocol subset parsed by both; "
                "not a marginal capability estimand."
            ),
            **conditional,
        },
        "strict_label_prediction_agreement": rounded_rate(strict_agree, n),
        "strict_label_prediction_agreement_given_both_parsed": rounded_rate(
            strict_agree, both_n
        ),
        "raw_completion_exact_agreement": rounded_rate(raw_agree, n),
        "correctness_agreement": rounded_rate(correctness_agree, n),
        "strict_accuracy_delta_bootstrap": _depth_stratified_cluster_bootstrap(
            bootstrap_pairs,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
    }


def compute_analysis(
    observations: Mapping[str, Mapping[str, Mapping[str, Observation]]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cells: dict[str, Any] = {}
    protocol_changes: dict[str, Any] = {}
    graph_linear: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for protocol in PROTOCOLS:
        cells[protocol] = {}
        for view in VIEWS:
            cells[protocol][view] = {}
            all_rows = list(observations[protocol][view].values())
            for band_name, lower, upper in BANDS:
                metrics = _cell_metrics(_band_rows(all_rows, lower, upper))
                cells[protocol][view][band_name] = metrics
                _append_cell_csv(csv_rows, protocol, view, band_name, metrics)

    for protocol_a, protocol_b in PROTOCOL_PAIRS:
        comparison_name = f"{protocol_b}_minus_{protocol_a}"
        protocol_changes[comparison_name] = {
            "protocol_a": protocol_a,
            "protocol_b": protocol_b,
            "estimand_guardrail": (
                "Paired sensitivity to the decoding protocol on frozen prompts; "
                "do not interpret the contrast as a gain in underlying model capability."
            ),
            "views": {},
        }
        for view in VIEWS:
            protocol_changes[comparison_name]["views"][view] = {}
            for band_name, lower, upper in BANDS:
                pairs = _aligned_pairs(
                    observations[protocol_a][view],
                    observations[protocol_b][view],
                    lower,
                    upper,
                )
                summary = _pair_summary(
                    pairs,
                    bootstrap_samples=bootstrap_samples,
                    bootstrap_seed=_stable_seed(
                        bootstrap_seed,
                        f"protocol:{protocol_a}:{protocol_b}:{view}:{band_name}",
                    ),
                )
                protocol_changes[comparison_name]["views"][view][band_name] = summary
                _append_pair_csv(
                    csv_rows,
                    section="protocol_change",
                    comparison=comparison_name,
                    protocol_a=protocol_a,
                    protocol_b=protocol_b,
                    view=view,
                    band=band_name,
                    summary=summary,
                )

    for protocol in PROTOCOLS:
        graph_linear[protocol] = {
            "view_a": "typed_graph",
            "view_b": "linear_trace",
            "bands": {},
        }
        for band_name, lower, upper in BANDS:
            pairs = _aligned_pairs(
                observations[protocol]["typed_graph"],
                observations[protocol]["linear_trace"],
                lower,
                upper,
            )
            summary = _pair_summary(
                pairs,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=_stable_seed(
                    bootstrap_seed, f"view:{protocol}:{band_name}"
                ),
            )
            graph_linear[protocol]["bands"][band_name] = summary
            _append_pair_csv(
                csv_rows,
                section="graph_vs_linear",
                comparison="linear_trace_minus_typed_graph",
                protocol_a=protocol,
                protocol_b=protocol,
                view="typed_graph_vs_linear_trace",
                band=band_name,
                summary=summary,
            )
    return {
        "cells": cells,
        "paired_protocol_changes": protocol_changes,
        "graph_vs_linear_prediction_agreement": graph_linear,
    }, csv_rows


CSV_FIELDS = (
    "section",
    "comparison",
    "protocol",
    "protocol_a",
    "protocol_b",
    "view",
    "band",
    "metric",
    "n",
    "count",
    "total",
    "rate",
    "wilson_low",
    "wilson_high",
    "a_count",
    "b_count",
    "a_rate",
    "b_rate",
    "delta_b_minus_a",
    "a_negative_b_positive",
    "a_positive_b_negative",
    "discordant",
    "mcnemar_exact_two_sided_p",
    "bootstrap_low",
    "bootstrap_high",
    "available",
    "missing",
    "sum",
    "mean",
    "min",
    "p05",
    "p25",
    "median",
    "p75",
    "p95",
    "max",
    "path",
    "sha256",
    "notes",
)


def _append_rate_csv(
    rows: list[dict[str, Any]],
    base: Mapping[str, Any],
    metric: str,
    value: Mapping[str, Any],
) -> None:
    interval = value.get("wilson95")
    rows.append(
        {
            **base,
            "metric": metric,
            "count": value.get("count"),
            "total": value.get("total"),
            "rate": value.get("rate"),
            "wilson_low": interval[0] if interval else None,
            "wilson_high": interval[1] if interval else None,
        }
    )


def _append_cell_csv(
    rows: list[dict[str, Any]],
    protocol: str,
    view: str,
    band: str,
    metrics: Mapping[str, Any],
) -> None:
    base = {
        "section": "cell",
        "protocol": protocol,
        "view": view,
        "band": band,
        "n": metrics["n"],
    }
    for metric in (
        "endpoint_success",
        "strict_parse",
        "strict_accuracy",
        "accuracy_given_strict_parse",
    ):
        _append_rate_csv(rows, base, metric, metrics[metric])
    for metric in ("raw_completion_tokens", "raw_request_latency_seconds"):
        distribution = metrics[metric]
        rows.append({**base, "metric": metric, **distribution})


def _append_pair_csv(
    rows: list[dict[str, Any]],
    *,
    section: str,
    comparison: str,
    protocol_a: str,
    protocol_b: str,
    view: str,
    band: str,
    summary: Mapping[str, Any],
) -> None:
    base = {
        "section": section,
        "comparison": comparison,
        "protocol_a": protocol_a,
        "protocol_b": protocol_b,
        "view": view,
        "band": band,
        "n": summary["n"],
    }
    for metric in ("endpoint_success", "strict_parse", "strict_accuracy"):
        value = summary[metric]
        mcnemar = value["mcnemar"]
        bootstrap = summary["strict_accuracy_delta_bootstrap"] if metric == "strict_accuracy" else {}
        interval = bootstrap.get("item_weighted_percentile95")
        rows.append(
            {
                **base,
                "metric": metric,
                "a_count": value["a"]["count"],
                "b_count": value["b"]["count"],
                "a_rate": value["a"]["rate"],
                "b_rate": value["b"]["rate"],
                "delta_b_minus_a": value["delta_b_minus_a"],
                "a_negative_b_positive": mcnemar["a_negative_b_positive"],
                "a_positive_b_negative": mcnemar["a_positive_b_negative"],
                "discordant": mcnemar["discordant"],
                "mcnemar_exact_two_sided_p": mcnemar["exact_two_sided_p"],
                "bootstrap_low": interval[0] if interval else None,
                "bootstrap_high": interval[1] if interval else None,
            }
        )
    for metric in (
        "strict_label_prediction_agreement",
        "strict_label_prediction_agreement_given_both_parsed",
        "raw_completion_exact_agreement",
        "correctness_agreement",
    ):
        _append_rate_csv(rows, base, metric, summary[metric])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field_name: row.get(field_name) for field_name in CSV_FIELDS})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def analyze(
    config: ComparisonConfig,
    *,
    bootstrap_samples: int = 5_000,
    bootstrap_seed: int = 20_260_718,
    output_json: Path | None = None,
    output_csv: Path | None = None,
) -> dict[str, Any]:
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    readiness, observations = inspect_inputs(config)
    if not readiness["ready"]:
        if readiness["integrity_issue_count"]:
            raise IntegrityError(
                f"decoding-protocol integrity gate failed with "
                f"{readiness['integrity_issue_count']} issue(s)",
                readiness,
            )
        raise InputNotReadyError(
            f"decoding-protocol inputs are incomplete with "
            f"{readiness['incomplete_issue_count']} issue(s)",
            readiness,
        )

    analysis, csv_rows = compute_analysis(
        observations,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
    )
    # Put provenance hashes in the tidy output as well as the JSON artifact.
    for view in VIEWS:
        source = readiness["inputs"]["subsets"][view]
        csv_rows.append(
            {
                "section": "source_hash",
                "view": view,
                "metric": "frozen_subset_sha256",
                "path": source["path"],
                "sha256": source["sha256_snapshot"],
            }
        )
    for protocol in PROTOCOLS:
        for view in VIEWS:
            source = readiness["inputs"]["results"][protocol][view]
            csv_rows.append(
                {
                    "section": "source_hash",
                    "protocol": protocol,
                    "view": view,
                    "metric": "result_snapshot_sha256",
                    "path": source["path"],
                    "sha256": source["sha256_snapshot"],
                }
            )

    if output_csv is not None:
        _atomic_csv(output_csv, csv_rows)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis_scope": {
            "model": readiness["protocol_metadata"]["direct"]["model"],
            "semantic_records_per_protocol_view": config.expected_subset_items,
            "views": list(VIEWS),
            "protocols": list(PROTOCOLS),
            "bands": [
                {"name": name, "depth_min": lower, "depth_max": upper}
                for name, lower, upper in BANDS
            ],
            "interpretation_guardrail": (
                "These paired contrasts estimate sensitivity of observed endpoint, parse, "
                "and strict-label outcomes to decoding protocol on a frozen prompt subset. "
                "They must not be described as changes or gains in underlying model capability."
            ),
        },
        "bootstrap": {
            "samples": bootstrap_samples,
            "base_seed": bootstrap_seed,
            "method": "base_record_id cluster bootstrap stratified by depth",
        },
        "input_readiness_and_provenance": readiness,
        **analysis,
    }
    if output_csv is not None:
        payload["artifacts"] = {
            "tidy_csv": {
                "path": str(output_csv),
                "sha256": _sha256_file(output_csv),
                "rows": len(csv_rows),
            }
        }
    if output_json is not None:
        _atomic_json(output_json, payload)
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    defaults = default_config(root)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subset-typed",
        type=Path,
        default=defaults.subset_paths["typed_graph"],
    )
    parser.add_argument(
        "--subset-linear",
        type=Path,
        default=defaults.subset_paths["linear_trace"],
    )
    for protocol in PROTOCOLS:
        parser.add_argument(
            f"--{protocol}-typed",
            type=Path,
            default=defaults.result_paths[protocol]["typed_graph"],
        )
        parser.add_argument(
            f"--{protocol}-linear",
            type=Path,
            default=defaults.result_paths[protocol]["linear_trace"],
        )
    parser.add_argument("--expected-subset-items", type=int, default=320)
    parser.add_argument("--expected-direct-items", type=int, default=19_200)
    parser.add_argument("--expected-structured-items", type=int, default=3_200)
    parser.add_argument("--expected-native-items", type=int, default=320)
    parser.add_argument("--bootstrap-samples", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_718)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=root / "results/base_gemma_decoding_protocols.json",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=root / "results/base_gemma_decoding_protocols.csv",
    )
    parser.add_argument(
        "--readiness-only",
        action="store_true",
        help="Print the complete input coverage/integrity report without statistics",
    )
    parser.add_argument(
        "--readiness-output",
        type=Path,
        help="Optionally atomically persist the readiness report",
    )
    args = parser.parse_args(argv)
    for field_name in (
        "expected_subset_items",
        "expected_direct_items",
        "expected_structured_items",
        "expected_native_items",
        "bootstrap_samples",
    ):
        if getattr(args, field_name) <= 0:
            parser.error(f"--{field_name.replace('_', '-')} must be positive")
    return args


def _config_from_args(args: argparse.Namespace) -> ComparisonConfig:
    return ComparisonConfig(
        subset_paths={
            "typed_graph": args.subset_typed,
            "linear_trace": args.subset_linear,
        },
        result_paths={
            protocol: {
                "typed_graph": getattr(args, f"{protocol}_typed"),
                "linear_trace": getattr(args, f"{protocol}_linear"),
            }
            for protocol in PROTOCOLS
        },
        expected_subset_items=args.expected_subset_items,
        expected_result_items={
            "direct": args.expected_direct_items,
            "structured": args.expected_structured_items,
            "native": args.expected_native_items,
        },
        expected_depths=(tuple(range(1, 33)) if args.expected_subset_items == 320 else None),
        expected_per_depth=(10 if args.expected_subset_items == 320 else None),
        expected_per_depth_label=(5 if args.expected_subset_items == 320 else None),
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = _config_from_args(args)
    if args.readiness_only:
        readiness, _ = inspect_inputs(config)
        if args.readiness_output is not None:
            _atomic_json(args.readiness_output, readiness)
        print(json.dumps(readiness, ensure_ascii=False, indent=2, sort_keys=True))
        raise SystemExit(0 if readiness["ready"] else 3)
    try:
        payload = analyze(
            config,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            output_json=args.output_json,
            output_csv=args.output_csv,
        )
    except ProtocolComparisonError as exc:
        if exc.readiness is not None:
            if args.readiness_output is not None:
                _atomic_json(args.readiness_output, exc.readiness)
            print(
                json.dumps(exc.readiness, ensure_ascii=False, indent=2, sort_keys=True),
                file=sys.stderr,
            )
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(3) from exc
    if args.readiness_output is not None:
        _atomic_json(
            args.readiness_output,
            payload["input_readiness_and_provenance"],
        )
    print(
        json.dumps(
            {
                "output_json": str(args.output_json),
                "output_csv": str(args.output_csv),
                "semantic_records_per_protocol_view": payload["analysis_scope"][
                    "semantic_records_per_protocol_view"
                ],
                "bootstrap_samples": args.bootstrap_samples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

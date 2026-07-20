#!/usr/bin/env python3
"""Offline fixture tests for the LiveGraph v3 evaluation/statistics harness."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable

from compare_benchmark_v3 import bootstrap_intervals, intersection_gate, paired_tests
from eval_benchmark_v3 import repair_partial_final_line
from livegraph_eval_common import (
    PREDICTION_SCHEMA,
    exact_mcnemar_pvalue,
    ingest_result_files,
    sha256_json,
    source_item,
    strict_label,
    wilson_interval,
)
from summarize_benchmark_v3 import summarize_database


VARIANTS = (
    "clean",
    "edge_order",
    "node_rename",
    "extra_distractors",
    "one_path_edge_flip",
    "edge_delete",
)


def _source(base: str, depth: int, clean_label: str, variant: str) -> Any:
    label = clean_label
    if variant == "one_path_edge_flip":
        label = "FALSE" if clean_label == "TRUE" else "TRUE"
    elif variant == "edge_delete":
        label = "UNKNOWN"
    clean_semantic = sha256_json({"base": base})
    semantic = (
        clean_semantic
        if variant in {"clean", "edge_order"}
        else sha256_json({"base": base, "variant": variant})
    )
    row = {
        "item_id": f"{base}::{variant}::typed_graph",
        "label": label,
        "depth": depth,
        "variant": variant,
        "representation": "typed_graph",
        "base_record_id": base,
        "semantic_record_id": f"{base}::{variant}",
        "semantic_sha256": semantic,
        "base_semantic_sha256": clean_semantic,
        "render_sha256": sha256_json({"render": base, "variant": variant}),
        "messages": [
            {"role": "system", "content": "Return one exact label."},
            {"role": "user", "content": f"fixture {base} {variant}"},
        ],
    }
    return source_item(row, f"fixture:{base}:{variant}")


def _run_identity(name: str) -> tuple[str, str]:
    request_hash = sha256_json({"max_tokens": 8, "temperature": 0, "name": name})
    run_id = sha256_json({"run_name": name, "request": request_hash})
    return run_id, request_hash


def _prediction_record(item: Any, run_name: str, prediction: Any, status: str = "ok") -> Dict[str, Any]:
    run_id, request_hash = _run_identity(run_name)
    return {
        "schema_version": PREDICTION_SCHEMA,
        "run_id": run_id,
        "run_name": run_name,
        "model": f"fixture-{run_name}",
        "request_config_sha256": request_hash,
        **item.identity_fields(),
        "status": status,
        "raw_prediction": prediction,
    }


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _fixture_records(run_name: str) -> list[Dict[str, Any]]:
    predictions_a = {
        ("b1", "clean"): "TRUE",
        ("b1", "edge_order"): "TRUE",
        ("b1", "node_rename"): "FALSE",
        ("b1", "extra_distractors"): "TRUE",
        ("b1", "one_path_edge_flip"): "FALSE",
        ("b1", "edge_delete"): "UNKNOWN",
        ("b2", "clean"): "FALSE because",
        ("b2", "edge_order"): "FALSE",
        ("b2", "node_rename"): "FALSE",
        ("b2", "extra_distractors"): "FALSE",
        ("b2", "one_path_edge_flip"): "TRUE",
        ("b2", "edge_delete"): "UNKNOWN",
    }
    predictions = dict(predictions_a)
    if run_name == "b":
        predictions[("b1", "node_rename")] = "TRUE"  # A wrong, B right.
        predictions[("b2", "edge_order")] = "TRUE"  # A right, B wrong.
        predictions[("b2", "clean")] = "FALSE"  # A wrong, B right.

    rows: list[Dict[str, Any]] = []
    for base, depth, clean_label in (("b1", 1, "TRUE"), ("b2", 2, "FALSE")):
        for variant in VARIANTS:
            item = _source(base, depth, clean_label, variant)
            rows.append(_prediction_record(item, run_name, predictions[(base, variant)]))
    return rows


def test_strict_parser_and_intervals() -> None:
    assert strict_label("TRUE") == "TRUE"
    assert strict_label(" \nFALSE\t") == "FALSE"
    for invalid in ("true", "TRUE.", "answer: TRUE", "TRUE FALSE", "<think>x</think>TRUE", None):
        assert strict_label(invalid) is None
    zero = wilson_interval(0, 10)
    full = wilson_interval(10, 10)
    assert zero is not None and abs(zero[0]) < 1e-12 and 0.277 < zero[1] < 0.278
    assert full is not None and 0.722 < full[0] < 0.723 and abs(full[1] - 1.0) < 1e-12
    assert exact_mcnemar_pvalue(0, 5) == 0.0625
    assert exact_mcnemar_pvalue(1, 1) == 1.0


def test_resume_tail_repair(tmp_path: Path) -> None:
    directory = tmp_path
    complete = directory / "complete.jsonl"
    complete.write_bytes(b'{"ok":true}')
    message = repair_partial_final_line(complete)
    assert message and "newline" in message
    assert complete.read_bytes() == b'{"ok":true}\n'

    truncated = directory / "truncated.jsonl"
    truncated.write_bytes(b'{"ok":true}\n{"broken":')
    message = repair_partial_final_line(truncated)
    assert message and "discarded" in message
    assert truncated.read_bytes() == b'{"ok":true}\n'


def test_summary_compare_and_gates(tmp_path: Path) -> None:
    directory = tmp_path
    path_a = directory / "a.jsonl"
    path_b = directory / "b.jsonl"
    rows_a = _fixture_records("a")
    # Exercise retry deduplication: an error is followed by the successful row.
    first_item = _source("b1", 1, "TRUE", "clean")
    initial_error = _prediction_record(first_item, "a", None, status="error")
    _write_jsonl(path_a, [initial_error, *rows_a])
    _write_jsonl(path_b, _fixture_records("b"))

    connection = sqlite3.connect(directory / "fixture.sqlite3")
    ingestion_a = ingest_result_files(connection, "a", [path_a])
    ingestion_b = ingest_result_files(connection, "b", [path_b])
    assert ingestion_a["duplicate_attempts"] == 1
    assert ingestion_a["distinct_run_items"] == 12
    assert ingestion_b["distinct_run_items"] == 12

    groups = summarize_database(connection, "a", min_pair_overlap=1.0)
    assert len(groups) == 1
    clean_depth = {
        cell["depth"]: cell
        for cell in groups[0]["variant_by_depth"]
        if cell["variant"] == "clean"
    }
    assert clean_depth[1]["strict_accuracy"]["rate"] == 1.0
    assert clean_depth[2]["parse"]["rate"] == 0.0
    edge = groups[0]["paired"]["invariance"]["edge_order"]["overall"]
    assert edge["prediction_invariance"]["count"] == 1
    assert edge["prediction_invariance"]["total"] == 2
    assert edge["prediction_invariance_given_both_parsed"]["rate"] == 1.0
    deletion = groups[0]["paired"]["deletion_unknown"]["overall"]
    assert deletion["deletion_unknown"]["rate"] == 1.0

    gate = intersection_gate(
        connection, "a", "b", min_item_overlap=1.0, min_semantic_overlap=1.0
    )
    assert gate["item_ids"]["intersection"] == 12
    tests = paired_tests(connection, "a", "b")
    assert tests["overall"]["mcnemar"]["a_wrong_b_right"] == 2
    assert tests["overall"]["mcnemar"]["a_right_b_wrong"] == 1
    assert tests["overall"]["accuracy_delta_b_minus_a"] == round(1 / 12, 8)
    first_bootstrap = bootstrap_intervals(connection, "a", "b", samples=100, seed=7)
    second_bootstrap = bootstrap_intervals(connection, "a", "b", samples=100, seed=7)
    assert first_bootstrap == second_bootstrap
    assert first_bootstrap["base_record_cluster_stratified_by_depth"][
        "item_weighted_percentile95"
    ] is not None

    tampered_path = directory / "tampered.jsonl"
    tampered = _fixture_records("tampered")
    tampered[0]["item_sha256"] = "tampered-item-hash"
    _write_jsonl(tampered_path, tampered)
    ingest_result_files(connection, "tampered", [tampered_path])
    try:
        intersection_gate(
            connection,
            "a",
            "tampered",
            min_item_overlap=1.0,
            min_semantic_overlap=1.0,
        )
    except ValueError as exc:
        assert "identity gate failed" in str(exc)
    else:
        raise AssertionError("tampered item identity unexpectedly passed the gate")
    connection.close()


def main() -> None:
    test_strict_parser_and_intervals()
    with tempfile.TemporaryDirectory(prefix="livegraph-eval-test-") as temp_dir:
        directory = Path(temp_dir)
        test_resume_tail_repair(directory)
        test_summary_compare_and_gates(directory)
    print("3 offline fixture test groups passed")


if __name__ == "__main__":
    main()

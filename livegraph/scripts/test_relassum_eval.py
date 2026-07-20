#!/usr/bin/env python3
"""CPU-only fixture tests for the frozen RelAssum v3 evaluation harness."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

from compare_relassum_v3 import cluster_bootstrap_delta, identity_gate, paired_tests
from relassum_eval_common import (
    DATASET_SCHEMA,
    EVAL_MANIFEST_SCHEMA,
    FREEZE_MANIFEST_SCHEMA,
    PREDICTION_SCHEMA,
    atomic_json_write,
    file_sha256,
    ingest_results,
    load_dataset,
    seal_evaluation_manifest,
    sha256_json,
    single_run_metadata,
    strict_task_label,
    validate_evaluation_manifest,
)
from summarize_relassum_v3 import (
    cluster_block_bootstrap,
    metric_tables,
    validate_manifest_against_run,
)


def _dataset_payload() -> Dict[str, Any]:
    return {
        "schema_version": DATASET_SCHEMA,
        "generation": {"model": "fixture-author", "documents": 2},
        "items": [
            {
                "item_id": "rel-1",
                "cluster_id": "doc-1",
                "topic": "topic one",
                "task": "relation",
                "prompt": "Relation prompt one. Answer exactly supports, challenges, refutes, or depends_on.",
                "gold": "supports",
                "label_provenance": {"kind": "fixture"},
            },
            {
                "item_id": "ass-1",
                "cluster_id": "doc-1",
                "topic": "topic one",
                "task": "assumption",
                "prompt": "Assumption prompt one. Answer exactly A, B, C, or D.",
                "gold": "A",
                "label_provenance": {"kind": "fixture"},
            },
            {
                "item_id": "rel-2",
                "cluster_id": "doc-2",
                "topic": "topic two",
                "task": "relation",
                "prompt": "Relation prompt two. Answer exactly supports, challenges, refutes, or depends_on.",
                "gold": "refutes",
                "label_provenance": {"kind": "fixture"},
            },
            {
                "item_id": "ass-2",
                "cluster_id": "doc-2",
                "topic": "topic two",
                "task": "assumption",
                "prompt": "Assumption prompt two. Answer exactly A, B, C, or D.",
                "gold": "D",
                "label_provenance": {"kind": "fixture"},
            },
        ],
    }


def _write_dataset(directory: Path) -> tuple[Path, Path]:
    dataset_path = directory / "relassum_frozen_v3.json"
    atomic_json_write(dataset_path, _dataset_payload())
    freeze_path = directory / "relassum_manifest_v3.json"
    atomic_json_write(
        freeze_path,
        {
            "schema_version": FREEZE_MANIFEST_SCHEMA,
            "frozen_file": dataset_path.name,
            "frozen_sha256": file_sha256(dataset_path),
            "n_items": 4,
        },
    )
    return dataset_path, freeze_path


def _launch_manifest(dataset: Any, run_name: str) -> Dict[str, Any]:
    model_hash = sha256_json({"model": run_name})
    settings_hash = sha256_json({"temperature": 0, "max_tokens": 8, "model": run_name})
    run_id = sha256_json(
        {
            "run_name": run_name,
            "dataset": dataset.file_sha256,
            "model": model_hash,
            "settings": settings_hash,
        }
    )
    return seal_evaluation_manifest(
        {
            "schema_version": EVAL_MANIFEST_SCHEMA,
            "run_id": run_id,
            "run_name": run_name,
            "dataset": {
                "file_sha256": dataset.file_sha256,
                "item_count": len(dataset.items),
                "item_identity_set_sha256": dataset.item_identity_set_sha256,
            },
            "model": {
                "served_name": f"fixture-{run_name}",
                "identity_sha256": model_hash,
            },
            "settings_sha256": settings_hash,
        }
    )


def _record(item: Any, manifest: Mapping[str, Any], prediction: Any, status: str = "ok") -> Dict[str, Any]:
    parsed = strict_task_label(item.task, prediction) if status == "ok" else None
    return {
        "schema_version": PREDICTION_SCHEMA,
        "run_id": manifest["run_id"],
        "run_name": manifest["run_name"],
        "model": manifest["model"]["served_name"],
        "dataset_sha256": manifest["dataset"]["file_sha256"],
        "dataset_item_count": manifest["dataset"]["item_count"],
        "item_identity_set_sha256": manifest["dataset"]["item_identity_set_sha256"],
        "model_identity_sha256": manifest["model"]["identity_sha256"],
        "settings_sha256": manifest["settings_sha256"],
        "evaluation_manifest_sha256": manifest["manifest_sha256"],
        **item.identity_fields(),
        "status": status,
        "raw_prediction": prediction,
        "parsed_prediction": parsed,
        "correct": parsed == item.gold,
        "raw_response_choice": {
            "message": {"content": prediction, "reasoning_content": "fixture reasoning"},
            "finish_reason": "stop",
        },
        "raw_response_message": {
            "content": prediction,
            "reasoning_content": "fixture reasoning",
        },
        "reasoning_content": "fixture reasoning",
        "finish_reason": "stop",
        "usage": {"completion_tokens": 1},
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def test_parser() -> None:
    assert strict_task_label("relation", " supports\n") == "supports"
    assert strict_task_label("assumption", "D") == "D"
    for invalid in ("Supports", "supports.", "answer: supports", "A.", "a", None):
        assert strict_task_label("relation" if invalid not in {"A.", "a"} else "assumption", invalid) is None
    assert strict_task_label("unknown_task", "A") is None


def test_dataset_manifest_results_and_comparison(tmp_path: Path) -> None:
    directory = tmp_path
    dataset_path, freeze_path = _write_dataset(directory)
    dataset = load_dataset(dataset_path, freeze_path)
    assert len(dataset.items) == 4
    assert dataset.cluster_count == 2
    assert dataset.task_counts == {"relation": 2, "assumption": 2}
    # Prompt hashes must cover the exact frozen string, without a wrapper.
    assert dataset.items[0].prompt == _dataset_payload()["items"][0]["prompt"]

    manifest_a = _launch_manifest(dataset, "a")
    manifest_b = _launch_manifest(dataset, "b")
    validate_evaluation_manifest(manifest_a, "fixture-a")
    manifest_a_path = directory / "a.manifest.json"
    manifest_b_path = directory / "b.manifest.json"
    atomic_json_write(manifest_a_path, manifest_a)
    atomic_json_write(manifest_b_path, manifest_b)

    predictions_a = {"rel-1": "supports", "ass-1": "B", "rel-2": "refutes.", "ass-2": "D"}
    predictions_b = {"rel-1": "supports", "ass-1": "A", "rel-2": "refutes", "ass-2": "C"}
    rows_a = [_record(item, manifest_a, predictions_a[item.item_id]) for item in dataset.items]
    rows_b = [_record(item, manifest_b, predictions_b[item.item_id]) for item in dataset.items]
    error_first = _record(dataset.items[0], manifest_a, None, status="error")
    path_a = directory / "a.jsonl"
    path_b = directory / "b.jsonl"
    _write_jsonl(path_a, [error_first, *rows_a])
    _write_jsonl(path_b, rows_b)

    connection = sqlite3.connect(directory / "results.sqlite3")
    ingestion_a = ingest_results(connection, "a", [path_a])
    ingestion_b = ingest_results(connection, "b", [path_b])
    assert ingestion_a["duplicate_attempts"] == 1
    assert ingestion_a["distinct_run_items"] == 4
    assert ingestion_b["distinct_run_items"] == 4
    metadata_a = single_run_metadata(connection, "a")
    metadata_b = single_run_metadata(connection, "b")
    validate_manifest_against_run(manifest_a_path, metadata_a)
    validate_manifest_against_run(manifest_b_path, metadata_b)

    metrics = metric_tables(connection, "a")
    assert metrics["overall"]["strict_accuracy"]["rate"] == 0.5
    assert metrics["overall"]["strict_parse"]["rate"] == 0.75
    bootstrap_a = cluster_block_bootstrap(connection, "a", samples=100, seed=17)
    bootstrap_a_again = cluster_block_bootstrap(connection, "a", samples=100, seed=17)
    assert bootstrap_a == bootstrap_a_again
    assert bootstrap_a["clusters"] == 2

    gate = identity_gate(connection, "a", "b", metadata_a, metadata_b, min_overlap=1.0)
    assert gate["intersection"] == 4
    tests = paired_tests(connection, "a", "b")
    assert tests["overall"]["mcnemar"]["a_wrong_b_right"] == 2
    assert tests["overall"]["mcnemar"]["a_right_b_wrong"] == 1
    assert tests["overall"]["accuracy_delta_b_minus_a"] == 0.25
    comparison_bootstrap = cluster_bootstrap_delta(
        connection, "a", "b", samples=100, seed=23
    )
    assert comparison_bootstrap["clusters"] == 2
    assert comparison_bootstrap["overall"]["percentile95"] is not None

    tampered_rows = [_record(item, _launch_manifest(dataset, "tampered"), predictions_b[item.item_id]) for item in dataset.items]
    tampered_rows[0]["prompt_sha256"] = "tampered-prompt-hash"
    tampered_path = directory / "tampered.jsonl"
    _write_jsonl(tampered_path, tampered_rows)
    ingest_results(connection, "tampered", [tampered_path])
    tampered_meta = single_run_metadata(connection, "tampered")
    try:
        identity_gate(
            connection, "a", "tampered", metadata_a, tampered_meta, min_overlap=1.0
        )
    except ValueError as exc:
        assert "prompt/item identity mismatch" in str(exc)
    else:
        raise AssertionError("tampered prompt identity unexpectedly passed")
    connection.close()

    broken = dict(manifest_a)
    broken["run_name"] = "changed-without-resealing"
    try:
        validate_evaluation_manifest(broken, "broken")
    except ValueError as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("tampered launch manifest unexpectedly passed")


def main() -> None:
    test_parser()
    with tempfile.TemporaryDirectory(prefix="relassum-eval-test-") as temp_dir:
        test_dataset_manifest_results_and_comparison(Path(temp_dir))
    print("2 RelAssum offline fixture test groups passed")


if __name__ == "__main__":
    main()

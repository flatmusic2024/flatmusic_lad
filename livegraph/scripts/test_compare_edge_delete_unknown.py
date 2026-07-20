#!/usr/bin/env python3
"""CPU-only tests for the deletion-only structured-output analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pytest

from compare_edge_delete_unknown import (
    DEFAULT_MODEL,
    DEFAULT_RUN_NAME,
    analyze,
    intended_request_config,
)
from livegraph_eval_common import PREDICTION_SCHEMA, iter_jsonl, sha256_json, source_item


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/edge_delete_unknown_v1/manifest.json"
SUBSETS = {
    "typed_graph": ROOT / "data/edge_delete_unknown_v1/edge_delete_unknown_typed_graph.jsonl",
    "linear_trace": ROOT / "data/edge_delete_unknown_v1/edge_delete_unknown_linear_trace.jsonl",
}
pytestmark = pytest.mark.skipif(
    not MANIFEST.is_file() or not all(path.is_file() for path in SUBSETS.values()),
    reason="frozen edge-deletion subset is unavailable",
)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _prediction_rows(path: Path, representation: str) -> list[dict[str, Any]]:
    request_hash = sha256_json(intended_request_config(DEFAULT_MODEL))
    run_id = sha256_json(
        {
            "schema_version": PREDICTION_SCHEMA,
            "run_name": DEFAULT_RUN_NAME,
            "model": DEFAULT_MODEL,
            "request_config_sha256": request_hash,
        }
    )
    rows = []
    for line_number, row in iter_jsonl(path):
        item = source_item(row, f"{path}:{line_number}")
        # Give linear trace a deterministic 10% error rate while graph is all correct.
        prediction = "TRUE" if representation == "linear_trace" and line_number % 10 == 0 else "UNKNOWN"
        rows.append(
            {
                "schema_version": PREDICTION_SCHEMA,
                "run_id": run_id,
                "run_name": DEFAULT_RUN_NAME,
                "model": DEFAULT_MODEL,
                "request_config_sha256": request_hash,
                **item.identity_fields(),
                "status": "ok",
                "raw_prediction": prediction,
            }
        )
    return rows


def _fixture(tmp_path: Path) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    for representation, subset in SUBSETS.items():
        rows = _prediction_rows(subset, representation)
        if representation == "linear_trace":
            rows.reverse()  # Alignment must use semantic identity, not file position.
        output = tmp_path / f"{representation}.predictions.jsonl"
        _write_jsonl(output, rows)
        outputs[representation] = output
    return outputs


def test_paired_accuracy_ci_and_mcnemar_are_deterministic(tmp_path: Path) -> None:
    outputs = _fixture(tmp_path)
    first = analyze(
        SUBSETS,
        outputs,
        manifest_path=MANIFEST,
        bootstrap_samples=40,
        bootstrap_seed=17,
    )
    second = analyze(
        SUBSETS,
        outputs,
        manifest_path=MANIFEST,
        bootstrap_samples=40,
        bootstrap_seed=17,
    )
    assert first == second
    paired = first["paired_strict_accuracy"]
    assert paired["n"] == 3200
    assert paired["a"]["rate"] == 0.9
    assert paired["b"]["rate"] == 1.0
    assert paired["delta_b_minus_a"] == 0.1
    assert paired["mcnemar"]["a_wrong_b_right"] == 320
    assert paired["mcnemar"]["a_right_b_wrong"] == 0
    assert paired["mcnemar"]["exact_two_sided_p"] < 1e-12
    assert first["coverage"]["strict_parse"]["a"]["rate"] == 1.0
    assert first["coverage"]["strict_parse"]["b"]["rate"] == 1.0


def test_recomputed_source_identity_rejects_tampering(tmp_path: Path) -> None:
    outputs = _fixture(tmp_path)
    typed = outputs["typed_graph"]
    rows = [json.loads(line) for line in typed.read_text(encoding="utf-8").splitlines()]
    rows[0]["item_sha256"] = "0" * 64
    _write_jsonl(typed, rows)
    with pytest.raises(ValueError, match="recomputed source identity mismatch"):
        analyze(SUBSETS, outputs, manifest_path=MANIFEST, bootstrap_samples=2)


def test_parse_coverage_gate_rejects_non_choice_output(tmp_path: Path) -> None:
    outputs = _fixture(tmp_path)
    typed = outputs["typed_graph"]
    rows = [json.loads(line) for line in typed.read_text(encoding="utf-8").splitlines()]
    rows[0]["raw_prediction"] = "UNKNOWN because the path was deleted"
    _write_jsonl(typed, rows)
    with pytest.raises(ValueError, match="parse coverage is incomplete"):
        analyze(SUBSETS, outputs, manifest_path=MANIFEST, bootstrap_samples=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

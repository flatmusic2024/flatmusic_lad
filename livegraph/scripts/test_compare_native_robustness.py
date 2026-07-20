#!/usr/bin/env python3
"""CPU-only tests for native robustness paired statistics and identity gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pytest

from compare_native_robustness import _paired_binary, analyze
from livegraph_eval_common import PREDICTION_SCHEMA, iter_jsonl, sha256_json, source_item


ROOT = Path(__file__).resolve().parents[1]
SUBSETS = {
    "typed_graph": ROOT / "data/native_robustness_v1/native_robustness_typed_graph.jsonl",
    "linear_trace": ROOT / "data/native_robustness_v1/native_robustness_linear_trace.jsonl",
}
pytestmark = pytest.mark.skipif(
    not all(path.is_file() for path in SUBSETS.values()),
    reason="frozen native-robustness subset is unavailable",
)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _prediction_rows(path: Path) -> list[dict[str, Any]]:
    request_hash = sha256_json(
        {"enable_thinking": True, "max_tokens": 8192, "seed": 0, "temperature": 0}
    )
    run_id = sha256_json({"run": "fixture-native-robustness", "request": request_hash})
    rows = []
    for line_number, row in iter_jsonl(path):
        item = source_item(row, f"{path}:{line_number}")
        rows.append(
            {
                "schema_version": PREDICTION_SCHEMA,
                "run_id": run_id,
                "run_name": "fixture-native-robustness",
                "model": "fixture-gemma",
                "request_config_sha256": request_hash,
                **item.identity_fields(),
                "status": "ok",
                "raw_prediction": item.label,
            }
        )
    return rows


def _fixture(tmp_path: Path) -> dict[str, Path]:
    outputs = {}
    for representation, source in SUBSETS.items():
        rows = _prediction_rows(source)
        if representation == "linear_trace":
            rows.reverse()  # Pairing is by semantic identity, never row position.
        output = tmp_path / f"{representation}.predictions.jsonl"
        _write_jsonl(output, rows)
        outputs[representation] = output
    return outputs


def test_exact_mcnemar_orientation() -> None:
    result = _paired_binary([False] * 10, [True] * 10)
    assert result["delta_b_minus_a"] == 1.0
    assert result["mcnemar"]["a_wrong_b_right"] == 10
    assert result["mcnemar"]["a_right_b_wrong"] == 0
    assert result["mcnemar"]["exact_two_sided_p"] == pytest.approx(0.001953125)


def test_end_to_end_all_correct_is_deterministic(tmp_path: Path) -> None:
    outputs = _fixture(tmp_path)
    first = analyze(SUBSETS, outputs, bootstrap_samples=20, bootstrap_seed=17)
    second = analyze(SUBSETS, outputs, bootstrap_samples=20, bootstrap_seed=17)
    assert first == second
    overall = first["overall_graph_vs_linear"]["strict_accuracy"]
    assert overall["n"] == 1920
    assert overall["a"]["rate"] == 1.0
    assert overall["b"]["rate"] == 1.0
    assert overall["delta_b_minus_a"] == 0.0
    assert overall["bootstrap95"]["item_weighted_percentile95"] == [0.0, 0.0]
    for variant, result in first["paired_interventions"].items():
        assert result["difference_in_differences"]["observed_item_weighted"] == 0.0
        for representation in ("typed_graph", "linear_trace"):
            view = result["within_view"][representation]
            assert view["strict_accuracy"]["delta_b_minus_a"] == 0.0
            assert view["relation_consistency"]["rate"] == 1.0, (variant, representation)


def test_recomputed_source_identity_rejects_tampering(tmp_path: Path) -> None:
    outputs = _fixture(tmp_path)
    typed = outputs["typed_graph"]
    rows = [json.loads(line) for line in typed.read_text(encoding="utf-8").splitlines()]
    rows[0]["item_sha256"] = "0" * 64
    _write_jsonl(typed, rows)
    with pytest.raises(ValueError, match="recomputed identity mismatch"):
        analyze(SUBSETS, outputs, bootstrap_samples=2, bootstrap_seed=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

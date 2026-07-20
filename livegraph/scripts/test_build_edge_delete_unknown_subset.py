#!/usr/bin/env python3
"""Offline integrity tests for the frozen full edge-deletion subset."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from build_edge_delete_unknown_subset import (
    DEPTHS,
    EXPECTED_PER_DEPTH,
    EXPECTED_PER_VIEW,
    IDENTICAL_FIELDS,
    REPRESENTATIONS,
    build,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "edge_delete_unknown_v1"
pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "eval_typed_graph.jsonl").is_file()
    or not (OUT / "manifest.json").is_file(),
    reason="generated benchmark and frozen edge-deletion subset are unavailable",
)


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _raw_by_item(path: Path, selected: set[str] | None = None) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    with path.open("rb") as handle:
        for raw in handle:
            row = json.loads(raw)
            item_id = str(row["item_id"])
            if selected is None or item_id in selected:
                result[item_id] = raw
    return result


def test_frozen_rebuild_and_manifest_are_byte_identical() -> None:
    report = build(ROOT, OUT, check=True)
    manifest_path = OUT / "manifest.json"
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == report["manifest_sha256"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["cross_view_contract"]["paired_records"] == EXPECTED_PER_VIEW
    assert manifest["cross_view_contract"]["identical_fields"] == list(IDENTICAL_FIELDS)
    for representation in REPRESENTATIONS:
        source = ROOT / "data" / f"eval_{representation}.jsonl"
        frozen = OUT / f"edge_delete_unknown_{representation}.jsonl"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["sources"][
            representation
        ]["sha256"]
        assert hashlib.sha256(frozen.read_bytes()).hexdigest() == manifest["files"][
            representation
        ]["sha256"]


def test_counts_and_cross_view_semantic_identity() -> None:
    rows_by_view = {
        representation: _load(OUT / f"edge_delete_unknown_{representation}.jsonl")
        for representation in REPRESENTATIONS
    }
    for representation, rows in rows_by_view.items():
        assert len(rows) == EXPECTED_PER_VIEW
        assert len({row["item_id"] for row in rows}) == EXPECTED_PER_VIEW
        assert len({row["base_record_id"] for row in rows}) == EXPECTED_PER_VIEW
        assert {row["representation"] for row in rows} == {representation}
        assert {row["variant"] for row in rows} == {"edge_delete"}
        assert {row["label"] for row in rows} == {"UNKNOWN"}
        assert Counter(row["depth"] for row in rows) == Counter(
            {depth: EXPECTED_PER_DEPTH for depth in DEPTHS}
        )

    graph = rows_by_view["typed_graph"]
    linear = rows_by_view["linear_trace"]
    assert [row["base_record_id"] for row in graph] == [row["base_record_id"] for row in linear]
    for graph_row, linear_row in zip(graph, linear):
        assert all(graph_row[field] == linear_row[field] for field in IDENTICAL_FIELDS)


def test_every_frozen_record_is_an_unmodified_source_line() -> None:
    for representation in REPRESENTATIONS:
        frozen = OUT / f"edge_delete_unknown_{representation}.jsonl"
        frozen_raw = _raw_by_item(frozen)
        source = ROOT / "data" / f"eval_{representation}.jsonl"
        source_raw = _raw_by_item(source, set(frozen_raw))
        assert source_raw.keys() == frozen_raw.keys()
        assert source_raw == frozen_raw


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))

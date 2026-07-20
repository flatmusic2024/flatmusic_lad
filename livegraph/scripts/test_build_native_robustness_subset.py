#!/usr/bin/env python3
"""Offline integrity tests for the frozen native robustness subset."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from build_native_robustness_subset import (
    BINARY_VARIANTS,
    DEPTHS,
    EXPECTED_PER_VARIANT,
    EXPECTED_PER_VIEW,
    REPRESENTATIONS,
    VARIANTS,
    build,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "native_robustness_v1"
pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "eval_typed_graph.jsonl").is_file()
    or not (OUT / "manifest.json").is_file(),
    reason="generated benchmark and frozen native-robustness subset are unavailable",
)


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _raw_by_item(path: Path, selected: set[str] | None = None) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    with path.open("rb") as handle:
        for raw in handle:
            row = json.loads(raw)
            item_id = str(row["item_id"])
            if selected is None or item_id in selected:
                found[item_id] = raw
    return found


def test_frozen_rebuild_is_byte_identical_and_hash_bound() -> None:
    report = build(ROOT, OUT, check=True)
    manifest_path = OUT / "manifest.json"
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == report["manifest_sha256"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for representation in REPRESENTATIONS:
        path = OUT / f"native_robustness_{representation}.jsonl"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["files"][representation][
            "sha256"
        ]
        source = ROOT / "data" / f"eval_{representation}.jsonl"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["sources"][representation][
            "sha256"
        ]


def test_counts_semantic_pairing_and_clean_overlap() -> None:
    by_rep = {
        representation: _load(OUT / f"native_robustness_{representation}.jsonl")
        for representation in REPRESENTATIONS
    }
    indexed: dict[str, dict[tuple[str, str], dict]] = {}
    for representation, rows in by_rep.items():
        assert len(rows) == EXPECTED_PER_VIEW
        assert len({row["item_id"] for row in rows}) == EXPECTED_PER_VIEW
        assert Counter(row["variant"] for row in rows) == Counter(
            {variant: EXPECTED_PER_VARIANT for variant in VARIANTS}
        )
        indexed[representation] = {
            (row["base_record_id"], row["variant"]): row for row in rows
        }
        clean_bases = {row["base_record_id"] for row in rows if row["variant"] == "clean"}
        assert len(clean_bases) == EXPECTED_PER_VARIANT
        for variant in VARIANTS:
            variant_rows = [row for row in rows if row["variant"] == variant]
            assert {row["base_record_id"] for row in variant_rows} == clean_bases
            assert Counter(row["depth"] for row in variant_rows) == Counter(
                {depth: 10 for depth in DEPTHS}
            )
            if variant in BINARY_VARIANTS:
                assert Counter((row["depth"], row["label"]) for row in variant_rows) == Counter(
                    {(depth, label): 5 for depth in DEPTHS for label in ("TRUE", "FALSE")}
                )
            else:
                assert Counter((row["depth"], row["label"]) for row in variant_rows) == Counter(
                    {(depth, "UNKNOWN"): 10 for depth in DEPTHS}
                )

    graph_keys = set(indexed["typed_graph"])
    assert graph_keys == set(indexed["linear_trace"])
    identical = (
        "base_record_id",
        "base_semantic_sha256",
        "depth",
        "label",
        "record_seed",
        "semantic_record_id",
        "semantic_sha256",
        "variant",
        "variant_seed",
    )
    for key in graph_keys:
        graph = indexed["typed_graph"][key]
        linear = indexed["linear_trace"][key]
        assert all(graph[field] == linear[field] for field in identical)


def test_selected_lines_are_unmodified_source_lines() -> None:
    for representation in REPRESENTATIONS:
        output = OUT / f"native_robustness_{representation}.jsonl"
        selected_raw = _raw_by_item(output)
        source = ROOT / "data" / f"eval_{representation}.jsonl"
        source_raw = _raw_by_item(source, set(selected_raw))
        assert source_raw.keys() == selected_raw.keys()
        assert source_raw == selected_raw


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))

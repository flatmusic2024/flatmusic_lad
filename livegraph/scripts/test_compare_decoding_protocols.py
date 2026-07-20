#!/usr/bin/env python3
"""Offline fixture tests for the decoding-protocol sensitivity comparator."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from compare_decoding_protocols import (
    ComparisonConfig,
    InputNotReadyError,
    IntegrityError,
    analyze,
    inspect_inputs,
)
from livegraph_eval_common import PREDICTION_SCHEMA, sha256_json, source_item, strict_label


VIEWS = ("typed_graph", "linear_trace")
PROTOCOLS = ("direct", "structured", "native")
BASES = (
    ("b01", 1, "TRUE"),
    ("b10", 10, "FALSE"),
    ("b11", 11, "TRUE"),
    ("b32", 32, "FALSE"),
)
PREDICTIONS = {
    ("direct", "typed_graph"): ("TRUE", "FALSE because", "FALSE", "FALSE"),
    ("direct", "linear_trace"): ("TRUE", "FALSE", "TRUE", "FALSE"),
    ("structured", "typed_graph"): ("TRUE", "FALSE", "TRUE", "TRUE"),
    ("structured", "linear_trace"): ("TRUE", "TRUE", "TRUE", "TRUE"),
    ("native", "typed_graph"): ("TRUE", "FALSE", "TRUE", "FALSE"),
    ("native", "linear_trace"): ("TRUE", "FALSE", "FALSE", "FALSE"),
}


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _source_row(view: str, base: str, depth: int, label: str) -> dict[str, Any]:
    semantic = sha256_json({"base": base, "depth": depth, "label": label})
    return {
        "item_id": f"{base}::clean::{view}",
        "label": label,
        "depth": depth,
        "variant": "clean",
        "representation": view,
        "base_record_id": base,
        "semantic_record_id": f"{base}::clean",
        "semantic_sha256": semantic,
        "base_semantic_sha256": semantic,
        "render_sha256": sha256_json({"view": view, "base": base}),
        "messages": [
            {"role": "system", "content": "Return one exact label."},
            {"role": "user", "content": f"fixture {view} {base}"},
        ],
    }


def _result_row(
    item: Any,
    protocol: str,
    prediction: str,
    index: int,
) -> dict[str, Any]:
    request_hash = sha256_json({"fixture_protocol": protocol})
    parsed = strict_label(prediction)
    token_base = {"direct": 2, "structured": 3, "native": 100}[protocol]
    return {
        "schema_version": PREDICTION_SCHEMA,
        "run_id": sha256_json({"run": protocol}),
        "run_name": f"fixture-base-{protocol}",
        "model": "fixture-gemma-base",
        "endpoint": "http://fixture.invalid/v1/chat/completions",
        "request_config_sha256": request_hash,
        **item.identity_fields(),
        "status": "ok",
        "raw_prediction": prediction,
        "parsed_prediction": parsed,
        "correct": parsed == item.label,
        "finish_reason": "stop",
        "usage": {"completion_tokens": token_base + index},
        "latency_seconds": float(token_base + index) / 10.0,
    }


def build_fixture(root: Path) -> ComparisonConfig:
    subset_paths: dict[str, Path] = {}
    result_paths: dict[str, dict[str, Path]] = {protocol: {} for protocol in PROTOCOLS}
    items: dict[str, list[Any]] = {}
    for view in VIEWS:
        source_rows = [_source_row(view, *base) for base in BASES]
        subset_path = root / "data" / f"subset_{view}.jsonl"
        _write_jsonl(subset_path, source_rows)
        subset_paths[view] = subset_path
        items[view] = [
            source_item(row, f"fixture:{view}:{row['item_id']}") for row in source_rows
        ]

    for protocol in PROTOCOLS:
        for view in VIEWS:
            rows = [
                _result_row(item, protocol, PREDICTIONS[(protocol, view)][index], index)
                for index, item in enumerate(items[view])
            ]
            # Pairing must use frozen identities, never row position.
            if protocol == "structured" and view == "linear_trace":
                rows.reverse()
            path = root / "results" / f"{protocol}_{view}.jsonl"
            _write_jsonl(path, rows)
            result_paths[protocol][view] = path

    return ComparisonConfig(
        subset_paths=subset_paths,
        result_paths=result_paths,
        expected_subset_items=4,
        expected_result_items={protocol: 4 for protocol in PROTOCOLS},
        expected_depths=None,
        expected_per_depth=None,
        expected_per_depth_label=None,
    )


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class DecodingProtocolComparatorFixtureTest(unittest.TestCase):
    def test_structured_full_shard_may_include_nonselected_variants(self) -> None:
        with tempfile.TemporaryDirectory(prefix="decoding-protocol-superset-") as temporary:
            root = Path(temporary)
            config = build_fixture(root)
            for view in VIEWS:
                path = config.result_paths["structured"][view]
                rows = _load_rows(path)
                extra = dict(rows[0])
                extra["item_id"] = f"nonselected::{view}::edge_order"
                extra["variant"] = "edge_order"
                rows.append(extra)
                _write_jsonl(path, rows)
            config = replace(
                config,
                expected_result_items={"direct": 4, "structured": 5, "native": 4},
            )

            readiness, observations = inspect_inputs(config)
            self.assertTrue(readiness["ready"])
            self.assertEqual(readiness["integrity_errors"], [])
            self.assertEqual(
                readiness["inputs"]["results"]["structured"]["typed_graph"][
                    "variant_attempt_counts"
                ],
                {"clean": 4, "edge_order": 1},
            )
            self.assertEqual(len(observations["structured"]["typed_graph"]), 4)

    def test_selected_structured_variant_is_still_identity_checked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="decoding-protocol-selected-variant-") as temporary:
            root = Path(temporary)
            config = build_fixture(root)
            path = config.result_paths["structured"]["typed_graph"]
            rows = _load_rows(path)
            rows[0]["variant"] = "edge_order"
            _write_jsonl(path, rows)

            readiness, _ = inspect_inputs(config)
            self.assertFalse(readiness["ready"])
            self.assertIn(
                "recomputed identity gate failed",
                "\n".join(issue["message"] for issue in readiness["integrity_errors"]),
            )

    def test_complete_analysis_metrics_bootstrap_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="decoding-protocol-fixture-") as temporary:
            root = Path(temporary)
            config = build_fixture(root)
            output_json = root / "output" / "comparison.json"
            output_csv = root / "output" / "comparison.csv"
            payload = analyze(
                config,
                bootstrap_samples=200,
                bootstrap_seed=17,
                output_json=output_json,
                output_csv=output_csv,
            )
            self.assertTrue(payload["input_readiness_and_provenance"]["ready"])
            direct_graph_id = payload["cells"]["direct"]["typed_graph"]["id_1_10"]
            self.assertEqual(direct_graph_id["n"], 2)
            self.assertEqual(direct_graph_id["endpoint_success"]["rate"], 1.0)
            self.assertEqual(direct_graph_id["strict_parse"]["rate"], 0.5)
            self.assertEqual(direct_graph_id["strict_accuracy"]["rate"], 0.5)
            self.assertEqual(
                direct_graph_id["accuracy_given_strict_parse"]["rate"], 1.0
            )

            change = payload["paired_protocol_changes"]["structured_minus_direct"][
                "views"
            ]["typed_graph"]["all_1_32"]
            self.assertEqual(
                change["strict_accuracy"]["mcnemar"]["a_negative_b_positive"], 2
            )
            self.assertEqual(
                change["strict_accuracy"]["mcnemar"]["a_positive_b_negative"], 1
            )
            self.assertEqual(
                change["strict_accuracy_delta_bootstrap"]["resampling_unit"],
                "base_record_id",
            )
            self.assertEqual(
                change["strict_accuracy_delta_bootstrap"]["strata"], "depth"
            )

            agreement = payload["graph_vs_linear_prediction_agreement"]["direct"][
                "bands"
            ]["all_1_32"]
            self.assertEqual(
                agreement["strict_label_prediction_agreement"]["count"], 2
            )
            native_tokens = payload["cells"]["native"]["typed_graph"]["all_1_32"][
                "raw_completion_tokens"
            ]
            self.assertEqual(native_tokens["available"], 4)
            self.assertEqual(native_tokens["mean"], 101.5)

            self.assertTrue(output_json.is_file())
            self.assertTrue(output_csv.is_file())
            self.assertGreater(payload["artifacts"]["tidy_csv"]["rows"], 100)
            csv_text = output_csv.read_text(encoding="utf-8")
            self.assertIn("source_hash", csv_text)
            self.assertIn("mcnemar_exact_two_sided_p", csv_text.splitlines()[0])

            second = analyze(
                config,
                bootstrap_samples=200,
                bootstrap_seed=17,
            )
            self.assertEqual(
                payload["paired_protocol_changes"], second["paired_protocol_changes"]
            )

    def test_recomputed_selected_identity_rejects_tampering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="decoding-protocol-tamper-") as temporary:
            root = Path(temporary)
            config = build_fixture(root)
            target = config.result_paths["native"]["typed_graph"]
            rows = _load_rows(target)
            rows[0]["item_sha256"] = "0" * 64
            _write_jsonl(target, rows)

            readiness, _ = inspect_inputs(config)
            self.assertFalse(readiness["ready"])
            self.assertGreater(readiness["integrity_issue_count"], 0)
            messages = "\n".join(issue["message"] for issue in readiness["integrity_errors"])
            self.assertIn("recomputed identity gate failed", messages)
            with self.assertRaises(IntegrityError):
                analyze(config, bootstrap_samples=10, bootstrap_seed=1)

    def test_readiness_precisely_lists_incomplete_native_record(self) -> None:
        with tempfile.TemporaryDirectory(prefix="decoding-protocol-incomplete-") as temporary:
            root = Path(temporary)
            config = build_fixture(root)
            target = config.result_paths["native"]["linear_trace"]
            rows = _load_rows(target)
            removed_item_id = rows[-1]["item_id"]
            _write_jsonl(target, rows[:-1])

            readiness, _ = inspect_inputs(config)
            self.assertFalse(readiness["ready"])
            self.assertEqual(readiness["integrity_issue_count"], 0)
            result_report = readiness["inputs"]["results"]["native"]["linear_trace"]
            self.assertEqual(result_report["observed_total_unique_items"], 3)
            self.assertEqual(result_report["selected_missing_count"], 1)
            self.assertEqual(result_report["selected_missing_item_ids"], [removed_item_id])
            exact_issue = next(
                issue
                for issue in readiness["incomplete_inputs"]
                if issue["code"] == "selected_semantic_records_missing"
                and issue["input"] == "results.native.linear_trace"
            )
            self.assertEqual(exact_issue["missing_count"], 1)
            self.assertEqual(exact_issue["missing_item_ids"], [removed_item_id])
            self.assertEqual(exact_issue["path"], str(target))
            with self.assertRaises(InputNotReadyError):
                analyze(config, bootstrap_samples=10, bootstrap_seed=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

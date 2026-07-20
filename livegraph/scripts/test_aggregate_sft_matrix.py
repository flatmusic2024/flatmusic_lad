#!/usr/bin/env python3
"""Offline fixture tests for the matched three-seed SFT matrix aggregator."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterable, Mapping

from aggregate_sft_matrix import (
    AggregationError,
    BANDS,
    FULL_VARIANTS,
    MissingInputsError,
    PERTURBATIONS,
    REPRESENTATIONS,
    SEEDS,
    aggregate,
)
from livegraph_eval_common import PREDICTION_SCHEMA, sha256_json, source_item


BASES = (
    ("b01", 1, "TRUE"),
    ("b10", 10, "FALSE"),
    ("b11", 11, "TRUE"),
    ("b32", 32, "FALSE"),
)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _variant_label(clean_label: str, variant: str) -> str:
    if variant == "one_path_edge_flip":
        return "FALSE" if clean_label == "TRUE" else "TRUE"
    if variant == "edge_delete":
        return "UNKNOWN"
    return clean_label


def _source_row(
    representation: str,
    base_record_id: str,
    depth: int,
    clean_label: str,
    variant: str,
) -> dict[str, Any]:
    label = _variant_label(clean_label, variant)
    base_semantic_sha256 = sha256_json(
        {"fixture_base": base_record_id, "clean_label": clean_label}
    )
    if variant in {"clean", "edge_order", "node_rename", "extra_distractors"}:
        semantic_sha256 = base_semantic_sha256
        semantic_record_id = f"{base_record_id}::clean-semantic"
    else:
        semantic_sha256 = sha256_json(
            {"fixture_base": base_record_id, "variant": variant, "label": label}
        )
        semantic_record_id = f"{base_record_id}::{variant}"
    return {
        "item_id": f"{base_record_id}::{variant}::{representation}",
        "label": label,
        "depth": depth,
        "variant": variant,
        "representation": representation,
        "base_record_id": base_record_id,
        "semantic_record_id": semantic_record_id,
        "semantic_sha256": semantic_sha256,
        "base_semantic_sha256": base_semantic_sha256,
        "render_sha256": sha256_json(
            {
                "fixture_render": representation,
                "base": base_record_id,
                "variant": variant,
            }
        ),
        "messages": [
            {"role": "system", "content": "Return exactly TRUE, FALSE, or UNKNOWN."},
            {
                "role": "user",
                "content": f"fixture {representation} {base_record_id} {variant}",
            },
        ],
    }


def _wrong_label(label: str) -> str:
    return "FALSE" if label == "TRUE" else "TRUE"


CORRECT_PREFIX_COUNTS: dict[tuple[int, str, str], int] = {
    (11, "typed_graph", "typed_graph"): 4,
    (11, "linear_trace", "typed_graph"): 2,
    (11, "typed_graph", "linear_trace"): 3,
    (11, "linear_trace", "linear_trace"): 1,
    (23, "typed_graph", "typed_graph"): 3,
    (23, "linear_trace", "typed_graph"): 1,
    (23, "typed_graph", "linear_trace"): 2,
    (23, "linear_trace", "linear_trace"): 2,
    (37, "typed_graph", "typed_graph"): 2,
    (37, "linear_trace", "typed_graph"): 2,
    (37, "typed_graph", "linear_trace"): 4,
    (37, "linear_trace", "linear_trace"): 1,
}


def _clean_prediction(
    seed: int,
    train_representation: str,
    eval_representation: str,
    base_index: int,
    gold: str,
) -> str:
    correct_prefix = CORRECT_PREFIX_COUNTS[(seed, train_representation, eval_representation)]
    return gold if base_index < correct_prefix else _wrong_label(gold)


def _prediction_record(
    item: Any,
    *,
    seed: int,
    train_representation: str,
    raw_prediction: str,
) -> dict[str, Any]:
    run_name = f"fixture_{train_representation}_seed{seed}"
    request_hash = sha256_json(
        {"checkpoint": run_name, "temperature": 0, "max_tokens": 8}
    )
    return {
        "schema_version": PREDICTION_SCHEMA,
        "run_id": sha256_json({"run_name": run_name, "request": request_hash}),
        "run_name": run_name,
        "model": f"fixture-model-{train_representation}-seed{seed}",
        "request_config_sha256": request_hash,
        **item.identity_fields(),
        "status": "ok",
        "raw_prediction": raw_prediction,
    }


def _line_count(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(block.count(b"\n") for block in iter(lambda: handle.read(65536), b""))


def build_fixture(root: Path) -> tuple[Path, Path, Path]:
    data_dir = root / "data"
    results_dir = root / "results"
    output_dir = root / "output"
    data_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)

    source_rows: dict[str, list[dict[str, Any]]] = {}
    source_items: dict[tuple[str, str, str], Any] = {}
    file_entries: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        rows = [
            _source_row(representation, base, depth, label, variant)
            for base, depth, label in BASES
            for variant in FULL_VARIANTS
        ]
        source_rows[representation] = rows
        for row in rows:
            item = source_item(row, f"fixture:{representation}:{row['item_id']}")
            source_items[(representation, item.base_record_id, item.variant)] = item
        source_path = data_dir / f"eval_{representation}.jsonl"
        _write_jsonl(source_path, rows)
        file_entries.append(
            {
                "path": f"data/eval_{representation}.jsonl",
                "bytes": source_path.stat().st_size,
                "lines": _line_count(source_path),
                "sha256": _sha256_file(source_path),
            }
        )

    manifest = {
        "schema_version": "fixture.v1",
        "dataset": "livegraph-sft-matrix-fixture",
        "representations": list(REPRESENTATIONS),
        "variants": list(FULL_VARIANTS),
        "files": file_entries,
        "paired_representation_contract": {
            "budget_mismatches": 0,
            "semantic_or_label_mismatches": 0,
        },
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    base_index = {base: index for index, (base, _, _) in enumerate(BASES)}
    for train_representation in REPRESENTATIONS:
        for seed in SEEDS:
            scope = "full" if seed == 11 else "clean"
            variants = FULL_VARIANTS if seed == 11 else ("clean",)
            for eval_representation in REPRESENTATIONS:
                clean_predictions: dict[str, str] = {}
                for base, _, clean_gold in BASES:
                    clean_predictions[base] = _clean_prediction(
                        seed,
                        train_representation,
                        eval_representation,
                        base_index[base],
                        clean_gold,
                    )
                predictions: list[dict[str, Any]] = []
                for base, _, _ in BASES:
                    for variant in variants:
                        item = source_items[(eval_representation, base, variant)]
                        clean_prediction = clean_predictions[base]
                        if variant == "clean":
                            raw_prediction = clean_prediction
                        elif variant == "edge_order":
                            raw_prediction = clean_prediction
                        elif variant == "node_rename":
                            raw_prediction = item.label
                        elif variant == "extra_distractors":
                            raw_prediction = _wrong_label(item.label)
                        elif variant == "one_path_edge_flip":
                            raw_prediction = (
                                "FALSE" if clean_prediction == "TRUE" else "TRUE"
                            )
                        else:
                            raw_prediction = "UNKNOWN"
                        predictions.append(
                            _prediction_record(
                                item,
                                seed=seed,
                                train_representation=train_representation,
                                raw_prediction=raw_prediction,
                            )
                        )
                # One intentionally reversed file proves that pairing is by identity, not row order.
                if (
                    train_representation == "linear_trace"
                    and seed == 23
                    and eval_representation == "typed_graph"
                ):
                    predictions.reverse()
                result_path = results_dir / (
                    f"{train_representation}_seed{seed}_{scope}_"
                    f"{eval_representation}.predictions.jsonl"
                )
                _write_jsonl(result_path, predictions)
    return results_dir, manifest_path, output_dir


class SftMatrixAggregatorFixtureTest(unittest.TestCase):
    def test_success_determinism_and_publication_artifacts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sft-matrix-fixture-") as temporary:
            root = Path(temporary)
            results_dir, manifest_path, output_dir = build_fixture(root)
            result = aggregate(
                results_dir=results_dir,
                manifest_path=manifest_path,
                output_dir=output_dir,
                bootstrap_replicates=200,
                bootstrap_seed=314159,
            )
            self.assertEqual(result["mode"], "aggregate")
            summary = json.loads((output_dir / "sft_matrix_summary.json").read_text())
            self.assertEqual(set(summary["matrix_accuracy"]), {band[0] for band in BANDS})
            all_contrasts = summary["factorial_contrasts"]["all_1_32"]
            self.assertEqual(all_contrasts["hierarchy"]["top_level"], "training seed")
            self.assertTrue(all_contrasts["shared_item_resample_across_selected_seeds"])
            self.assertIn("crossed seed-by-item", all_contrasts["method"])
            self.assertIn("training_representation_main_effect", all_contrasts["contrasts"])
            self.assertIn("eval_representation_main_effect__typed_minus_linear", all_contrasts["contrasts"])
            self.assertIn("train_by_eval_interaction", all_contrasts["contrasts"])
            self.assertIn("matched_render_advantage", all_contrasts["contrasts"])
            interaction = all_contrasts["contrasts"]["train_by_eval_interaction"]["seed_mean"]
            matched = all_contrasts["contrasts"]["matched_render_advantage"]["seed_mean"]
            self.assertAlmostEqual(matched, interaction / 2.0)
            self.assertEqual(
                set(summary["seed11_robustness"]["cells"].values().__iter__().__next__()),
                set(PERTURBATIONS),
            )

            for filename in (
                "sft_matrix_depth_curves.pdf",
                "sft_matrix_robustness_seed11.pdf",
            ):
                payload = (output_dir / filename).read_bytes()
                self.assertTrue(payload.startswith(b"%PDF"), filename)
            for filename in (
                "sft_matrix_depth_curves.png",
                "sft_matrix_robustness_seed11.png",
            ):
                payload = (output_dir / filename).read_bytes()
                self.assertTrue(payload.startswith(b"\x89PNG\r\n\x1a\n"), filename)

            artifacts = json.loads(
                (output_dir / "sft_matrix_artifact_manifest.json").read_text()
            )
            for figure_name, source in artifacts["figure_sources"].items():
                source_path = output_dir / source["source_csv"]
                self.assertEqual(source["source_csv_sha256"], _sha256_file(source_path), figure_name)

            second_output = root / "second-output"
            aggregate(
                results_dir=results_dir,
                manifest_path=manifest_path,
                output_dir=second_output,
                bootstrap_replicates=200,
                bootstrap_seed=314159,
                skip_figures=True,
            )
            second_summary = json.loads(
                (second_output / "sft_matrix_summary.json").read_text()
            )
            self.assertEqual(
                summary["factorial_contrasts"], second_summary["factorial_contrasts"]
            )

    def test_clean_endpoint_decomposition_counts_unparsed_as_strictly_wrong(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sft-matrix-parse-") as temporary:
            root = Path(temporary)
            results_dir, manifest_path, output_dir = build_fixture(root)
            target = results_dir / "typed_graph_seed23_clean_typed_graph.predictions.jsonl"
            rows = [json.loads(line) for line in target.read_text().splitlines()]
            # b01 was initially a correct exact label.  An explanatory answer is an
            # endpoint success but deliberately fails the registered strict parser.
            rows[0]["raw_prediction"] = "The answer is TRUE."
            _write_jsonl(target, rows)

            aggregate(
                results_dir=results_dir,
                manifest_path=manifest_path,
                output_dir=output_dir,
                bootstrap_replicates=20,
                bootstrap_seed=271828,
                skip_figures=True,
            )
            summary = json.loads((output_dir / "sft_matrix_summary.json").read_text())
            cell = summary["matrix_accuracy"]["all_1_32"]["cells"][
                "train_typed_graph__eval_typed_graph"
            ]
            seed23 = cell["per_seed"]["23"]
            self.assertEqual(seed23["n"], 4)
            self.assertEqual(seed23["parsed"], 3)
            self.assertEqual(seed23["correct"], 2)
            self.assertEqual(seed23["parse_rate"], 0.75)
            self.assertEqual(seed23["accuracy"], 0.5)
            self.assertAlmostEqual(seed23["accuracy_given_parse"], 2 / 3, places=8)

            decomposition = cell["endpoint_decomposition_across_seeds"]
            self.assertEqual(
                decomposition["strict_parse_rate"]["by_seed"],
                {"11": 1.0, "23": 0.75, "37": 1.0},
            )
            self.assertEqual(
                decomposition["accuracy_given_parse"]["defined_seeds"],
                [11, 23, 37],
            )

    def test_recomputed_identity_hash_rejects_tampering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sft-matrix-tamper-") as temporary:
            root = Path(temporary)
            results_dir, manifest_path, output_dir = build_fixture(root)
            target = results_dir / "typed_graph_seed23_clean_typed_graph.predictions.jsonl"
            rows = [json.loads(line) for line in target.read_text().splitlines()]
            rows[0]["item_sha256"] = "0" * 64
            _write_jsonl(target, rows)
            with self.assertRaisesRegex(AggregationError, "identity gate failed"):
                aggregate(
                    results_dir=results_dir,
                    manifest_path=manifest_path,
                    output_dir=output_dir,
                    bootstrap_replicates=10,
                    bootstrap_seed=1,
                    check_inputs=True,
                )

    def test_missing_input_lists_exact_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sft-matrix-missing-") as temporary:
            root = Path(temporary)
            results_dir, manifest_path, output_dir = build_fixture(root)
            target = results_dir / "linear_trace_seed37_clean_linear_trace.predictions.jsonl"
            target.unlink()
            with self.assertRaises(MissingInputsError) as raised:
                aggregate(
                    results_dir=results_dir,
                    manifest_path=manifest_path,
                    output_dir=output_dir,
                    bootstrap_replicates=10,
                    bootstrap_seed=1,
                    check_inputs=True,
                )
            message = str(raised.exception)
            self.assertIn("missing 1 of 12", message)
            self.assertIn(str(target), message)


if __name__ == "__main__":
    unittest.main(verbosity=2)

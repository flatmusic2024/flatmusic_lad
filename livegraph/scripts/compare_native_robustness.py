#!/usr/bin/env python3
"""Validate and compare paired native-thinking robustness predictions.

The primary estimands are graph-minus-linear strict accuracy, clean-to-variant
changes within each representation, and their paired difference-in-differences.
All joins use frozen semantic identities. Confidence intervals use a fixed-seed
base-record cluster bootstrap stratified by depth; McNemar tests are exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from build_native_robustness_subset import (
    DEPTHS,
    EXPECTED_PER_VARIANT,
    EXPECTED_PER_VIEW,
    REPRESENTATIONS,
    VARIANTS,
)
from livegraph_eval_common import (
    PREDICTION_SCHEMA,
    exact_mcnemar_pvalue,
    iter_jsonl,
    percentile,
    rounded_rate,
    source_item,
    strict_label,
)


SCHEMA_VERSION = "livegraph.native_robustness_comparison.v1"
INVARIANT_VARIANTS = ("edge_order", "node_rename", "extra_distractors")
INTERVENTION_VARIANTS = VARIANTS[1:]


@dataclass(frozen=True)
class Observation:
    item_id: str
    base_record_id: str
    semantic_record_id: str
    semantic_sha256: str
    base_semantic_sha256: str
    representation: str
    variant: str
    depth: int
    label: str
    parsed_prediction: str | None
    correct: bool


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _interval(values: Sequence[float]) -> list[float] | None:
    lower = percentile(values, 0.025)
    upper = percentile(values, 0.975)
    if lower is None or upper is None:
        return None
    return [round(lower, 8), round(upper, 8)]


def _bootstrap(
    effects: Sequence[tuple[int, str, float]],
    *,
    samples: int,
    seed: int,
    estimand: str,
) -> dict[str, Any]:
    by_depth_base: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for depth, base_record_id, effect in effects:
        by_depth_base[depth][base_record_id].append(float(effect))
    if not by_depth_base:
        raise ValueError("cannot bootstrap an empty paired effect")
    if sorted(by_depth_base) != list(DEPTHS):
        raise ValueError(f"bootstrap depth strata differ from 1--32: {sorted(by_depth_base)}")

    clusters: dict[int, list[tuple[float, int]]] = {
        depth: [
            (math.fsum(values), len(values)) for _, values in sorted(base_values.items())
        ]
        for depth, base_values in by_depth_base.items()
    }
    observed_by_depth = {
        depth: math.fsum(value for value, _ in cells) / sum(size for _, size in cells)
        for depth, cells in clusters.items()
    }
    observed_total = math.fsum(value for cells in clusters.values() for value, _ in cells)
    observed_n = sum(size for cells in clusters.values() for _, size in cells)
    observed = observed_total / observed_n
    observed_macro = statistics.fmean(observed_by_depth.values())

    rng = random.Random(seed)
    item_samples: list[float] = []
    macro_samples: list[float] = []
    for _ in range(samples):
        sampled_total = 0.0
        sampled_n = 0
        sampled_depth_effects: list[float] = []
        for depth in DEPTHS:
            depth_cells = clusters[depth]
            depth_total = 0.0
            depth_n = 0
            for _draw in range(len(depth_cells)):
                value, size = depth_cells[rng.randrange(len(depth_cells))]
                depth_total += value
                depth_n += size
            sampled_total += depth_total
            sampled_n += depth_n
            sampled_depth_effects.append(depth_total / depth_n)
        item_samples.append(sampled_total / sampled_n)
        macro_samples.append(statistics.fmean(sampled_depth_effects))
    return {
        "estimand": estimand,
        "resampling_unit": "base_record_id",
        "strata": "depth",
        "samples": samples,
        "seed": seed,
        "clusters": sum(len(cells) for cells in clusters.values()),
        "depth_strata": len(clusters),
        "observed_item_weighted": round(observed, 8),
        "item_weighted_percentile95": _interval(item_samples),
        "observed_macro_depth": round(observed_macro, 8),
        "macro_depth_percentile95": _interval(macro_samples),
    }


def _paired_binary(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    if len(a) != len(b) or not a:
        raise ValueError("paired binary vectors must have equal positive length")
    a_count = sum(a)
    b_count = sum(b)
    a_wrong_b_right = sum((not left) and right for left, right in zip(a, b))
    a_right_b_wrong = sum(left and (not right) for left, right in zip(a, b))
    return {
        "n": len(a),
        "a": rounded_rate(a_count, len(a)),
        "b": rounded_rate(b_count, len(b)),
        "delta_b_minus_a": round((b_count - a_count) / len(a), 8),
        "mcnemar": {
            "a_wrong_b_right": a_wrong_b_right,
            "a_right_b_wrong": a_right_b_wrong,
            "discordant": a_wrong_b_right + a_right_b_wrong,
            "exact_two_sided_p": exact_mcnemar_pvalue(a_wrong_b_right, a_right_b_wrong),
        },
    }


def _load_sources(path: Path, representation: str) -> dict[str, Any]:
    items: dict[str, Any] = {}
    counts: Counter[str] = Counter()
    for line_number, row in iter_jsonl(path):
        item = source_item(row, f"{path}:{line_number}")
        if item.representation != representation:
            raise ValueError(
                f"{path}:{line_number}: expected representation {representation}, "
                f"got {item.representation}"
            )
        if item.item_id in items:
            raise ValueError(f"{path}:{line_number}: duplicate item_id {item.item_id}")
        items[item.item_id] = item
        counts[item.variant] += 1
    expected = Counter({variant: EXPECTED_PER_VARIANT for variant in VARIANTS})
    if len(items) != EXPECTED_PER_VIEW or counts != expected:
        raise ValueError(f"{path}: frozen source shape mismatch n={len(items)}, variants={counts}")
    return items


def _identity_mismatches(row: Mapping[str, Any], expected: Any) -> list[str]:
    expected_fields = expected.identity_fields()
    return [field for field, value in expected_fields.items() if row.get(field) != value]


def _load_predictions(
    path: Path, sources: Mapping[str, Any]
) -> tuple[dict[str, Observation], dict[str, str], dict[str, Any]]:
    retained: dict[str, Mapping[str, Any]] = {}
    duplicate_attempts = 0
    for line_number, row in iter_jsonl(path):
        context = f"{path}:{line_number}"
        if row.get("schema_version") != PREDICTION_SCHEMA:
            raise ValueError(f"{context}: invalid prediction schema")
        item_id = row.get("item_id")
        if not isinstance(item_id, str) or item_id not in sources:
            raise ValueError(f"{context}: prediction is outside frozen subset: {item_id!r}")
        mismatches = _identity_mismatches(row, sources[item_id])
        if mismatches:
            raise ValueError(f"{context}: recomputed identity mismatch: {mismatches}")
        status = row.get("status")
        if status not in {"ok", "error"}:
            raise ValueError(f"{context}: status must be ok/error")
        prior = retained.get(item_id)
        if prior is not None:
            duplicate_attempts += 1
            for field in ("run_id", "run_name", "model", "request_config_sha256"):
                if prior.get(field) != row.get(field):
                    raise ValueError(f"{context}: retry metadata differs for {item_id}/{field}")
            if prior.get("status") == "ok" and status == "error":
                continue
        retained[item_id] = row

    missing = sorted(set(sources) - set(retained))
    errors = sorted(item_id for item_id, row in retained.items() if row.get("status") != "ok")
    if missing or errors:
        raise ValueError(
            f"{path}: incomplete successful result set; missing={len(missing)} "
            f"errors={len(errors)} examples={(missing + errors)[:5]}"
        )
    metadata_rows = {
        (
            str(row.get("run_id")),
            str(row.get("run_name")),
            str(row.get("model")),
            str(row.get("request_config_sha256")),
        )
        for row in retained.values()
    }
    for item_id, row in retained.items():
        for field in ("run_id", "run_name", "model", "request_config_sha256"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"{path}: {item_id} has invalid run metadata field {field}")
    if len(metadata_rows) != 1:
        raise ValueError(f"{path}: expected one run metadata tuple, found {metadata_rows}")
    run_id, run_name, model, request_hash = metadata_rows.pop()

    observations: dict[str, Observation] = {}
    for item_id, row in retained.items():
        item = sources[item_id]
        parsed = strict_label(row.get("raw_prediction"))
        observation = Observation(
            item_id=item_id,
            base_record_id=item.base_record_id,
            semantic_record_id=item.semantic_record_id,
            semantic_sha256=item.semantic_sha256,
            base_semantic_sha256=item.base_semantic_sha256,
            representation=item.representation,
            variant=item.variant,
            depth=item.depth,
            label=item.label,
            parsed_prediction=parsed,
            correct=parsed == item.label,
        )
        if observation.semantic_record_id in observations:
            raise ValueError(f"{path}: duplicate semantic_record_id {observation.semantic_record_id}")
        observations[observation.semantic_record_id] = observation
    return (
        observations,
        {
            "run_id": run_id,
            "run_name": run_name,
            "model": model,
            "request_config_sha256": request_hash,
        },
        {"rows": len(retained) + duplicate_attempts, "unique_items": len(retained), "duplicate_attempts": duplicate_attempts},
    )


def _align_views(
    graph: Mapping[str, Observation], linear: Mapping[str, Observation]
) -> list[tuple[Observation, Observation]]:
    if graph.keys() != linear.keys():
        raise ValueError(
            f"cross-view semantic IDs differ: graph_only={sorted(graph.keys()-linear.keys())[:5]}, "
            f"linear_only={sorted(linear.keys()-graph.keys())[:5]}"
        )
    pairs = [(graph[key], linear[key]) for key in sorted(graph)]
    for graph_row, linear_row in pairs:
        mismatches = [
            field
            for field in (
                "base_record_id",
                "semantic_record_id",
                "semantic_sha256",
                "base_semantic_sha256",
                "variant",
                "depth",
                "label",
            )
            if getattr(graph_row, field) != getattr(linear_row, field)
        ]
        if mismatches:
            raise ValueError(
                f"cross-view frozen identity mismatch {graph_row.semantic_record_id}: {mismatches}"
            )
    return pairs


def _view_index(rows: Iterable[Observation]) -> dict[tuple[str, str], Observation]:
    result = {(row.base_record_id, row.variant): row for row in rows}
    if len(result) != EXPECTED_PER_VIEW:
        raise ValueError("view does not have one row per base_record_id/variant")
    return result


def _prediction_relation(clean: Observation, variant: Observation) -> dict[str, Any]:
    both_parsed = clean.parsed_prediction is not None and variant.parsed_prediction is not None
    if variant.variant in INVARIANT_VARIANTS:
        relation = "same"
        consistent = both_parsed and clean.parsed_prediction == variant.parsed_prediction
    elif variant.variant == "one_path_edge_flip":
        relation = "binary_flip"
        consistent = (
            clean.parsed_prediction in {"TRUE", "FALSE"}
            and variant.parsed_prediction in {"TRUE", "FALSE"}
            and clean.parsed_prediction != variant.parsed_prediction
        )
    elif variant.variant == "edge_delete":
        relation = "deletion_unknown"
        consistent = variant.parsed_prediction == "UNKNOWN"
    else:
        raise ValueError(f"unexpected intervention variant {variant.variant}")
    return {"relation": relation, "both_parsed": both_parsed, "consistent": bool(consistent)}


def analyze(
    subset_paths: Mapping[str, Path],
    result_paths: Mapping[str, Path],
    *,
    bootstrap_samples: int = 5_000,
    bootstrap_seed: int = 20_260_718,
) -> dict[str, Any]:
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    sources = {
        representation: _load_sources(subset_paths[representation], representation)
        for representation in REPRESENTATIONS
    }
    loaded = {
        representation: _load_predictions(result_paths[representation], sources[representation])
        for representation in REPRESENTATIONS
    }
    observations = {representation: loaded[representation][0] for representation in REPRESENTATIONS}
    metadata = {representation: loaded[representation][1] for representation in REPRESENTATIONS}
    if metadata["typed_graph"] != metadata["linear_trace"]:
        raise ValueError(f"cross-view run metadata mismatch: {metadata}")
    pairs = _align_views(observations["typed_graph"], observations["linear_trace"])
    by_variant = {
        variant: [pair for pair in pairs if pair[0].variant == variant] for variant in VARIANTS
    }
    if any(len(cells) != EXPECTED_PER_VARIANT for cells in by_variant.values()):
        raise ValueError("cross-view variant counts are incomplete")

    def graph_minus_linear(
        selected: Sequence[tuple[Observation, Observation]], key: str
    ) -> dict[str, Any]:
        # _paired_binary reports b-a, so a=linear and b=graph.
        correctness = _paired_binary(
            [linear.correct for _, linear in selected],
            [graph.correct for graph, _ in selected],
        )
        parse = _paired_binary(
            [linear.parsed_prediction is not None for _, linear in selected],
            [graph.parsed_prediction is not None for graph, _ in selected],
        )
        prediction_agreement = sum(
            graph.parsed_prediction is not None
            and linear.parsed_prediction is not None
            and graph.parsed_prediction == linear.parsed_prediction
            for graph, linear in selected
        )
        effects = [
            (graph.depth, graph.base_record_id, float(graph.correct) - float(linear.correct))
            for graph, linear in selected
        ]
        correctness["labels"] = {"a": "linear_trace", "b": "typed_graph"}
        correctness["bootstrap95"] = _bootstrap(
            effects,
            samples=bootstrap_samples,
            seed=_stable_seed(bootstrap_seed, f"graph-minus-linear:{key}"),
            estimand="strict_accuracy_delta_typed_graph_minus_linear_trace",
        )
        parse["labels"] = {"a": "linear_trace", "b": "typed_graph"}
        return {
            "strict_accuracy": correctness,
            "strict_parse": parse,
            "strict_label_prediction_agreement": rounded_rate(prediction_agreement, len(selected)),
        }

    graph_rows = list(observations["typed_graph"].values())
    linear_rows = list(observations["linear_trace"].values())
    view_indexes = {
        "typed_graph": _view_index(graph_rows),
        "linear_trace": _view_index(linear_rows),
    }
    intervention_results: dict[str, Any] = {}
    for variant in INTERVENTION_VARIANTS:
        per_view: dict[str, Any] = {}
        for representation in REPRESENTATIONS:
            index = view_indexes[representation]
            bases = sorted(base_id for base_id, cell_variant in index if cell_variant == "clean")
            clean_rows = [index[(base_id, "clean")] for base_id in bases]
            variant_rows = [index[(base_id, variant)] for base_id in bases]
            paired = _paired_binary(
                [row.correct for row in clean_rows], [row.correct for row in variant_rows]
            )
            paired["labels"] = {"a": "clean", "b": variant}
            paired["bootstrap95"] = _bootstrap(
                [
                    (
                        clean.depth,
                        clean.base_record_id,
                        float(changed.correct) - float(clean.correct),
                    )
                    for clean, changed in zip(clean_rows, variant_rows)
                ],
                samples=bootstrap_samples,
                seed=_stable_seed(bootstrap_seed, f"intervention:{representation}:{variant}"),
                estimand=f"strict_accuracy_delta_{variant}_minus_clean",
            )
            relations = [
                _prediction_relation(clean, changed)
                for clean, changed in zip(clean_rows, variant_rows)
            ]
            both_parsed = sum(cell["both_parsed"] for cell in relations)
            consistent = sum(cell["consistent"] for cell in relations)
            consistent_and_both_parsed = sum(
                cell["consistent"] and cell["both_parsed"] for cell in relations
            )
            per_view[representation] = {
                "strict_accuracy": paired,
                "prediction_relation": relations[0]["relation"],
                "both_parsed": rounded_rate(both_parsed, len(relations)),
                "relation_consistency": rounded_rate(consistent, len(relations)),
                "relation_consistency_given_both_parsed": rounded_rate(
                    consistent_and_both_parsed, both_parsed
                ),
            }

        graph_index = view_indexes["typed_graph"]
        linear_index = view_indexes["linear_trace"]
        bases = sorted(base_id for base_id, cell_variant in graph_index if cell_variant == "clean")
        did_effects = []
        for base_id in bases:
            graph_clean = graph_index[(base_id, "clean")]
            graph_variant = graph_index[(base_id, variant)]
            linear_clean = linear_index[(base_id, "clean")]
            linear_variant = linear_index[(base_id, variant)]
            effect = (
                float(graph_variant.correct)
                - float(graph_clean.correct)
                - float(linear_variant.correct)
                + float(linear_clean.correct)
            )
            did_effects.append((graph_clean.depth, base_id, effect))
        intervention_results[variant] = {
            "within_view": per_view,
            "difference_in_differences": _bootstrap(
                did_effects,
                samples=bootstrap_samples,
                seed=_stable_seed(bootstrap_seed, f"difference-in-differences:{variant}"),
                estimand=(
                    f"({variant}-clean)_typed_graph_minus_({variant}-clean)_linear_trace"
                ),
            ),
        }

    provenance = {
        "subsets": {
            representation: {
                "path": str(subset_paths[representation]),
                "sha256": _sha256_file(subset_paths[representation]),
                "items": len(sources[representation]),
            }
            for representation in REPRESENTATIONS
        },
        "predictions": {
            representation: {
                "path": str(result_paths[representation]),
                "sha256": _sha256_file(result_paths[representation]),
                **loaded[representation][2],
            }
            for representation in REPRESENTATIONS
        },
        "run": metadata["typed_graph"],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_scope": {
            "semantic_base_records": EXPECTED_PER_VARIANT,
            "records_per_variant_per_view": EXPECTED_PER_VARIANT,
            "variants": list(VARIANTS),
            "views": list(REPRESENTATIONS),
            "decoding": "native thinking, temperature=0, max_tokens=8192",
            "interpretation_guardrail": (
                "These paired estimates describe robustness of observed endpoint strict-label "
                "outcomes under frozen prompt interventions; they are not independent model runs."
            ),
            "inference_guardrail": (
                "Variant-specific McNemar tests have one paired outcome per base record. The "
                "overall McNemar table repeats each base across six variants and is descriptive; "
                "use its base-record-cluster bootstrap interval for overall inference."
            ),
        },
        "bootstrap": {
            "samples": bootstrap_samples,
            "base_seed": bootstrap_seed,
            "method": "base_record_id cluster bootstrap stratified by depth",
        },
        "provenance": provenance,
        "overall_graph_vs_linear": graph_minus_linear(pairs, "all"),
        "graph_vs_linear_by_variant": {
            variant: graph_minus_linear(by_variant[variant], variant) for variant in VARIANTS
        },
        "paired_interventions": intervention_results,
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subset-typed",
        type=Path,
        default=root / "data/native_robustness_v1/native_robustness_typed_graph.jsonl",
    )
    parser.add_argument(
        "--subset-linear",
        type=Path,
        default=root / "data/native_robustness_v1/native_robustness_linear_trace.jsonl",
    )
    parser.add_argument(
        "--predictions-typed",
        type=Path,
        default=root / "results/base_gemma_native_robustness_typed_graph.predictions.jsonl",
    )
    parser.add_argument(
        "--predictions-linear",
        type=Path,
        default=root / "results/base_gemma_native_robustness_linear_trace.predictions.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results/base_gemma_native_robustness.comparison.json",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_718)
    args = parser.parse_args(argv)
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    payload = analyze(
        {"typed_graph": args.subset_typed, "linear_trace": args.subset_linear},
        {"typed_graph": args.predictions_typed, "linear_trace": args.predictions_linear},
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    _atomic_json(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": _sha256_file(args.output),
                "overall_graph_minus_linear": payload["overall_graph_vs_linear"][
                    "strict_accuracy"
                ]["delta_b_minus_a"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

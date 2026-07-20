#!/usr/bin/env python3
"""Validate and compare paired DeepSeek edge-deletion UNKNOWN predictions.

The analysis fails closed unless both frozen views have complete successful
coverage, every response parses as one of the three strict labels, and the run
metadata matches the intended ternary structured-output request.  The primary
estimate is strict accuracy for typed graph minus linear trace.  Its interval
uses a fixed-seed, depth-stratified paired bootstrap; the paired binary test is
the exact two-sided McNemar test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sqlite3
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from build_edge_delete_unknown_subset import (
    DEPTHS,
    EXPECTED_PER_DEPTH,
    EXPECTED_PER_VIEW,
    LABEL,
    REPRESENTATIONS,
    SCHEMA_VERSION as SUBSET_SCHEMA_VERSION,
    VARIANT,
)
from livegraph_eval_common import (
    PREDICTION_SCHEMA,
    exact_mcnemar_pvalue,
    ingest_result_files,
    iter_jsonl,
    percentile,
    rounded_rate,
    sha256_json,
    single_run_metadata,
    source_item,
)


SCHEMA_VERSION = "livegraph.edge_delete_unknown_comparison.v1"
DEFAULT_MODEL = "deepseek-v4-pro-local"
DEFAULT_RUN_NAME = "deepseek-v4-pro-edge-delete-unknown-structured-v1"
STRUCTURED_CHOICES = ("TRUE", "FALSE", "UNKNOWN")


@dataclass(frozen=True)
class Observation:
    item_id: str
    base_record_id: str
    semantic_record_id: str
    semantic_sha256: str
    base_semantic_sha256: str
    representation: str
    depth: int
    label: str
    parsed_prediction: str
    correct: bool


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def intended_request_config(model: str) -> dict[str, Any]:
    """Return the exact request configuration hashed by eval_benchmark_v3.py."""

    return {
        "model": model,
        "max_tokens": 8,
        "temperature": 0.0,
        "seed": None,
        "chat_template_kwargs": {"enable_thinking": False},
        "request_extra": {"structured_outputs": {"choice": list(STRUCTURED_CHOICES)}},
    }


def _load_manifest(manifest_path: Path, subset_paths: Mapping[str, Path]) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != SUBSET_SCHEMA_VERSION:
        raise ValueError(f"{manifest_path}: unexpected subset manifest schema")
    files = payload.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"{manifest_path}: files must be an object")
    for representation in REPRESENTATIONS:
        metadata = files.get(representation)
        if not isinstance(metadata, dict):
            raise ValueError(f"{manifest_path}: missing files.{representation}")
        path = subset_paths[representation]
        if metadata.get("n") != EXPECTED_PER_VIEW:
            raise ValueError(f"{manifest_path}: unexpected count for {representation}")
        observed_hash = _sha256_file(path)
        if metadata.get("sha256") != observed_hash:
            raise ValueError(
                f"{path}: hash {observed_hash} differs from frozen manifest "
                f"{metadata.get('sha256')}"
            )
    cross_view = payload.get("cross_view_contract")
    if not isinstance(cross_view, dict) or cross_view.get("paired_records") != EXPECTED_PER_VIEW:
        raise ValueError(f"{manifest_path}: incomplete cross-view contract")
    if cross_view.get("identical_fields_verified") is not True:
        raise ValueError(f"{manifest_path}: cross-view identity is not verified")
    return payload


def _load_sources(path: Path, representation: str) -> dict[str, Any]:
    sources: dict[str, Any] = {}
    depth_counts: Counter[int] = Counter()
    for line_number, row in iter_jsonl(path):
        item = source_item(row, f"{path}:{line_number}")
        if item.representation != representation:
            raise ValueError(f"{path}:{line_number}: representation mismatch")
        if item.variant != VARIANT or item.label != LABEL:
            raise ValueError(
                f"{path}:{line_number}: expected {VARIANT}/{LABEL}, got "
                f"{item.variant}/{item.label}"
            )
        if item.item_id in sources:
            raise ValueError(f"{path}:{line_number}: duplicate item_id {item.item_id!r}")
        sources[item.item_id] = item
        depth_counts[item.depth] += 1
    if len(sources) != EXPECTED_PER_VIEW:
        raise ValueError(f"{path}: expected {EXPECTED_PER_VIEW} items, got {len(sources)}")
    expected = Counter({depth: EXPECTED_PER_DEPTH for depth in DEPTHS})
    if depth_counts != expected:
        raise ValueError(f"{path}: depth counts are not 100 for every depth 1--32")
    if len({item.base_record_id for item in sources.values()}) != EXPECTED_PER_VIEW:
        raise ValueError(f"{path}: base_record_id values are not unique")
    return sources


def _load_predictions(
    path: Path,
    sources: Mapping[str, Any],
    representation: str,
    *,
    expected_model: str,
    expected_run_name: str,
    require_all_parsed: bool,
) -> tuple[dict[str, Observation], dict[str, str], dict[str, int]]:
    expected_config_hash = sha256_json(intended_request_config(expected_model))
    with tempfile.TemporaryDirectory(prefix="edge-delete-unknown-results-") as temporary:
        connection = sqlite3.connect(Path(temporary) / "results.sqlite3")
        ingest = ingest_result_files(connection, "predictions", [path])
        metadata = single_run_metadata(connection, "predictions")
        if metadata["model"] != expected_model:
            raise ValueError(
                f"{path}: model={metadata['model']!r}, expected {expected_model!r}"
            )
        if metadata["run_name"] != expected_run_name:
            raise ValueError(
                f"{path}: run_name={metadata['run_name']!r}, expected {expected_run_name!r}"
            )
        if metadata["request_config_sha256"] != expected_config_hash:
            raise ValueError(
                f"{path}: request config hash does not match thinking-off/max8/ternary-choice"
            )
        rows = connection.execute(
            """
            SELECT item_id,item_sha256,messages_sha256,label,depth,variant,representation,
                   base_record_id,semantic_record_id,semantic_sha256,base_semantic_sha256,
                   render_sha256,status,parsed_prediction,correct
            FROM predictions ORDER BY item_id
            """
        ).fetchall()
        connection.close()

    if len(rows) != EXPECTED_PER_VIEW:
        raise ValueError(f"{path}: expected {EXPECTED_PER_VIEW} distinct results, got {len(rows)}")
    observations: dict[str, Observation] = {}
    unparsed: list[str] = []
    for values in rows:
        (
            item_id,
            item_sha256,
            messages_sha256,
            label,
            depth,
            variant,
            observed_representation,
            base_record_id,
            semantic_record_id,
            semantic_sha256,
            base_semantic_sha256,
            render_sha256,
            status,
            parsed_prediction,
            correct,
        ) = values
        source = sources.get(item_id)
        if source is None:
            raise ValueError(f"{path}: result item {item_id!r} is absent from frozen input")
        result_identity = {
            "item_id": item_id,
            "item_sha256": item_sha256,
            "messages_sha256": messages_sha256,
            "label": label,
            "depth": depth,
            "variant": variant,
            "representation": observed_representation,
            "base_record_id": base_record_id,
            "semantic_record_id": semantic_record_id,
            "semantic_sha256": semantic_sha256,
            "base_semantic_sha256": base_semantic_sha256,
            "render_sha256": render_sha256,
        }
        expected_identity = source.identity_fields()
        mismatches = [
            key for key, value in expected_identity.items() if result_identity.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                f"{path}: recomputed source identity mismatch for {item_id}: {mismatches}"
            )
        if status != "ok":
            raise ValueError(f"{path}: non-success result remains for {item_id}: {status}")
        if observed_representation != representation:
            raise ValueError(f"{path}: result representation mismatch for {item_id}")
        if parsed_prediction not in STRUCTURED_CHOICES:
            unparsed.append(item_id)
            # A placeholder keeps the type total; the parse gate below fails before return.
            parsed_value = ""
        else:
            parsed_value = str(parsed_prediction)
        observations[str(item_id)] = Observation(
            item_id=str(item_id),
            base_record_id=str(base_record_id),
            semantic_record_id=str(semantic_record_id),
            semantic_sha256=str(semantic_sha256),
            base_semantic_sha256=str(base_semantic_sha256),
            representation=str(observed_representation),
            depth=int(depth),
            label=str(label),
            parsed_prediction=parsed_value,
            correct=bool(correct),
        )
    if require_all_parsed and unparsed:
        raise ValueError(
            f"{path}: structured-output parse coverage is incomplete: "
            f"{EXPECTED_PER_VIEW-len(unparsed)}/{EXPECTED_PER_VIEW}; first={unparsed[:5]}"
        )
    return observations, metadata, ingest


def _pair_views(
    graph: Mapping[str, Observation], linear: Mapping[str, Observation]
) -> list[tuple[Observation, Observation]]:
    graph_by_base = {row.base_record_id: row for row in graph.values()}
    linear_by_base = {row.base_record_id: row for row in linear.values()}
    if set(graph_by_base) != set(linear_by_base):
        raise ValueError("prediction views do not cover the same base_record_ids")
    pairs = []
    for base_id in sorted(graph_by_base):
        graph_row = graph_by_base[base_id]
        linear_row = linear_by_base[base_id]
        shared = (
            "base_record_id",
            "semantic_record_id",
            "semantic_sha256",
            "base_semantic_sha256",
            "depth",
            "label",
        )
        mismatches = [field for field in shared if getattr(graph_row, field) != getattr(linear_row, field)]
        if mismatches:
            raise ValueError(f"cross-view result identity mismatch for {base_id}: {mismatches}")
        pairs.append((graph_row, linear_row))
    return pairs


def _paired_summary(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    if len(a) != len(b) or not a:
        raise ValueError("paired vectors must have equal positive length")
    a_wrong_b_right = sum((not left) and right for left, right in zip(a, b))
    a_right_b_wrong = sum(left and (not right) for left, right in zip(a, b))
    return {
        "n": len(a),
        "a": rounded_rate(sum(a), len(a)),
        "b": rounded_rate(sum(b), len(b)),
        "delta_b_minus_a": round((sum(b) - sum(a)) / len(a), 8),
        "mcnemar": {
            "a_wrong_b_right": a_wrong_b_right,
            "a_right_b_wrong": a_right_b_wrong,
            "discordant": a_wrong_b_right + a_right_b_wrong,
            "exact_two_sided_p": round(
                exact_mcnemar_pvalue(a_wrong_b_right, a_right_b_wrong), 12
            ),
        },
    }


def _paired_bootstrap(
    pairs: Sequence[tuple[Observation, Observation]], *, samples: int, seed: int
) -> dict[str, Any]:
    effects_by_depth: dict[int, list[float]] = defaultdict(list)
    for graph, linear in pairs:
        effects_by_depth[graph.depth].append(float(graph.correct) - float(linear.correct))
    if set(effects_by_depth) != set(DEPTHS):
        raise ValueError("paired bootstrap does not contain every depth stratum")
    if any(len(effects_by_depth[depth]) != EXPECTED_PER_DEPTH for depth in DEPTHS):
        raise ValueError("paired bootstrap depth strata are not balanced at 100 records")
    observed = sum(value for values in effects_by_depth.values() for value in values) / len(pairs)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for depth in DEPTHS:
            values = effects_by_depth[depth]
            for _draw in range(len(values)):
                total += values[rng.randrange(len(values))]
                count += 1
        draws.append(total / count)
    lower = percentile(draws, 0.025)
    upper = percentile(draws, 0.975)
    assert lower is not None and upper is not None
    return {
        "estimand": "strict_accuracy_typed_graph_minus_linear_trace",
        "resampling_unit": "paired base_record_id",
        "strata": "depth",
        "samples": samples,
        "seed": seed,
        "observed": round(observed, 8),
        "percentile95": [round(lower, 8), round(upper, 8)],
    }


def analyze(
    subset_paths: Mapping[str, Path],
    result_paths: Mapping[str, Path],
    *,
    manifest_path: Path,
    expected_model: str = DEFAULT_MODEL,
    expected_run_name: str = DEFAULT_RUN_NAME,
    bootstrap_samples: int = 5_000,
    bootstrap_seed: int = 20_260_718,
    require_all_parsed: bool = True,
) -> dict[str, Any]:
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    manifest = _load_manifest(manifest_path, subset_paths)
    sources = {
        representation: _load_sources(subset_paths[representation], representation)
        for representation in REPRESENTATIONS
    }
    loaded = {
        representation: _load_predictions(
            result_paths[representation],
            sources[representation],
            representation,
            expected_model=expected_model,
            expected_run_name=expected_run_name,
            require_all_parsed=require_all_parsed,
        )
        for representation in REPRESENTATIONS
    }
    metadata = {representation: loaded[representation][1] for representation in REPRESENTATIONS}
    if metadata["typed_graph"] != metadata["linear_trace"]:
        raise ValueError(f"cross-view run metadata mismatch: {metadata}")
    pairs = _pair_views(loaded["typed_graph"][0], loaded["linear_trace"][0])

    # _paired_summary returns b-a: a is linear and b is typed graph.
    accuracy = _paired_summary(
        [linear.correct for _, linear in pairs],
        [graph.correct for graph, _ in pairs],
    )
    accuracy["labels"] = {"a": "linear_trace", "b": "typed_graph"}
    accuracy["paired_bootstrap95"] = _paired_bootstrap(
        pairs, samples=bootstrap_samples, seed=bootstrap_seed
    )
    parsed = _paired_summary(
        [linear.parsed_prediction in STRUCTURED_CHOICES for _, linear in pairs],
        [graph.parsed_prediction in STRUCTURED_CHOICES for graph, _ in pairs],
    )
    parsed["labels"] = {"a": "linear_trace", "b": "typed_graph"}

    by_depth: dict[str, Any] = {}
    for depth in DEPTHS:
        selected = [(graph, linear) for graph, linear in pairs if graph.depth == depth]
        depth_result = _paired_summary(
            [linear.correct for _, linear in selected],
            [graph.correct for graph, _ in selected],
        )
        depth_result["labels"] = {"a": "linear_trace", "b": "typed_graph"}
        by_depth[str(depth)] = depth_result

    agreement = sum(
        graph.parsed_prediction == linear.parsed_prediction for graph, linear in pairs
    )
    predictions = {
        representation: dict(
            sorted(Counter(row.parsed_prediction for row in loaded[representation][0].values()).items())
        )
        for representation in REPRESENTATIONS
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_scope": {
            "variant": VARIANT,
            "gold_label": LABEL,
            "records_per_view": EXPECTED_PER_VIEW,
            "views": list(REPRESENTATIONS),
            "decoding": {
                "thinking": False,
                "max_tokens": 8,
                "temperature": 0.0,
                "seed_field": "omitted",
                "structured_outputs_choice": list(STRUCTURED_CHOICES),
            },
            "primary_estimand": "strict_accuracy_typed_graph_minus_linear_trace",
        },
        "provenance": {
            "manifest": {
                "path": str(manifest_path),
                "sha256": _sha256_file(manifest_path),
                "paired_semantic_identity_sha256": manifest["cross_view_contract"][
                    "paired_semantic_identity_sha256"
                ],
            },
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
            "expected_request_config": intended_request_config(expected_model),
        },
        "coverage": {
            "successful_unique": {
                representation: len(loaded[representation][0])
                for representation in REPRESENTATIONS
            },
            "strict_parse": parsed,
        },
        "prediction_counts": predictions,
        "paired_strict_accuracy": accuracy,
        "strict_prediction_agreement": rounded_rate(agreement, len(pairs)),
        "paired_strict_accuracy_by_depth": by_depth,
        "interpretation_guardrail": (
            "All gold labels in this deletion-only slice are UNKNOWN. Accuracy therefore measures "
            "strict UNKNOWN recovery under the fixed ternary structured-output protocol; the "
            "paired graph-minus-linear contrast does not identify an effect of training."
        ),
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
        default=root / "data/edge_delete_unknown_v1/edge_delete_unknown_typed_graph.jsonl",
    )
    parser.add_argument(
        "--subset-linear",
        type=Path,
        default=root / "data/edge_delete_unknown_v1/edge_delete_unknown_linear_trace.jsonl",
    )
    parser.add_argument(
        "--manifest", type=Path, default=root / "data/edge_delete_unknown_v1/manifest.json"
    )
    parser.add_argument(
        "--predictions-typed",
        type=Path,
        default=root / "results/deepseek_v4_edge_delete_unknown_typed_graph.predictions.jsonl",
    )
    parser.add_argument(
        "--predictions-linear",
        type=Path,
        default=root / "results/deepseek_v4_edge_delete_unknown_linear_trace.predictions.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results/deepseek_v4_edge_delete_unknown.comparison.json",
    )
    parser.add_argument("--expected-model", default=DEFAULT_MODEL)
    parser.add_argument("--expected-run-name", default=DEFAULT_RUN_NAME)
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
        manifest_path=args.manifest,
        expected_model=args.expected_model,
        expected_run_name=args.expected_run_name,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    _atomic_json(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": _sha256_file(args.output),
                "typed_graph_minus_linear_trace": payload["paired_strict_accuracy"][
                    "delta_b_minus_a"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

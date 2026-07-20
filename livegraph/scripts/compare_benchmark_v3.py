#!/usr/bin/env python3
"""Paired comparison of two LiveGraph v3 model-result JSONL sets.

The default gates require identical item-ID and semantic-hash sets.  Accuracy is
compared on the verified intersection with exact McNemar tests.  Confidence
intervals use deterministic base-record cluster bootstrapping stratified by
depth, plus a separate depth-cluster (macro-depth) bootstrap.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

from livegraph_eval_common import (
    COMPARISON_SCHEMA,
    exact_mcnemar_pvalue,
    ingest_result_files,
    percentile,
    rounded_rate,
    single_run_metadata,
)


IDENTITY_FIELDS = (
    "item_sha256",
    "messages_sha256",
    "label",
    "depth",
    "variant",
    "representation",
    "base_record_id",
    "semantic_record_id",
    "semantic_sha256",
    "base_semantic_sha256",
    "render_sha256",
)


def _set_overlap(
    connection: sqlite3.Connection, table_a: str, table_b: str, column: str
) -> Dict[str, Any]:
    count_a = int(
        connection.execute(f"SELECT COUNT(DISTINCT {column}) FROM {table_a}").fetchone()[0]
    )
    count_b = int(
        connection.execute(f"SELECT COUNT(DISTINCT {column}) FROM {table_b}").fetchone()[0]
    )
    intersection = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT DISTINCT {column} FROM {table_a}
                INTERSECT SELECT DISTINCT {column} FROM {table_b}
            )
            """
        ).fetchone()[0]
    )
    return {
        "a": count_a,
        "b": count_b,
        "intersection": intersection,
        "fraction_of_a": round(intersection / count_a, 8) if count_a else 0.0,
        "fraction_of_b": round(intersection / count_b, 8) if count_b else 0.0,
    }


def intersection_gate(
    connection: sqlite3.Connection,
    table_a: str,
    table_b: str,
    *,
    min_item_overlap: float,
    min_semantic_overlap: float,
) -> Dict[str, Any]:
    item_count_a = int(connection.execute(f"SELECT COUNT(*) FROM {table_a}").fetchone()[0])
    item_count_b = int(connection.execute(f"SELECT COUNT(*) FROM {table_b}").fetchone()[0])
    item_intersection = int(
        connection.execute(
            f"SELECT COUNT(*) FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id"
        ).fetchone()[0]
    )
    mismatches = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
            WHERE {' OR '.join(f'a.{field} != b.{field}' for field in IDENTITY_FIELDS)}
            """
        ).fetchone()[0]
    )
    if mismatches:
        sample = connection.execute(
            f"""
            SELECT a.item_id FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
            WHERE {' OR '.join(f'a.{field} != b.{field}' for field in IDENTITY_FIELDS)}
            LIMIT 5
            """
        ).fetchall()
        raise ValueError(
            f"item identity gate failed: {mismatches} shared item IDs have different "
            f"item/semantic identity; examples={[row[0] for row in sample]}"
        )
    item_fraction_a = item_intersection / item_count_a if item_count_a else 0.0
    item_fraction_b = item_intersection / item_count_b if item_count_b else 0.0
    if min(item_fraction_a, item_fraction_b) + 1e-15 < min_item_overlap:
        raise ValueError(
            f"item intersection gate failed: common={item_intersection}, a={item_count_a}, "
            f"b={item_count_b}, fractions=({item_fraction_a:.6f},{item_fraction_b:.6f}), "
            f"required={min_item_overlap:.6f}"
        )

    semantic = _set_overlap(connection, table_a, table_b, "semantic_sha256")
    base_semantic = _set_overlap(connection, table_a, table_b, "base_semantic_sha256")
    semantic_min = min(
        semantic["intersection"] / semantic[side] if semantic[side] else 0.0
        for side in ("a", "b")
    )
    semantic_min = min(
        semantic_min,
        *(
            base_semantic["intersection"] / base_semantic[side]
            if base_semantic[side]
            else 0.0
            for side in ("a", "b")
        ),
    )
    if semantic_min + 1e-15 < min_semantic_overlap:
        raise ValueError(
            "semantic-hash intersection gate failed: "
            f"semantic={semantic}, base_semantic={base_semantic}, "
            f"required={min_semantic_overlap:.6f}"
        )
    return {
        "item_ids": {
            "a": item_count_a,
            "b": item_count_b,
            "intersection": item_intersection,
            "fraction_of_a": round(item_fraction_a, 8),
            "fraction_of_b": round(item_fraction_b, 8),
            "identity_mismatches": mismatches,
        },
        "semantic_sha256": semantic,
        "base_semantic_sha256": base_semantic,
        "thresholds": {
            "min_item_overlap": min_item_overlap,
            "min_semantic_overlap": min_semantic_overlap,
        },
    }


def _paired_counts_from_row(row: Tuple[Any, ...]) -> Dict[str, Any]:
    total, a_correct, b_correct, a_wrong_b_right, a_right_b_wrong = map(int, row)
    delta = (b_correct - a_correct) / total if total else None
    exact_p = exact_mcnemar_pvalue(a_wrong_b_right, a_right_b_wrong)
    return {
        "n": total,
        "a_accuracy": rounded_rate(a_correct, total),
        "b_accuracy": rounded_rate(b_correct, total),
        "accuracy_delta_b_minus_a": round(delta, 8) if delta is not None else None,
        "mcnemar": {
            "a_wrong_b_right": a_wrong_b_right,
            "a_right_b_wrong": a_right_b_wrong,
            "discordant": a_wrong_b_right + a_right_b_wrong,
            "exact_two_sided_p": exact_p,
        },
    }


def paired_tests(
    connection: sqlite3.Connection, table_a: str, table_b: str
) -> Dict[str, Any]:
    expressions = """
        COUNT(*), SUM(a.correct), SUM(b.correct),
        SUM(a.correct=0 AND b.correct=1), SUM(a.correct=1 AND b.correct=0)
    """
    overall_row = connection.execute(
        f"""
        SELECT {expressions} FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
        """
    ).fetchone()
    by_depth = []
    for row in connection.execute(
        f"""
        SELECT a.depth, {expressions}
        FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
        GROUP BY a.depth ORDER BY a.depth
        """
    ):
        by_depth.append({"depth": int(row[0]), **_paired_counts_from_row(row[1:])})
    by_variant = []
    for row in connection.execute(
        f"""
        SELECT a.variant, {expressions}
        FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
        GROUP BY a.variant ORDER BY a.variant
        """
    ):
        by_variant.append({"variant": row[0], **_paired_counts_from_row(row[1:])})
    return {
        "overall": _paired_counts_from_row(overall_row),
        "by_depth": by_depth,
        "by_variant": by_variant,
    }


def _interval(values: Sequence[float]) -> list[float] | None:
    lower = percentile(values, 0.025)
    upper = percentile(values, 0.975)
    if lower is None or upper is None:
        return None
    return [round(lower, 8), round(upper, 8)]


def bootstrap_intervals(
    connection: sqlite3.Connection,
    table_a: str,
    table_b: str,
    *,
    samples: int,
    seed: int,
) -> Dict[str, Any]:
    """Cluster on base records, stratify by depth, and also resample depths."""

    clusters_by_depth: Dict[int, list[Tuple[int, int]]] = defaultdict(list)
    for depth, _base_record_id, item_count, delta_sum in connection.execute(
        f"""
        SELECT a.depth, a.base_record_id, COUNT(*), SUM(b.correct-a.correct)
        FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
        GROUP BY a.depth, a.base_record_id ORDER BY a.depth, a.base_record_id
        """
    ):
        clusters_by_depth[int(depth)].append((int(delta_sum), int(item_count)))
    if not clusters_by_depth:
        raise ValueError("cannot bootstrap an empty item intersection")

    observed_by_depth = {
        depth: sum(delta for delta, _ in clusters) / sum(size for _, size in clusters)
        for depth, clusters in clusters_by_depth.items()
    }
    total_delta = sum(delta for clusters in clusters_by_depth.values() for delta, _ in clusters)
    total_items = sum(size for clusters in clusters_by_depth.values() for _, size in clusters)
    observed_overall = total_delta / total_items
    observed_macro = sum(observed_by_depth.values()) / len(observed_by_depth)

    rng = random.Random(seed)
    cluster_overall_samples: list[float] = []
    cluster_macro_samples: list[float] = []
    per_depth_samples: Dict[int, list[float]] = defaultdict(list)
    depths = sorted(clusters_by_depth)
    for _ in range(samples):
        sampled_total_delta = 0
        sampled_total_items = 0
        sampled_depth_rates: list[float] = []
        for depth in depths:
            clusters = clusters_by_depth[depth]
            depth_delta = 0
            depth_items = 0
            for _draw in range(len(clusters)):
                delta, size = clusters[rng.randrange(len(clusters))]
                depth_delta += delta
                depth_items += size
            depth_rate = depth_delta / depth_items
            per_depth_samples[depth].append(depth_rate)
            sampled_depth_rates.append(depth_rate)
            sampled_total_delta += depth_delta
            sampled_total_items += depth_items
        cluster_overall_samples.append(sampled_total_delta / sampled_total_items)
        cluster_macro_samples.append(sum(sampled_depth_rates) / len(sampled_depth_rates))

    depth_rng = random.Random(seed ^ 0xD3E7_5A17)
    depth_macro_samples: list[float] = []
    depth_values = [observed_by_depth[depth] for depth in depths]
    for _ in range(samples):
        depth_macro_samples.append(
            sum(depth_values[depth_rng.randrange(len(depth_values))] for _ in depths)
            / len(depth_values)
        )

    return {
        "samples": samples,
        "seed": seed,
        "effect": "accuracy_delta_b_minus_a",
        "base_record_cluster_stratified_by_depth": {
            "observed_item_weighted": round(observed_overall, 8),
            "item_weighted_percentile95": _interval(cluster_overall_samples),
            "observed_macro_depth": round(observed_macro, 8),
            "macro_depth_percentile95": _interval(cluster_macro_samples),
            "by_depth": [
                {
                    "depth": depth,
                    "clusters": len(clusters_by_depth[depth]),
                    "observed": round(observed_by_depth[depth], 8),
                    "percentile95": _interval(per_depth_samples[depth]),
                }
                for depth in depths
            ],
        },
        "depth_cluster_bootstrap": {
            "clusters": len(depths),
            "observed_macro_depth": round(observed_macro, 8),
            "macro_depth_percentile95": _interval(depth_macro_samples),
        },
    }


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, action="append", required=True, help="Model A result shard")
    parser.add_argument("--b", type=Path, action="append", required=True, help="Model B result shard")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-item-overlap", type=float, default=1.0)
    parser.add_argument("--min-semantic-overlap", type=float, default=1.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260718)
    args = parser.parse_args(argv)
    for name in ("min_item_overlap", "min_semantic_overlap"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in [0,1]")
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    with tempfile.TemporaryDirectory(prefix="livegraph-compare-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "comparison.sqlite3")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        ingestion_a = ingest_result_files(connection, "model_a", args.a)
        ingestion_b = ingest_result_files(connection, "model_b", args.b)
        metadata_a = single_run_metadata(connection, "model_a")
        metadata_b = single_run_metadata(connection, "model_b")
        gate = intersection_gate(
            connection,
            "model_a",
            "model_b",
            min_item_overlap=args.min_item_overlap,
            min_semantic_overlap=args.min_semantic_overlap,
        )
        tests = paired_tests(connection, "model_a", "model_b")
        bootstrap = bootstrap_intervals(
            connection,
            "model_a",
            "model_b",
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        connection.close()
    payload = {
        "schema_version": COMPARISON_SCHEMA,
        "a": {"inputs": [str(path) for path in args.a], **metadata_a, "ingestion": ingestion_a},
        "b": {"inputs": [str(path) for path in args.b], **metadata_b, "ingestion": ingestion_b},
        "intersection_gate": gate,
        "paired_tests": tests,
        "bootstrap": bootstrap,
    }
    _atomic_json_write(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "a": metadata_a["run_name"],
                "b": metadata_b["run_name"],
                "n": tests["overall"]["n"],
                "accuracy_delta_b_minus_a": tests["overall"][
                    "accuracy_delta_b_minus_a"
                ],
                "mcnemar_exact_p": tests["overall"]["mcnemar"]["exact_two_sided_p"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

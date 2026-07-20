#!/usr/bin/env python3
"""Identity-gated paired comparison for two frozen RelAssum v3 result sets."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

from relassum_eval_common import (
    COMPARISON_SCHEMA,
    atomic_json_write,
    exact_mcnemar_pvalue,
    ingest_results,
    percentile,
    rounded_rate,
    single_run_metadata,
)
from summarize_relassum_v3 import infer_manifest_path, validate_manifest_against_run


IDENTITY_FIELDS = (
    "item_sha256",
    "prompt_sha256",
    "cluster_id",
    "topic",
    "task",
    "gold",
)


def identity_gate(
    connection: sqlite3.Connection,
    table_a: str,
    table_b: str,
    metadata_a: Mapping[str, Any],
    metadata_b: Mapping[str, Any],
    *,
    min_overlap: float,
) -> Dict[str, Any]:
    for key in ("dataset_sha256", "dataset_item_count", "item_identity_set_sha256"):
        if metadata_a[key] != metadata_b[key]:
            raise ValueError(
                f"dataset identity mismatch: a.{key}={metadata_a[key]!r}, "
                f"b.{key}={metadata_b[key]!r}"
            )
    count_a = int(connection.execute(f"SELECT COUNT(*) FROM {table_a}").fetchone()[0])
    count_b = int(connection.execute(f"SELECT COUNT(*) FROM {table_b}").fetchone()[0])
    intersection = int(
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
        examples = [
            row[0]
            for row in connection.execute(
                f"""
                SELECT a.item_id FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
                WHERE {' OR '.join(f'a.{field} != b.{field}' for field in IDENTITY_FIELDS)}
                LIMIT 5
                """
            )
        ]
        raise ValueError(
            f"prompt/item identity mismatch for {mismatches} shared IDs; examples={examples}"
        )
    fraction_a = intersection / count_a if count_a else 0.0
    fraction_b = intersection / count_b if count_b else 0.0
    expected = int(metadata_a["dataset_item_count"])
    fraction_expected = intersection / expected if expected else 0.0
    if count_a > expected or count_b > expected:
        raise ValueError(
            f"result count exceeds frozen dataset count: a={count_a}, b={count_b}, expected={expected}"
        )
    if min(fraction_a, fraction_b, fraction_expected) + 1e-15 < min_overlap:
        raise ValueError(
            f"item overlap gate failed: intersection={intersection}, a={count_a}, b={count_b}, "
            f"expected={expected}, fractions=({fraction_a:.6f},{fraction_b:.6f},"
            f"{fraction_expected:.6f}), required={min_overlap:.6f}"
        )
    return {
        "a_items": count_a,
        "b_items": count_b,
        "intersection": intersection,
        "fraction_of_a": round(fraction_a, 8),
        "fraction_of_b": round(fraction_b, 8),
        "fraction_of_frozen_dataset": round(fraction_expected, 8),
        "expected_frozen_items": expected,
        "minimum": min_overlap,
        "identity_mismatches": mismatches,
        "dataset_sha256": metadata_a["dataset_sha256"],
        "item_identity_set_sha256": metadata_a["item_identity_set_sha256"],
    }


def _paired(row: Tuple[Any, ...]) -> Dict[str, Any]:
    total, a_correct, b_correct, a_wrong_b_right, a_right_b_wrong = map(int, row)
    exact_p = exact_mcnemar_pvalue(a_wrong_b_right, a_right_b_wrong)
    return {
        "n": total,
        "a_accuracy": rounded_rate(a_correct, total),
        "b_accuracy": rounded_rate(b_correct, total),
        "accuracy_delta_b_minus_a": round((b_correct - a_correct) / total, 8)
        if total
        else None,
        "mcnemar": {
            "a_wrong_b_right": a_wrong_b_right,
            "a_right_b_wrong": a_right_b_wrong,
            "discordant": a_wrong_b_right + a_right_b_wrong,
            "exact_two_sided_p": exact_p,
        },
    }


def paired_tests(connection: sqlite3.Connection, table_a: str, table_b: str) -> Dict[str, Any]:
    columns = """
        COUNT(*),SUM(a.correct),SUM(b.correct),
        SUM(a.correct=0 AND b.correct=1),SUM(a.correct=1 AND b.correct=0)
    """
    overall = connection.execute(
        f"SELECT {columns} FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id"
    ).fetchone()
    by_task = []
    for row in connection.execute(
        f"""
        SELECT a.task,{columns} FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
        GROUP BY a.task ORDER BY a.task
        """
    ):
        by_task.append({"task": row[0], **_paired(row[1:])})
    return {"overall": _paired(overall), "by_task": by_task}


def _ci(values: Sequence[float]) -> list[float] | None:
    lower = percentile(values, 0.025)
    upper = percentile(values, 0.975)
    return None if lower is None or upper is None else [round(lower, 8), round(upper, 8)]


def cluster_bootstrap_delta(
    connection: sqlite3.Connection,
    table_a: str,
    table_b: str,
    *,
    samples: int,
    seed: int,
) -> Dict[str, Any]:
    cluster_task: Dict[str, Dict[str, Tuple[int, int]]] = defaultdict(dict)
    for cluster_id, task, item_count, delta_sum in connection.execute(
        f"""
        SELECT a.cluster_id,a.task,COUNT(*),SUM(b.correct-a.correct)
        FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
        GROUP BY a.cluster_id,a.task ORDER BY a.cluster_id,a.task
        """
    ):
        cluster_task[str(cluster_id)][str(task)] = (int(delta_sum), int(item_count))
    if not cluster_task:
        raise ValueError("cannot bootstrap empty intersection")
    clusters = sorted(cluster_task)
    tasks = sorted({task for cells in cluster_task.values() for task in cells})
    task_clusters = {
        task: [cluster_id for cluster_id in clusters if task in cluster_task[cluster_id]]
        for task in tasks
    }

    def score(sampled: Sequence[str], task: str | None) -> float:
        delta = total = 0
        for cluster_id in sampled:
            if task is None:
                cells = cluster_task[cluster_id].values()
            else:
                cell = cluster_task[cluster_id].get(task)
                cells = () if cell is None else (cell,)
            for value, count in cells:
                delta += value
                total += count
        if not total:
            raise ValueError(f"cluster sample has no task={task!r} rows")
        return delta / total

    observed_overall = score(clusters, None)
    observed_tasks = {task: score(task_clusters[task], task) for task in tasks}
    rng = random.Random(seed)
    overall_samples: list[float] = []
    task_samples: Dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sampled = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        overall_samples.append(score(sampled, None))
        for task in tasks:
            eligible = task_clusters[task]
            sampled_task = [eligible[rng.randrange(len(eligible))] for _ in eligible]
            task_samples[task].append(score(sampled_task, task))
    return {
        "method": "paired percentile cluster bootstrap; cluster_id blocks resampled with replacement",
        "effect": "accuracy_delta_b_minus_a",
        "samples": samples,
        "seed": seed,
        "clusters": len(clusters),
        "overall": {
            "observed": round(observed_overall, 8),
            "percentile95": _ci(overall_samples),
        },
        "by_task": [
            {
                "task": task,
                "observed": round(observed_tasks[task], 8),
                "percentile95": _ci(task_samples[task]),
            }
            for task in tasks
        ],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, action="append", required=True)
    parser.add_argument("--a-manifest", type=Path)
    parser.add_argument("--b", type=Path, action="append", required=True)
    parser.add_argument("--b-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-overlap", type=float, default=1.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260718)
    args = parser.parse_args(argv)
    if not 0.0 <= args.min_overlap <= 1.0:
        parser.error("--min-overlap must be in [0,1]")
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    manifest_a_path = infer_manifest_path(args.a, args.a_manifest)
    manifest_b_path = infer_manifest_path(args.b, args.b_manifest)
    with tempfile.TemporaryDirectory(prefix="relassum-compare-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "compare.sqlite3")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        ingestion_a = ingest_results(connection, "model_a", args.a)
        ingestion_b = ingest_results(connection, "model_b", args.b)
        metadata_a = single_run_metadata(connection, "model_a")
        metadata_b = single_run_metadata(connection, "model_b")
        manifest_a = validate_manifest_against_run(manifest_a_path, metadata_a)
        manifest_b = validate_manifest_against_run(manifest_b_path, metadata_b)
        gate = identity_gate(
            connection,
            "model_a",
            "model_b",
            metadata_a,
            metadata_b,
            min_overlap=args.min_overlap,
        )
        tests = paired_tests(connection, "model_a", "model_b")
        bootstrap = cluster_bootstrap_delta(
            connection,
            "model_a",
            "model_b",
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        connection.close()
    payload = {
        "schema_version": COMPARISON_SCHEMA,
        "a": {
            "inputs": [str(path) for path in args.a],
            "manifest": str(manifest_a_path),
            "manifest_sha256": manifest_a["manifest_sha256"],
            "run": metadata_a,
            "ingestion": ingestion_a,
        },
        "b": {
            "inputs": [str(path) for path in args.b],
            "manifest": str(manifest_b_path),
            "manifest_sha256": manifest_b["manifest_sha256"],
            "run": metadata_b,
            "ingestion": ingestion_b,
        },
        "identity_gate": gate,
        "paired_tests": tests,
        "cluster_block_bootstrap": bootstrap,
    }
    atomic_json_write(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "a": metadata_a["run_name"],
                "b": metadata_b["run_name"],
                "n": tests["overall"]["n"],
                "delta_b_minus_a": tests["overall"]["accuracy_delta_b_minus_a"],
                "mcnemar_exact_p": tests["overall"]["mcnemar"]["exact_two_sided_p"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

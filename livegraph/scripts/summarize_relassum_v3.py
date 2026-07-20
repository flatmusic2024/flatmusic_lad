#!/usr/bin/env python3
"""Task/overall metrics and cluster-block bootstrap CIs for RelAssum v3."""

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
    SUMMARY_SCHEMA,
    atomic_json_write,
    ingest_results,
    percentile,
    rounded_rate,
    single_run_metadata,
    validate_evaluation_manifest,
)


def _metric(total: int, endpoint_ok: int, parsed: int, correct: int) -> Dict[str, Any]:
    return {
        "n": total,
        "endpoint_success": rounded_rate(endpoint_ok, total),
        "strict_parse": rounded_rate(parsed, total),
        "strict_accuracy": rounded_rate(correct, total),
        "accuracy_given_parsed": rounded_rate(correct, parsed),
    }


def metric_tables(connection: sqlite3.Connection, table: str) -> Dict[str, Any]:
    select = "COUNT(*),SUM(status='ok'),SUM(parsed_prediction IS NOT NULL),SUM(correct)"
    overall = connection.execute(f"SELECT {select} FROM {table}").fetchone()
    by_task = []
    for row in connection.execute(
        f"SELECT task,{select} FROM {table} GROUP BY task ORDER BY task"
    ):
        by_task.append({"task": row[0], **_metric(*map(int, row[1:]))})
    by_task_label = []
    for row in connection.execute(
        f"SELECT task,gold,{select} FROM {table} GROUP BY task,gold ORDER BY task,gold"
    ):
        by_task_label.append(
            {"task": row[0], "gold": row[1], **_metric(*map(int, row[2:]))}
        )
    return {
        "overall": _metric(*map(int, overall)),
        "by_task": by_task,
        "by_task_and_gold": by_task_label,
    }


def _ci(values: Sequence[float]) -> list[float] | None:
    lower = percentile(values, 0.025)
    upper = percentile(values, 0.975)
    if lower is None or upper is None:
        return None
    return [round(lower, 8), round(upper, 8)]


def cluster_block_bootstrap(
    connection: sqlite3.Connection,
    table: str,
    *,
    samples: int,
    seed: int,
) -> Dict[str, Any]:
    """Resample document clusters as intact blocks for overall and task scores."""

    cluster_task: Dict[str, Dict[str, Tuple[int, int]]] = defaultdict(dict)
    for cluster_id, task, total, correct in connection.execute(
        f"""
        SELECT cluster_id,task,COUNT(*),SUM(correct)
        FROM {table} GROUP BY cluster_id,task ORDER BY cluster_id,task
        """
    ):
        cluster_task[str(cluster_id)][str(task)] = (int(correct), int(total))
    if not cluster_task:
        raise ValueError("cannot bootstrap empty results")
    clusters = sorted(cluster_task)
    tasks = sorted({task for cells in cluster_task.values() for task in cells})
    task_clusters = {
        task: [cluster_id for cluster_id in clusters if task in cluster_task[cluster_id]]
        for task in tasks
    }

    def score(sampled_clusters: Sequence[str], task: str | None) -> float:
        successes = total = 0
        for cluster_id in sampled_clusters:
            if task is None:
                cells = cluster_task[cluster_id].values()
            else:
                cell = cluster_task[cluster_id].get(task)
                cells = () if cell is None else (cell,)
            for correct, count in cells:
                successes += correct
                total += count
        if not total:
            raise ValueError(f"bootstrap sample has no rows for task={task!r}")
        return successes / total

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
        "method": "percentile cluster bootstrap; cluster_id blocks resampled with replacement",
        "samples": samples,
        "seed": seed,
        "clusters": len(clusters),
        "overall": {
            "observed_accuracy": round(observed_overall, 8),
            "percentile95": _ci(overall_samples),
        },
        "by_task": [
            {
                "task": task,
                "observed_accuracy": round(observed_tasks[task], 8),
                "percentile95": _ci(task_samples[task]),
            }
            for task in tasks
        ],
    }


def validate_manifest_against_run(
    manifest_path: Path, metadata: Mapping[str, Any]
) -> Dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{manifest_path}: manifest must be an object")
    validate_evaluation_manifest(manifest, str(manifest_path))
    checks = {
        "run_id": manifest.get("run_id"),
        "run_name": manifest.get("run_name"),
        "dataset_sha256": manifest.get("dataset", {}).get("file_sha256"),
        "dataset_item_count": manifest.get("dataset", {}).get("item_count"),
        "item_identity_set_sha256": manifest.get("dataset", {}).get(
            "item_identity_set_sha256"
        ),
        "model": manifest.get("model", {}).get("served_name"),
        "model_identity_sha256": manifest.get("model", {}).get("identity_sha256"),
        "settings_sha256": manifest.get("settings_sha256"),
        "evaluation_manifest_sha256": manifest.get("manifest_sha256"),
    }
    mismatches = [key for key, value in checks.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(
            f"{manifest_path}: manifest/result mismatch in {', '.join(mismatches)}"
        )
    return dict(manifest)


def infer_manifest_path(inputs: Sequence[Path], explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    candidate = Path(str(inputs[0]) + ".manifest.json")
    if not candidate.exists():
        raise FileNotFoundError(
            f"evaluation manifest not found at {candidate}; pass --manifest explicitly"
        )
    return candidate


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=1.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260718)
    args = parser.parse_args(argv)
    if not 0.0 <= args.min_coverage <= 1.0:
        parser.error("--min-coverage must be in [0,1]")
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    manifest_path = infer_manifest_path(args.input, args.manifest)
    with tempfile.TemporaryDirectory(prefix="relassum-summary-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "summary.sqlite3")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        ingestion = ingest_results(connection, "results", args.input)
        metadata = single_run_metadata(connection, "results")
        manifest = validate_manifest_against_run(manifest_path, metadata)
        observed = int(connection.execute("SELECT COUNT(*) FROM results").fetchone()[0])
        expected = int(metadata["dataset_item_count"])
        coverage = observed / expected
        if coverage + 1e-15 < args.min_coverage:
            raise ValueError(
                f"coverage gate failed: observed={observed}, expected={expected}, "
                f"coverage={coverage:.6f} < {args.min_coverage:.6f}"
            )
        metrics = metric_tables(connection, "results")
        bootstrap = cluster_block_bootstrap(
            connection,
            "results",
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        connection.close()
    payload = {
        "schema_version": SUMMARY_SCHEMA,
        "inputs": [str(path) for path in args.input],
        "manifest": str(manifest_path),
        "manifest_sha256": manifest["manifest_sha256"],
        "run": metadata,
        "ingestion": ingestion,
        "coverage_gate": {
            "observed": observed,
            "expected": expected,
            "coverage": round(coverage, 8),
            "minimum": args.min_coverage,
        },
        "metrics": metrics,
        "cluster_block_bootstrap": bootstrap,
    }
    atomic_json_write(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "run_name": metadata["run_name"],
                "n": observed,
                "accuracy": metrics["overall"]["strict_accuracy"]["rate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

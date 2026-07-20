#!/usr/bin/env python3
"""Summarize and compare frozen LiveGraph GRPO endpoint evaluations.

Each input is a completed JSONL file produced by ``eval_grpo_endpoint.py``.
The tool reopens the frozen source, checks the sidecar/output hashes and every
record identity, reports strict accuracy with Wilson intervals by hop, measures
graph-vs-ordered paired agreement, and optionally compares pre/post policies
using exact McNemar tests plus a hop-stratified item-cluster bootstrap.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Mapping, Sequence

from build_grpo_graph_v1 import canonical_json
from eval_grpo_endpoint import (
    RECORD_SCHEMA,
    aggregate_usage,
    load_frozen_rows,
    manifest_path_for,
    sha256_file,
    validate_record,
    validate_run_identity,
)


SUMMARY_SCHEMA = "livegraph.grpo.paired-summary.v1"


@dataclass(frozen=True)
class EvalRun:
    path: Path
    manifest_path: Path
    manifest: dict[str, Any]
    identity: dict[str, Any]
    frozen_rows: dict[str, dict[str, Any]]
    records: dict[str, dict[str, Any]]

    @property
    def label(self) -> str:
        return str(self.identity["label"])

    @property
    def view(self) -> str:
        return str(self.identity["view"])

    @property
    def split(self) -> str:
        return str(self.identity["split"])


def wilson(successes: int, n: int, confidence: float) -> dict[str, Any]:
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"invalid binomial counts: successes={successes}, n={n}")
    if n == 0:
        return {"successes": successes, "n": n, "rate": None, "low": None, "high": None}
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (proportion + z2 / (2.0 * n)) / denominator
    margin = z * math.sqrt(proportion * (1.0 - proportion) / n + z2 / (4.0 * n * n)) / denominator
    return {
        "successes": successes,
        "n": n,
        "rate": proportion,
        "low": max(0.0, center - margin),
        "high": min(1.0, center + margin),
        "confidence": confidence,
    }


def load_completed_run(path: Path) -> EvalRun:
    path = path.resolve()
    sidecar = manifest_path_for(path)
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"evaluation JSONL or sidecar missing: {path}, {sidecar}")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    if manifest.get("schema") != manifest.get("identity", {}).get("schema"):
        raise RuntimeError(f"evaluation sidecar schema mismatch: {sidecar}")
    if manifest.get("status") != "complete":
        raise RuntimeError(f"evaluation is not complete: {sidecar} status={manifest.get('status')!r}")
    if manifest.get("output_sha256") != sha256_file(path):
        raise RuntimeError(f"evaluation output hash mismatch: {path}")
    identity = manifest.get("identity")
    if not isinstance(identity, dict) or not identity.get("identity_hash"):
        raise RuntimeError(f"run sidecar lacks a valid identity: {sidecar}")
    validate_run_identity(identity)

    frozen_path = Path(manifest["input"]["input"])
    frozen_rows_list, frozen_metadata = load_frozen_rows(frozen_path)
    for key in (
        "input_sha256",
        "input_manifest_sha256",
        "item_ids_sha256",
        "rows",
        "split",
        "view",
    ):
        manifest_key = "expected_rows" if key == "rows" else key
        if identity.get(manifest_key) != frozen_metadata.get(key):
            raise RuntimeError(f"sidecar/frozen identity mismatch for {path}: field={key}")
    frozen_rows = {str(row["item_id"]): row for row in frozen_rows_list}

    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise RuntimeError(f"blank line in evaluation output at {path}:{line_number}")
            record = json.loads(line)
            if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA:
                raise RuntimeError(f"invalid record at {path}:{line_number}")
            validate_record(record, frozen_rows, identity)
            item_id = str(record["item_id"])
            if item_id in records:
                raise RuntimeError(f"duplicate item ID in {path}: {item_id}")
            records[item_id] = record

    if set(records) != set(frozen_rows):
        missing = sorted(set(frozen_rows) - set(records))[:5]
        extra = sorted(set(records) - set(frozen_rows))[:5]
        raise RuntimeError(f"evaluation coverage mismatch for {path}: missing={missing}, extra={extra}")
    if manifest.get("completed_records") != len(records):
        raise RuntimeError(f"sidecar record count mismatch for {path}")
    return EvalRun(path, sidecar, manifest, identity, frozen_rows, records)


def record_metric(records: Iterable[Mapping[str, Any]], confidence: float) -> dict[str, Any]:
    values = list(records)
    n = len(values)
    correct = sum(bool(record["correct"]) for record in values)
    formatted = sum(bool(record["format_valid"]) for record in values)
    return {
        "accuracy": wilson(correct, n, confidence),
        "format_rate": wilson(formatted, n, confidence),
    }


def summarize_run(run: EvalRun, confidence: float) -> dict[str, Any]:
    by_hop: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in run.records.values():
        by_hop[int(record["hop"])].append(record)
    latencies = [float(record["latency_seconds"]) for record in run.records.values()]
    return {
        "label": run.label,
        "model": run.identity["model"],
        "split": run.split,
        "view": run.view,
        "path": str(run.path),
        "sidecar": str(run.manifest_path),
        "output_sha256": sha256_file(run.path),
        "sidecar_sha256": sha256_file(run.manifest_path),
        "run_identity_hash": run.identity["identity_hash"],
        "input_sha256": run.identity["input_sha256"],
        "input_manifest_sha256": run.identity["input_manifest_sha256"],
        "overall": record_metric(run.records.values(), confidence),
        "by_hop": {
            str(hop): record_metric(records, confidence) for hop, records in sorted(by_hop.items())
        },
        "latency_seconds": {
            "mean": statistics.fmean(latencies),
            "median": statistics.median(latencies),
            "min": min(latencies),
            "max": max(latencies),
        },
        "usage": aggregate_usage(list(run.records.values())),
    }


def require_semantic_alignment(left: EvalRun, right: EvalRun, same_view: bool) -> list[str]:
    if left.split != right.split:
        raise RuntimeError(f"cannot pair different splits: {left.split} vs {right.split}")
    if set(left.records) != set(right.records):
        raise RuntimeError("paired runs do not contain identical item IDs")
    if same_view and left.view != right.view:
        raise RuntimeError(f"pre/post comparison requires the same view: {left.view} vs {right.view}")
    ids = sorted(left.records)
    for item_id in ids:
        lrec = left.records[item_id]
        rrec = right.records[item_id]
        for key in ("item_id", "spec_hash", "gold", "hop", "split"):
            if lrec.get(key) != rrec.get(key):
                raise RuntimeError(f"paired semantic mismatch for {item_id}: field={key}")
        if same_view and lrec.get("prompt_hash") != rrec.get("prompt_hash"):
            raise RuntimeError(f"same-view prompt mismatch for {item_id}")
    return ids


def require_matching_decoding(left: EvalRun, right: EvalRun, context: str) -> None:
    if left.identity.get("decoding") != right.identity.get("decoding"):
        raise RuntimeError(f"{context} requires identical decoding settings")


def exact_mcnemar(pre: EvalRun, post: EvalRun, item_ids: Sequence[str]) -> dict[str, Any]:
    both_correct = 0
    both_wrong = 0
    pre_only = 0
    post_only = 0
    for item_id in item_ids:
        before = bool(pre.records[item_id]["correct"])
        after = bool(post.records[item_id]["correct"])
        if before and after:
            both_correct += 1
        elif before and not after:
            pre_only += 1
        elif not before and after:
            post_only += 1
        else:
            both_wrong += 1
    discordant = pre_only + post_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) / (2**discordant) for k in range(min(pre_only, post_only) + 1))
        p_value = min(1.0, 2.0 * tail)
    n = len(item_ids)
    pre_accuracy = (both_correct + pre_only) / n if n else None
    post_accuracy = (both_correct + post_only) / n if n else None
    return {
        "n": n,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "pre_correct_post_wrong": pre_only,
        "pre_wrong_post_correct": post_only,
        "discordant": discordant,
        "pre_accuracy": pre_accuracy,
        "post_accuracy": post_accuracy,
        "accuracy_delta_post_minus_pre": (
            post_accuracy - pre_accuracy if pre_accuracy is not None and post_accuracy is not None else None
        ),
        "exact_two_sided_p": p_value,
    }


def mcnemar_with_hops(pre: EvalRun, post: EvalRun) -> dict[str, Any]:
    require_matching_decoding(pre, post, "pre/post McNemar comparison")
    ids = require_semantic_alignment(pre, post, same_view=True)
    by_hop: dict[int, list[str]] = defaultdict(list)
    for item_id in ids:
        by_hop[int(pre.records[item_id]["hop"])].append(item_id)
    return {
        "pre_label": pre.label,
        "post_label": post.label,
        "split": pre.split,
        "view": pre.view,
        "overall": exact_mcnemar(pre, post, ids),
        "by_hop": {
            str(hop): exact_mcnemar(pre, post, hop_ids) for hop, hop_ids in sorted(by_hop.items())
        },
    }


def graph_ordered_agreement(graph: EvalRun, ordered: EvalRun) -> dict[str, Any]:
    if graph.view != "graph" or ordered.view != "ordered":
        raise RuntimeError("graph/ordered agreement inputs have incorrect views")
    if graph.label != ordered.label:
        raise RuntimeError("graph/ordered agreement requires one policy label")
    if graph.identity.get("model") != ordered.identity.get("model"):
        raise RuntimeError("graph/ordered agreement requires one served model identifier")
    require_matching_decoding(graph, ordered, "graph/ordered agreement")
    ids = require_semantic_alignment(graph, ordered, same_view=False)

    def table(item_ids: Sequence[str]) -> dict[str, Any]:
        both_correct = graph_only = ordered_only = both_wrong = 0
        prediction_agreement = 0
        both_format_valid = 0
        valid_prediction_agreement = 0
        for item_id in item_ids:
            grec = graph.records[item_id]
            orec = ordered.records[item_id]
            gc, oc = bool(grec["correct"]), bool(orec["correct"])
            if gc and oc:
                both_correct += 1
            elif gc:
                graph_only += 1
            elif oc:
                ordered_only += 1
            else:
                both_wrong += 1
            prediction_agreement += int(grec.get("prediction") == orec.get("prediction"))
            if grec["format_valid"] and orec["format_valid"]:
                both_format_valid += 1
                valid_prediction_agreement += int(grec["prediction"] == orec["prediction"])
        n = len(item_ids)
        return {
            "n": n,
            "both_correct": both_correct,
            "graph_only_correct": graph_only,
            "ordered_only_correct": ordered_only,
            "both_wrong": both_wrong,
            "correctness_agreement_rate": (both_correct + both_wrong) / n if n else None,
            "prediction_agreement_including_invalid_rate": prediction_agreement / n if n else None,
            "both_format_valid": both_format_valid,
            "prediction_agreement_given_both_valid_rate": (
                valid_prediction_agreement / both_format_valid if both_format_valid else None
            ),
            "graph_accuracy": (both_correct + graph_only) / n if n else None,
            "ordered_accuracy": (both_correct + ordered_only) / n if n else None,
            "accuracy_delta_ordered_minus_graph": (ordered_only - graph_only) / n if n else None,
        }

    by_hop: dict[int, list[str]] = defaultdict(list)
    for item_id in ids:
        by_hop[int(graph.records[item_id]["hop"])].append(item_id)
    return {
        "label": graph.label,
        "split": graph.split,
        "overall": table(ids),
        "by_hop": {str(hop): table(hop_ids) for hop, hop_ids in sorted(by_hop.items())},
    }


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute percentile of an empty sequence")
    position = probability * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction)


def _bootstrap_summary(values: Sequence[float], confidence: float) -> dict[str, Any]:
    ordered = sorted(values)
    alpha = 1.0 - confidence
    return {
        "mean": statistics.fmean(values),
        "standard_error": statistics.stdev(values) if len(values) > 1 else 0.0,
        "low": _percentile(ordered, alpha / 2.0),
        "high": _percentile(ordered, 1.0 - alpha / 2.0),
        "confidence": confidence,
    }


def stratified_cluster_bootstrap(
    pre_graph: EvalRun,
    pre_ordered: EvalRun,
    post_graph: EvalRun,
    post_ordered: EvalRun,
    replicates: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("bootstrap replicates must be positive")
    if pre_graph.identity.get("model") != pre_ordered.identity.get("model"):
        raise RuntimeError("pre graph/ordered bootstrap inputs use different models")
    if post_graph.identity.get("model") != post_ordered.identity.get("model"):
        raise RuntimeError("post graph/ordered bootstrap inputs use different models")
    for left, right in (
        (pre_graph, pre_ordered),
        (post_graph, post_ordered),
        (pre_graph, post_graph),
        (pre_ordered, post_ordered),
    ):
        require_matching_decoding(left, right, "pre/post paired bootstrap")
    ids = require_semantic_alignment(pre_graph, pre_ordered, same_view=False)
    require_semantic_alignment(pre_graph, post_graph, same_view=True)
    require_semantic_alignment(pre_ordered, post_ordered, same_view=True)
    require_semantic_alignment(post_graph, post_ordered, same_view=False)

    by_hop: dict[int, list[str]] = defaultdict(list)
    for item_id in ids:
        by_hop[int(pre_graph.records[item_id]["hop"])].append(item_id)

    clusters: dict[str, tuple[float, float, float, float]] = {}
    for item_id in ids:
        clusters[item_id] = (
            float(pre_graph.records[item_id]["correct"]),
            float(pre_ordered.records[item_id]["correct"]),
            float(post_graph.records[item_id]["correct"]),
            float(post_ordered.records[item_id]["correct"]),
        )

    def statistics_for(sampled_ids: Sequence[str]) -> dict[str, float]:
        values = [clusters[item_id] for item_id in sampled_ids]
        pre_g = statistics.fmean(value[0] for value in values)
        pre_o = statistics.fmean(value[1] for value in values)
        post_g = statistics.fmean(value[2] for value in values)
        post_o = statistics.fmean(value[3] for value in values)
        delta_g = post_g - pre_g
        delta_o = post_o - pre_o
        return {
            "pre_accuracy_combined_views": (pre_g + pre_o) / 2.0,
            "post_accuracy_combined_views": (post_g + post_o) / 2.0,
            "delta_combined_views": (delta_g + delta_o) / 2.0,
            "delta_graph": delta_g,
            "delta_ordered": delta_o,
            "delta_difference_graph_minus_ordered": delta_g - delta_o,
        }

    point = statistics_for(ids)
    rng = random.Random(seed)
    distributions: dict[str, list[float]] = {key: [] for key in point}
    strata = [items for _, items in sorted(by_hop.items())]
    for _ in range(replicates):
        sampled: list[str] = []
        for item_ids in strata:
            sampled.extend(rng.choice(item_ids) for _ in range(len(item_ids)))
        replicate = statistics_for(sampled)
        for key, value in replicate.items():
            distributions[key].append(value)

    return {
        "cluster_unit": "semantic item_id (graph and ordered observations kept together)",
        "stratification": "hop",
        "n_clusters": len(ids),
        "clusters_by_hop": {str(hop): len(item_ids) for hop, item_ids in sorted(by_hop.items())},
        "replicates": replicates,
        "seed": seed,
        "point_estimates": point,
        "percentile_intervals": {
            key: _bootstrap_summary(values, confidence) for key, values in distributions.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="repeat for each label/view JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pre-label", help="label used for the frozen pre-RL policy")
    parser.add_argument("--post-label", help="label used for the final RL policy")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260718)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    if bool(args.pre_label) != bool(args.post_label):
        raise ValueError("provide both --pre-label and --post-label, or neither")
    if args.pre_label and args.pre_label == args.post_label:
        raise ValueError("--pre-label and --post-label must be different")

    runs = [load_completed_run(path) for path in args.input]
    splits = {run.split for run in runs}
    if len(splits) != 1:
        raise RuntimeError(f"summarize one frozen split at a time, got {sorted(splits)}")
    run_by_key: dict[tuple[str, str], EvalRun] = {}
    for run in runs:
        key = (run.label, run.view)
        if key in run_by_key:
            raise RuntimeError(f"duplicate label/view input: {key}")
        run_by_key[key] = run

    result: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "split": next(iter(splits)),
        "confidence": args.confidence,
        "runs": {
            f"{label}/{view}": summarize_run(run, args.confidence)
            for (label, view), run in sorted(run_by_key.items())
        },
        "graph_ordered_agreement": {},
    }
    for label in sorted({run.label for run in runs}):
        graph = run_by_key.get((label, "graph"))
        ordered = run_by_key.get((label, "ordered"))
        if graph is not None and ordered is not None:
            result["graph_ordered_agreement"][label] = graph_ordered_agreement(graph, ordered)

    if args.pre_label and args.post_label:
        required = {
            "pre_graph": (args.pre_label, "graph"),
            "pre_ordered": (args.pre_label, "ordered"),
            "post_graph": (args.post_label, "graph"),
            "post_ordered": (args.post_label, "ordered"),
        }
        missing = [name for name, key in required.items() if key not in run_by_key]
        if missing:
            raise RuntimeError(f"pre/post analysis requires four label/view inputs; missing={missing}")
        pre_graph = run_by_key[required["pre_graph"]]
        pre_ordered = run_by_key[required["pre_ordered"]]
        post_graph = run_by_key[required["post_graph"]]
        post_ordered = run_by_key[required["post_ordered"]]
        result["pre_post_exact_mcnemar"] = {
            "graph": mcnemar_with_hops(pre_graph, post_graph),
            "ordered": mcnemar_with_hops(pre_ordered, post_ordered),
        }
        result["pre_post_hop_stratified_cluster_bootstrap"] = stratified_cluster_bootstrap(
            pre_graph,
            pre_ordered,
            post_graph,
            post_ordered,
            args.bootstrap_replicates,
            args.bootstrap_seed,
            args.confidence,
        )

    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(
        canonical_json(
            {
                "schema": SUMMARY_SCHEMA,
                "split": result["split"],
                "runs": sorted(result["runs"]),
                "output": str(args.output),
                "output_sha256": sha256_file(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()

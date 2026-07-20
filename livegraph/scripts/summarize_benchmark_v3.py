#!/usr/bin/env python3
"""Summarize LiveGraph v3 predictions with strict paired statistics.

All joins are performed in a temporary SQLite database.  Memory use is bounded
by the number of depth-level counters, even when result files are sharded or
contain retry attempts.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Sequence

from livegraph_eval_common import SUMMARY_SCHEMA, ingest_result_files, rounded_rate


INVARIANT_VARIANTS = ("edge_order", "node_rename", "extra_distractors")
FLIP_VARIANT = "one_path_edge_flip"
DELETE_VARIANT = "edge_delete"
VARIANT_ORDER = (
    "clean",
    *INVARIANT_VARIANTS,
    FLIP_VARIANT,
    DELETE_VARIANT,
)


def _metric_cell(total: int, successful: int, parsed: int, correct: int) -> Dict[str, Any]:
    return {
        "n": total,
        "endpoint_success": rounded_rate(successful, total),
        "parse": rounded_rate(parsed, total),
        "strict_accuracy": rounded_rate(correct, total),
        "accuracy_given_parsed": rounded_rate(correct, parsed),
    }


def variant_depth_metrics(
    connection: sqlite3.Connection, table: str, run_id: str, representation: str
) -> list[Dict[str, Any]]:
    rows = connection.execute(
        f"""
        SELECT variant, depth, COUNT(*),
               SUM(status='ok'), SUM(parsed_prediction IS NOT NULL), SUM(correct)
        FROM {table}
        WHERE run_id=? AND representation=?
        GROUP BY variant, depth
        """,
        (run_id, representation),
    ).fetchall()
    order = {variant: index for index, variant in enumerate(VARIANT_ORDER)}
    rows.sort(key=lambda row: (order.get(str(row[0]), len(order)), str(row[0]), int(row[1])))
    return [
        {
            "variant": variant,
            "depth": int(depth),
            **_metric_cell(int(total), int(successful), int(parsed), int(correct)),
        }
        for variant, depth, total, successful, parsed, correct in rows
    ]


def _new_pair_counter() -> MutableMapping[str, int]:
    return defaultdict(int)


def _update_pair_counter(
    counter: MutableMapping[str, int],
    *,
    clean_prediction: str | None,
    variant_prediction: str | None,
    clean_correct: bool,
    variant_correct: bool,
    relation: str,
) -> None:
    counter["pairs"] += 1
    clean_parsed = clean_prediction is not None
    variant_parsed = variant_prediction is not None
    counter["clean_parsed"] += int(clean_parsed)
    counter["variant_parsed"] += int(variant_parsed)
    counter["both_parsed"] += int(clean_parsed and variant_parsed)
    counter["clean_correct"] += int(clean_correct)
    counter["variant_correct"] += int(variant_correct)
    counter["both_correct"] += int(clean_correct and variant_correct)
    counter["correctness_agreement"] += int(clean_correct == variant_correct)

    if relation == "same":
        consistent = clean_parsed and variant_parsed and clean_prediction == variant_prediction
    elif relation == "binary_flip":
        consistent = (
            clean_prediction in {"TRUE", "FALSE"}
            and variant_prediction in {"TRUE", "FALSE"}
            and clean_prediction != variant_prediction
        )
    elif relation == "delete_unknown":
        consistent = variant_prediction == "UNKNOWN"
        counter["clean_binary_and_delete_unknown"] += int(
            clean_prediction in {"TRUE", "FALSE"} and variant_prediction == "UNKNOWN"
        )
    else:
        raise ValueError(f"unknown pair relation: {relation}")
    counter["consistent"] += int(consistent)


def _format_pair_counter(counter: Mapping[str, int], relation: str) -> Dict[str, Any]:
    pairs = int(counter.get("pairs", 0))
    both_parsed = int(counter.get("both_parsed", 0))
    result: Dict[str, Any] = {
        "pairs": pairs,
        "clean_parse": rounded_rate(int(counter.get("clean_parsed", 0)), pairs),
        "variant_parse": rounded_rate(int(counter.get("variant_parsed", 0)), pairs),
        "both_parsed": rounded_rate(both_parsed, pairs),
        "clean_accuracy": rounded_rate(int(counter.get("clean_correct", 0)), pairs),
        "variant_accuracy": rounded_rate(int(counter.get("variant_correct", 0)), pairs),
        "both_correct": rounded_rate(int(counter.get("both_correct", 0)), pairs),
        "correctness_agreement": rounded_rate(
            int(counter.get("correctness_agreement", 0)), pairs
        ),
        "accuracy_delta_variant_minus_clean": round(
            (
                int(counter.get("variant_correct", 0))
                - int(counter.get("clean_correct", 0))
            )
            / pairs,
            8,
        )
        if pairs
        else None,
    }
    if relation == "same":
        result["prediction_invariance"] = rounded_rate(
            int(counter.get("consistent", 0)), pairs
        )
        result["prediction_invariance_given_both_parsed"] = rounded_rate(
            int(counter.get("consistent", 0)), both_parsed
        )
    elif relation == "binary_flip":
        result["causal_flip_consistency"] = rounded_rate(
            int(counter.get("consistent", 0)), pairs
        )
        result["causal_flip_consistency_given_both_parsed"] = rounded_rate(
            int(counter.get("consistent", 0)), both_parsed
        )
    else:
        result["deletion_unknown"] = rounded_rate(
            int(counter.get("consistent", 0)), pairs
        )
        result["clean_binary_and_deletion_unknown"] = rounded_rate(
            int(counter.get("clean_binary_and_delete_unknown", 0)), pairs
        )
    return result


def _pair_contract_and_overlap(
    connection: sqlite3.Connection,
    table: str,
    run_id: str,
    representation: str,
    variant: str,
    relation: str,
    min_pair_overlap: float,
) -> Dict[str, Any]:
    clean_count = int(
        connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE run_id=? AND representation=? AND variant='clean'",
            (run_id, representation),
        ).fetchone()[0]
    )
    variant_count = int(
        connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE run_id=? AND representation=? AND variant=?",
            (run_id, representation, variant),
        ).fetchone()[0]
    )
    duplicate_groups = connection.execute(
        f"""
        SELECT base_record_id, variant, COUNT(*)
        FROM {table}
        WHERE run_id=? AND representation=? AND variant IN ('clean', ?)
        GROUP BY base_record_id, variant HAVING COUNT(*) != 1 LIMIT 1
        """,
        (run_id, representation, variant),
    ).fetchone()
    if duplicate_groups is not None:
        raise ValueError(
            f"non-unique base/variant pair for run={run_id[:12]} rep={representation}: "
            f"{duplicate_groups}"
        )
    joined = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM {table} c JOIN {table} v
              ON c.run_id=v.run_id AND c.representation=v.representation
             AND c.base_record_id=v.base_record_id
            WHERE c.run_id=? AND c.representation=?
              AND c.variant='clean' AND v.variant=?
            """,
            (run_id, representation, variant),
        ).fetchone()[0]
    )
    denominator = max(clean_count, variant_count)
    overlap = joined / denominator if denominator else 0.0
    if overlap + 1e-15 < min_pair_overlap:
        raise ValueError(
            f"pair overlap gate failed for {representation}/clean<->{variant}: "
            f"joined={joined}, clean={clean_count}, variant={variant_count}, "
            f"overlap={overlap:.6f} < {min_pair_overlap:.6f}"
        )

    mismatch_condition = [
        "c.depth != v.depth",
        "c.base_semantic_sha256 != v.base_semantic_sha256",
    ]
    if relation == "same":
        mismatch_condition.append("c.label != v.label")
        if variant == "edge_order":
            mismatch_condition.append("c.semantic_sha256 != v.semantic_sha256")
    elif relation == "binary_flip":
        mismatch_condition.append(
            "NOT ((c.label='TRUE' AND v.label='FALSE') OR "
            "(c.label='FALSE' AND v.label='TRUE'))"
        )
    elif relation == "delete_unknown":
        mismatch_condition.append("v.label != 'UNKNOWN'")
    mismatches = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM {table} c JOIN {table} v
              ON c.run_id=v.run_id AND c.representation=v.representation
             AND c.base_record_id=v.base_record_id
            WHERE c.run_id=? AND c.representation=?
              AND c.variant='clean' AND v.variant=?
              AND ({' OR '.join(mismatch_condition)})
            """,
            (run_id, representation, variant),
        ).fetchone()[0]
    )
    if mismatches:
        raise ValueError(
            f"semantic pair gate failed for {representation}/clean<->{variant}: "
            f"{mismatches} mismatched pairs"
        )
    return {
        "clean_items": clean_count,
        "variant_items": variant_count,
        "intersection_pairs": joined,
        "intersection_fraction": round(overlap, 8),
        "semantic_contract_mismatches": mismatches,
    }


def paired_metrics(
    connection: sqlite3.Connection,
    table: str,
    run_id: str,
    representation: str,
    variant: str,
    relation: str,
    min_pair_overlap: float,
) -> Dict[str, Any]:
    gate = _pair_contract_and_overlap(
        connection,
        table,
        run_id,
        representation,
        variant,
        relation,
        min_pair_overlap,
    )
    aggregate = _new_pair_counter()
    by_depth: Dict[int, MutableMapping[str, int]] = defaultdict(_new_pair_counter)
    cursor = connection.execute(
        f"""
        SELECT c.depth, c.parsed_prediction, v.parsed_prediction, c.correct, v.correct
        FROM {table} c JOIN {table} v
          ON c.run_id=v.run_id AND c.representation=v.representation
         AND c.base_record_id=v.base_record_id
        WHERE c.run_id=? AND c.representation=?
          AND c.variant='clean' AND v.variant=?
        ORDER BY c.depth, c.base_record_id
        """,
        (run_id, representation, variant),
    )
    for depth, clean_prediction, variant_prediction, clean_correct, variant_correct in cursor:
        kwargs = {
            "clean_prediction": clean_prediction,
            "variant_prediction": variant_prediction,
            "clean_correct": bool(clean_correct),
            "variant_correct": bool(variant_correct),
            "relation": relation,
        }
        _update_pair_counter(aggregate, **kwargs)
        _update_pair_counter(by_depth[int(depth)], **kwargs)
    return {
        "variant": variant,
        "gate": gate,
        "overall": _format_pair_counter(aggregate, relation),
        "by_depth": [
            {"depth": depth, **_format_pair_counter(by_depth[depth], relation)}
            for depth in sorted(by_depth)
        ],
    }


def summarize_database(
    connection: sqlite3.Connection,
    table: str,
    *,
    min_pair_overlap: float = 1.0,
    allow_missing_variants: bool = False,
) -> list[Dict[str, Any]]:
    metadata_rows = connection.execute(
        f"""
        SELECT DISTINCT run_id, run_name, model, request_config_sha256, representation
        FROM {table} ORDER BY run_name, model, representation
        """
    ).fetchall()
    groups: list[Dict[str, Any]] = []
    for run_id, run_name, model, request_config_sha256, representation in metadata_rows:
        available_variants = {
            str(row[0])
            for row in connection.execute(
                f"SELECT DISTINCT variant FROM {table} WHERE run_id=? AND representation=?",
                (run_id, representation),
            ).fetchall()
        }
        missing_variants = [variant for variant in VARIANT_ORDER if variant not in available_variants]
        if missing_variants and not allow_missing_variants:
            raise ValueError(
                f"run={run_id[:12]} representation={representation} is missing variants "
                f"{missing_variants}; pass --allow-missing-variants only for a declared subset"
            )
        item_count = int(
            connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id=? AND representation=?",
                (run_id, representation),
            ).fetchone()[0]
        )
        invariance = {
            variant: paired_metrics(
                connection,
                table,
                run_id,
                representation,
                variant,
                "same",
                min_pair_overlap,
            )
            for variant in INVARIANT_VARIANTS
            if variant in available_variants
        }
        causal_flip = (
            paired_metrics(
                connection,
                table,
                run_id,
                representation,
                FLIP_VARIANT,
                "binary_flip",
                min_pair_overlap,
            )
            if FLIP_VARIANT in available_variants
            else None
        )
        deletion = (
            paired_metrics(
                connection,
                table,
                run_id,
                representation,
                DELETE_VARIANT,
                "delete_unknown",
                min_pair_overlap,
            )
            if DELETE_VARIANT in available_variants
            else None
        )
        groups.append(
            {
                "run_id": run_id,
                "run_name": run_name,
                "model": model,
                "request_config_sha256": request_config_sha256,
                "representation": representation,
                "n_items": item_count,
                "available_variants": sorted(
                    available_variants,
                    key=lambda variant: VARIANT_ORDER.index(variant)
                    if variant in VARIANT_ORDER
                    else len(VARIANT_ORDER),
                ),
                "missing_variants": missing_variants,
                "variant_by_depth": variant_depth_metrics(
                    connection, table, run_id, representation
                ),
                "paired": {
                    "invariance": invariance,
                    "causal_flip": causal_flip,
                    "deletion_unknown": deletion,
                },
            }
        )
    return groups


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
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--min-pair-overlap",
        type=float,
        default=1.0,
        help="Required clean/variant base-record intersection fraction (default: 1.0)",
    )
    parser.add_argument(
        "--allow-missing-variants",
        action="store_true",
        help="Summarize a declared subset (for example clean-only) without fabricating paired metrics",
    )
    args = parser.parse_args(argv)
    if not 0.0 <= args.min_pair_overlap <= 1.0:
        parser.error("--min-pair-overlap must be in [0,1]")
    return args


def main() -> None:
    args = parse_args()
    with tempfile.TemporaryDirectory(prefix="livegraph-summary-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "summary.sqlite3")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        ingestion = ingest_result_files(connection, "results", args.input)
        groups = summarize_database(
            connection,
            "results",
            min_pair_overlap=args.min_pair_overlap,
            allow_missing_variants=args.allow_missing_variants,
        )
        connection.close()
    payload = {
        "schema_version": SUMMARY_SCHEMA,
        "inputs": [str(path) for path in args.input],
        "min_pair_overlap": args.min_pair_overlap,
        "allow_missing_variants": args.allow_missing_variants,
        "ingestion": ingestion,
        "groups": groups,
    }
    _atomic_json_write(args.output, payload)
    overview = [
        {
            "run_name": group["run_name"],
            "representation": group["representation"],
            "n_items": group["n_items"],
        }
        for group in groups
    ]
    print(json.dumps({"output": str(args.output), "groups": overview}, indent=2))


if __name__ == "__main__":
    main()

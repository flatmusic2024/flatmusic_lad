#!/usr/bin/env python3
"""Aggregate the matched LiveGraph 3-seed SFT matrix without inventing results.

Expected prediction files (under ``--results-dir``)::

    {train_rep}_seed{seed}_{scope}_{eval_rep}.predictions.jsonl

where ``train_rep`` and ``eval_rep`` are ``typed_graph`` or ``linear_trace``;
seed 11 uses the six-variant ``full`` evaluation and seeds 23/37 use ``clean``.

The program validates every prediction against the frozen benchmark source,
enforces exact prompt identity for training-representation comparisons, and
then reports the 2x2 train-representation x eval-representation matrix.  The
crossed seed-by-item bootstrap samples seed clusters and a single synchronized
depth-stratified base-record draw shared across selected seeds.  Seed-11
perturbations are descriptive only.  Missing or incomplete inputs are fatal;
use ``--check-inputs`` for a non-writing readiness/integrity check.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sqlite3
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from livegraph_eval_common import (
    exact_mcnemar_pvalue,
    ingest_result_files,
    iter_jsonl,
    sha256_json,
    single_run_metadata,
    source_item,
)


SCHEMA_VERSION = "livegraph.sft_matrix_aggregate.v1"
ARTIFACT_SCHEMA_VERSION = "livegraph.sft_matrix_artifacts.v1"
REPRESENTATIONS = ("typed_graph", "linear_trace")
SEEDS = (11, 23, 37)
FULL_VARIANTS = (
    "clean",
    "edge_order",
    "node_rename",
    "extra_distractors",
    "one_path_edge_flip",
    "edge_delete",
)
PERTURBATIONS = FULL_VARIANTS[1:]
BANDS: tuple[tuple[str, int, int], ...] = (
    ("id_1_10", 1, 10),
    ("ood_11_32", 11, 32),
    ("all_1_32", 1, 32),
)
CELL_ORDER: tuple[tuple[str, str], ...] = (
    ("typed_graph", "typed_graph"),
    ("linear_trace", "typed_graph"),
    ("typed_graph", "linear_trace"),
    ("linear_trace", "linear_trace"),
)
CONTRAST_ORDER = (
    "graph_train_minus_linear_train__typed_eval",
    "graph_train_minus_linear_train__linear_eval",
    "training_representation_main_effect",
    "typed_eval_minus_linear_eval__graph_train",
    "typed_eval_minus_linear_eval__linear_train",
    "eval_representation_main_effect__typed_minus_linear",
    "train_by_eval_interaction",
    "matched_render_advantage",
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


class AggregationError(RuntimeError):
    """Raised when an input, pairing, or provenance contract is violated."""


class MissingInputsError(AggregationError):
    """Raised with the complete list of prediction files that are not present."""


@dataclass(frozen=True)
class InputSpec:
    train_representation: str
    seed: int
    scope: str
    eval_representation: str
    path: Path

    @property
    def key(self) -> tuple[str, int, str]:
        return self.train_representation, self.seed, self.eval_representation

    @property
    def expected_variants(self) -> tuple[str, ...]:
        return FULL_VARIANTS if self.scope == "full" else ("clean",)

    def as_dict(self) -> dict[str, Any]:
        return {
            "train_representation": self.train_representation,
            "seed": self.seed,
            "scope": self.scope,
            "eval_representation": self.eval_representation,
            "path": str(self.path),
        }


@dataclass
class ValidatedRun:
    spec: InputSpec
    table: str
    metadata: dict[str, str]
    ingestion: dict[str, int]
    file_stats: dict[str, Any]
    n_items: int
    n_clean: int


def expected_input_specs(results_dir: Path) -> list[InputSpec]:
    specs: list[InputSpec] = []
    for train_representation in REPRESENTATIONS:
        for seed in SEEDS:
            scope = "full" if seed == 11 else "clean"
            for eval_representation in REPRESENTATIONS:
                filename = (
                    f"{train_representation}_seed{seed}_{scope}_"
                    f"{eval_representation}.predictions.jsonl"
                )
                specs.append(
                    InputSpec(
                        train_representation=train_representation,
                        seed=seed,
                        scope=scope,
                        eval_representation=eval_representation,
                        path=results_dir / filename,
                    )
                )
    return specs


def require_input_files(specs: Sequence[InputSpec]) -> None:
    missing = [spec.path for spec in specs if not spec.path.is_file()]
    if missing:
        listing = "\n".join(f"  - {path}" for path in missing)
        raise MissingInputsError(
            f"missing {len(missing)} of {len(specs)} required SFT matrix result files:\n{listing}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_stats(path: Path, *, count_lines: bool = True) -> dict[str, Any]:
    digest = hashlib.sha256()
    lines = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            if count_lines:
                lines += block.count(b"\n")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "lines": lines if count_lines else None,
        "sha256": digest.hexdigest(),
    }


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AggregationError(f"benchmark manifest does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise AggregationError(f"invalid JSON in benchmark manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AggregationError(f"benchmark manifest must be a JSON object: {path}")
    return value


def _manifest_eval_entry(manifest: Mapping[str, Any], representation: str) -> Mapping[str, Any]:
    wanted = f"data/eval_{representation}.jsonl"
    files = manifest.get("files")
    if not isinstance(files, list):
        raise AggregationError("benchmark manifest.files must be a list")
    matches = [entry for entry in files if isinstance(entry, Mapping) and entry.get("path") == wanted]
    if len(matches) != 1:
        raise AggregationError(
            f"benchmark manifest must contain exactly one {wanted!r} entry; found {len(matches)}"
        )
    return matches[0]


def validate_benchmark_manifest(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = _load_json(manifest_path)
    if set(manifest.get("representations", [])) != set(REPRESENTATIONS):
        raise AggregationError(
            "benchmark manifest representations must be exactly typed_graph and linear_trace"
        )
    contract = manifest.get("paired_representation_contract")
    if not isinstance(contract, Mapping):
        raise AggregationError("benchmark manifest lacks paired_representation_contract")
    for key in ("budget_mismatches", "semantic_or_label_mismatches"):
        if contract.get(key) != 0:
            raise AggregationError(f"benchmark paired contract failed: {key}={contract.get(key)!r}")

    file_reports: dict[str, Any] = {}
    for representation in REPRESENTATIONS:
        entry = _manifest_eval_entry(manifest, representation)
        relative = entry.get("path")
        expected_sha = entry.get("sha256")
        expected_lines = entry.get("lines")
        if not isinstance(relative, str) or not isinstance(expected_sha, str):
            raise AggregationError(f"malformed eval entry for {representation}")
        source_path = manifest_path.parent / relative
        if not source_path.is_file():
            raise AggregationError(f"benchmark eval source is missing: {source_path}")
        actual = _file_stats(source_path)
        if actual["sha256"] != expected_sha:
            raise AggregationError(
                f"benchmark source hash mismatch for {source_path}: "
                f"manifest={expected_sha}, actual={actual['sha256']}"
            )
        if isinstance(expected_lines, int) and actual["lines"] != expected_lines:
            raise AggregationError(
                f"benchmark source line-count mismatch for {source_path}: "
                f"manifest={expected_lines}, actual={actual['lines']}"
            )
        file_reports[representation] = actual
    return manifest, {
        "path": str(manifest_path),
        "sha256": _sha256_file(manifest_path),
        "eval_sources": file_reports,
    }


def _create_expected_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE expected (
            representation TEXT NOT NULL,
            item_id TEXT NOT NULL,
            item_sha256 TEXT NOT NULL,
            messages_sha256 TEXT NOT NULL,
            label TEXT NOT NULL,
            depth INTEGER NOT NULL,
            variant TEXT NOT NULL,
            base_record_id TEXT NOT NULL,
            semantic_record_id TEXT NOT NULL,
            semantic_sha256 TEXT NOT NULL,
            base_semantic_sha256 TEXT NOT NULL,
            render_sha256 TEXT NOT NULL,
            PRIMARY KEY(representation, item_id)
        )
        """
    )
    connection.execute(
        "CREATE UNIQUE INDEX expected_pair_idx "
        "ON expected(representation, base_record_id, variant)"
    )


def ingest_expected_sources(
    connection: sqlite3.Connection,
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    _create_expected_table(connection)
    insert = """
        INSERT INTO expected (
            representation,item_id,item_sha256,messages_sha256,label,depth,variant,
            base_record_id,semantic_record_id,semantic_sha256,base_semantic_sha256,
            render_sha256
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """
    reports: dict[str, Any] = {}
    for representation in REPRESENTATIONS:
        entry = _manifest_eval_entry(manifest, representation)
        source_path = manifest_path.parent / str(entry["path"])
        count = 0
        variants: set[str] = set()
        depths: set[int] = set()
        for line_number, row in iter_jsonl(source_path):
            item = source_item(row, f"{source_path}:{line_number}")
            if item.representation != representation:
                raise AggregationError(
                    f"{source_path}:{line_number}: representation={item.representation!r}, "
                    f"expected {representation!r}"
                )
            try:
                connection.execute(
                    insert,
                    (
                        representation,
                        item.item_id,
                        item.item_sha256,
                        item.messages_sha256,
                        item.label,
                        item.depth,
                        item.variant,
                        item.base_record_id,
                        item.semantic_record_id,
                        item.semantic_sha256,
                        item.base_semantic_sha256,
                        item.render_sha256,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise AggregationError(
                    f"duplicate or conflicting benchmark identity at {source_path}:{line_number}: {exc}"
                ) from exc
            count += 1
            variants.add(item.variant)
            depths.add(item.depth)
        expected_lines = entry.get("lines")
        if isinstance(expected_lines, int) and count != expected_lines:
            raise AggregationError(
                f"parsed benchmark row count mismatch for {representation}: "
                f"manifest={expected_lines}, parsed={count}"
            )
        if variants != set(FULL_VARIANTS):
            raise AggregationError(
                f"benchmark variants for {representation} are {sorted(variants)}, "
                f"expected {list(FULL_VARIANTS)}"
            )
        reports[representation] = {
            "items": count,
            "clean_items": int(
                connection.execute(
                    "SELECT COUNT(*) FROM expected WHERE representation=? AND variant='clean'",
                    (representation,),
                ).fetchone()[0]
            ),
            "variants": list(FULL_VARIANTS),
            "depths": sorted(depths),
        }
    connection.commit()
    _validate_expected_cross_render_contract(connection)
    return reports


def _validate_expected_cross_render_contract(connection: sqlite3.Connection) -> None:
    counts = {
        representation: int(
            connection.execute(
                "SELECT COUNT(*) FROM expected WHERE representation=?",
                (representation,),
            ).fetchone()[0]
        )
        for representation in REPRESENTATIONS
    }
    joined = int(
        connection.execute(
            """
            SELECT COUNT(*) FROM expected g JOIN expected l
              ON g.base_record_id=l.base_record_id AND g.variant=l.variant
            WHERE g.representation='typed_graph' AND l.representation='linear_trace'
            """
        ).fetchone()[0]
    )
    if joined != counts["typed_graph"] or joined != counts["linear_trace"]:
        raise AggregationError(
            f"benchmark cross-render set mismatch: graph={counts['typed_graph']}, "
            f"linear={counts['linear_trace']}, joined={joined}"
        )
    mismatches = int(
        connection.execute(
            """
            SELECT COUNT(*) FROM expected g JOIN expected l
              ON g.base_record_id=l.base_record_id AND g.variant=l.variant
            WHERE g.representation='typed_graph' AND l.representation='linear_trace'
              AND (g.label != l.label OR g.depth != l.depth
                   OR g.semantic_record_id != l.semantic_record_id
                   OR g.semantic_sha256 != l.semantic_sha256
                   OR g.base_semantic_sha256 != l.base_semantic_sha256)
            """
        ).fetchone()[0]
    )
    if mismatches:
        raise AggregationError(
            f"benchmark cross-render semantic contract has {mismatches} mismatched pairs"
        )


def _prediction_scope_where(spec: InputSpec, alias: str = "") -> tuple[str, tuple[Any, ...]]:
    prefix = f"{alias}." if alias else ""
    if spec.scope == "full":
        placeholders = ",".join("?" for _ in FULL_VARIANTS)
        return f"{prefix}variant IN ({placeholders})", tuple(FULL_VARIANTS)
    return f"{prefix}variant='clean'", ()


def _validate_prediction_table(
    connection: sqlite3.Connection,
    table: str,
    spec: InputSpec,
) -> tuple[int, int, dict[str, Any]]:
    representations = {
        str(row[0]) for row in connection.execute(f"SELECT DISTINCT representation FROM {table}")
    }
    if representations != {spec.eval_representation}:
        raise AggregationError(
            f"{spec.path}: representations={sorted(representations)}, "
            f"expected only {spec.eval_representation!r}"
        )
    variants = {str(row[0]) for row in connection.execute(f"SELECT DISTINCT variant FROM {table}")}
    if variants != set(spec.expected_variants):
        raise AggregationError(
            f"{spec.path}: variants={sorted(variants)}, expected={list(spec.expected_variants)}"
        )

    expected_where, expected_params = _prediction_scope_where(spec, "e")
    actual_where, actual_params = _prediction_scope_where(spec, "p")
    expected_n = int(
        connection.execute(
            f"SELECT COUNT(*) FROM expected e WHERE e.representation=? AND {expected_where}",
            (spec.eval_representation, *expected_params),
        ).fetchone()[0]
    )
    actual_n = int(
        connection.execute(
            f"SELECT COUNT(*) FROM {table} p WHERE {actual_where}", actual_params
        ).fetchone()[0]
    )
    if actual_n != expected_n:
        raise AggregationError(
            f"{spec.path}: distinct completed item count={actual_n}, expected={expected_n} "
            f"for scope={spec.scope}"
        )

    join = (
        f"FROM {table} p LEFT JOIN expected e "
        "ON p.item_id=e.item_id AND e.representation=?"
    )
    extra = int(
        connection.execute(
            f"SELECT COUNT(*) {join} WHERE e.item_id IS NULL",
            (spec.eval_representation,),
        ).fetchone()[0]
    )
    missing = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM expected e LEFT JOIN {table} p ON e.item_id=p.item_id
            WHERE e.representation=? AND {expected_where} AND p.item_id IS NULL
            """,
            (spec.eval_representation, *expected_params),
        ).fetchone()[0]
    )
    mismatch_clause = " OR ".join(f"p.{field} != e.{field}" for field in IDENTITY_FIELDS)
    mismatches = int(
        connection.execute(
            f"SELECT COUNT(*) {join} WHERE e.item_id IS NOT NULL AND ({mismatch_clause})",
            (spec.eval_representation,),
        ).fetchone()[0]
    )
    if extra or missing or mismatches:
        raise AggregationError(
            f"{spec.path}: benchmark identity gate failed: extra={extra}, "
            f"missing={missing}, field_mismatches={mismatches}"
        )
    errors = int(
        connection.execute(f"SELECT COUNT(*) FROM {table} WHERE status!='ok'").fetchone()[0]
    )
    if errors:
        raise AggregationError(
            f"{spec.path}: {errors} endpoint-error items remain after retry deduplication"
        )
    duplicate_pair = connection.execute(
        f"""
        SELECT base_record_id,variant,COUNT(*) FROM {table}
        GROUP BY base_record_id,variant HAVING COUNT(*) != 1 LIMIT 1
        """
    ).fetchone()
    if duplicate_pair is not None:
        raise AggregationError(f"{spec.path}: non-unique base_record/variant group {duplicate_pair}")
    n_clean = int(
        connection.execute(f"SELECT COUNT(*) FROM {table} WHERE variant='clean'").fetchone()[0]
    )
    return actual_n, n_clean, {
        "expected_items": expected_n,
        "extra_items": extra,
        "missing_items": missing,
        "identity_mismatches": mismatches,
        "endpoint_errors": errors,
        "variants": list(spec.expected_variants),
    }


def ingest_and_validate_runs(
    connection: sqlite3.Connection, specs: Sequence[InputSpec]
) -> tuple[dict[tuple[str, int, str], ValidatedRun], list[dict[str, Any]]]:
    runs: dict[tuple[str, int, str], ValidatedRun] = {}
    reports: list[dict[str, Any]] = []
    metadata_owners: dict[tuple[str, str, str, str], tuple[str, int]] = {}
    for index, spec in enumerate(specs):
        table = f"prediction_{index}"
        ingestion = ingest_result_files(connection, table, [spec.path])
        metadata = single_run_metadata(connection, table)
        n_items, n_clean, identity_gate = _validate_prediction_table(
            connection, table, spec
        )
        file_stats = _file_stats(spec.path)
        owner = (spec.train_representation, spec.seed)
        metadata_key = (
            metadata["run_id"],
            metadata["run_name"],
            metadata["model"],
            metadata["request_config_sha256"],
        )
        prior_owner = metadata_owners.get(metadata_key)
        if prior_owner is not None and prior_owner != owner:
            raise AggregationError(
                f"indistinguishable run metadata reused for different checkpoints: "
                f"{prior_owner} and {owner}; check file naming/checkpoint routing"
            )
        metadata_owners[metadata_key] = owner
        run = ValidatedRun(
            spec=spec,
            table=table,
            metadata=metadata,
            ingestion=ingestion,
            file_stats=file_stats,
            n_items=n_items,
            n_clean=n_clean,
        )
        if spec.key in runs:
            raise AggregationError(f"duplicate run matrix key: {spec.key}")
        runs[spec.key] = run
        reports.append(
            {
                **spec.as_dict(),
                **metadata,
                "file": file_stats,
                "ingestion": ingestion,
                "identity_gate": identity_gate,
                "n_items": n_items,
                "n_clean": n_clean,
            }
        )

    for train_representation in REPRESENTATIONS:
        for seed in SEEDS:
            left = runs[(train_representation, seed, "typed_graph")].metadata
            right = runs[(train_representation, seed, "linear_trace")].metadata
            if left != right:
                raise AggregationError(
                    f"checkpoint/run metadata differs across eval renderings for "
                    f"train={train_representation}, seed={seed}: {left} != {right}"
                )
    return runs, reports


def _clean_count(connection: sqlite3.Connection, table: str) -> int:
    return int(
        connection.execute(f"SELECT COUNT(*) FROM {table} WHERE variant='clean'").fetchone()[0]
    )


def _same_prompt_gate(
    connection: sqlite3.Connection, table_a: str, table_b: str, context: str
) -> dict[str, int]:
    count_a = _clean_count(connection, table_a)
    count_b = _clean_count(connection, table_b)
    joined = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
            WHERE a.variant='clean' AND b.variant='clean'
            """
        ).fetchone()[0]
    )
    mismatches = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM {table_a} a JOIN {table_b} b ON a.item_id=b.item_id
            WHERE a.variant='clean' AND b.variant='clean'
              AND ({' OR '.join(f'a.{field} != b.{field}' for field in IDENTITY_FIELDS)})
            """
        ).fetchone()[0]
    )
    if count_a != count_b or joined != count_a or mismatches:
        raise AggregationError(
            f"same-prompt gate failed ({context}): a={count_a}, b={count_b}, "
            f"joined={joined}, identity_mismatches={mismatches}"
        )
    return {
        "a": count_a,
        "b": count_b,
        "joined": joined,
        "identity_mismatches": mismatches,
    }


def _cross_render_gate(
    connection: sqlite3.Connection, table_graph: str, table_linear: str, context: str
) -> dict[str, int]:
    count_graph = _clean_count(connection, table_graph)
    count_linear = _clean_count(connection, table_linear)
    joined = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM {table_graph} g JOIN {table_linear} l
              ON g.base_record_id=l.base_record_id
            WHERE g.variant='clean' AND l.variant='clean'
            """
        ).fetchone()[0]
    )
    mismatches = int(
        connection.execute(
            f"""
            SELECT COUNT(*) FROM {table_graph} g JOIN {table_linear} l
              ON g.base_record_id=l.base_record_id
            WHERE g.variant='clean' AND l.variant='clean'
              AND (g.label != l.label OR g.depth != l.depth
                   OR g.semantic_record_id != l.semantic_record_id
                   OR g.semantic_sha256 != l.semantic_sha256
                   OR g.base_semantic_sha256 != l.base_semantic_sha256)
            """
        ).fetchone()[0]
    )
    if count_graph != count_linear or joined != count_graph or mismatches:
        raise AggregationError(
            f"cross-render semantic gate failed ({context}): graph={count_graph}, "
            f"linear={count_linear}, joined={joined}, semantic_mismatches={mismatches}"
        )
    return {
        "graph": count_graph,
        "linear": count_linear,
        "joined": joined,
        "semantic_mismatches": mismatches,
    }


def validate_matrix_pairing(
    connection: sqlite3.Connection,
    runs: Mapping[tuple[str, int, str], ValidatedRun],
) -> dict[str, Any]:
    same_prompt: list[dict[str, Any]] = []
    cross_seed: list[dict[str, Any]] = []
    cross_render: list[dict[str, Any]] = []

    for seed in SEEDS:
        for eval_representation in REPRESENTATIONS:
            graph = runs[("typed_graph", seed, eval_representation)]
            linear = runs[("linear_trace", seed, eval_representation)]
            context = f"seed={seed}, eval={eval_representation}, graph-train vs linear-train"
            same_prompt.append(
                {"context": context, **_same_prompt_gate(connection, graph.table, linear.table, context)}
            )

    reference_seed = SEEDS[0]
    for train_representation in REPRESENTATIONS:
        for eval_representation in REPRESENTATIONS:
            reference = runs[(train_representation, reference_seed, eval_representation)]
            for seed in SEEDS[1:]:
                other = runs[(train_representation, seed, eval_representation)]
                context = (
                    f"train={train_representation}, eval={eval_representation}, "
                    f"seed={reference_seed} vs seed={seed}"
                )
                cross_seed.append(
                    {"context": context, **_same_prompt_gate(connection, reference.table, other.table, context)}
                )

    for train_representation in REPRESENTATIONS:
        for seed in SEEDS:
            graph_eval = runs[(train_representation, seed, "typed_graph")]
            linear_eval = runs[(train_representation, seed, "linear_trace")]
            context = f"train={train_representation}, seed={seed}, typed-eval vs linear-eval"
            cross_render.append(
                {
                    "context": context,
                    **_cross_render_gate(connection, graph_eval.table, linear_eval.table, context),
                }
            )

    return {
        "same_prompt_graph_train_vs_linear_train": same_prompt,
        "same_prompt_across_seeds": cross_seed,
        "semantic_identity_across_eval_renderings": cross_render,
    }


def _cell_key(train_representation: str, eval_representation: str) -> str:
    return f"train_{train_representation}__eval_{eval_representation}"


def load_clean_observations(
    connection: sqlite3.Connection,
    runs: Mapping[tuple[str, int, str], ValidatedRun],
) -> dict[int, list[dict[str, Any]]]:
    observations: dict[int, list[dict[str, Any]]] = {}
    for seed in SEEDS:
        gg = runs[("typed_graph", seed, "typed_graph")].table
        lg = runs[("linear_trace", seed, "typed_graph")].table
        gl = runs[("typed_graph", seed, "linear_trace")].table
        ll = runs[("linear_trace", seed, "linear_trace")].table
        rows: list[dict[str, Any]] = []
        cursor = connection.execute(
            f"""
            SELECT a.base_record_id,a.depth,a.label,
                   a.correct,a.parsed_prediction,
                   b.correct,b.parsed_prediction,
                   c.correct,c.parsed_prediction,
                   d.correct,d.parsed_prediction
            FROM {gg} a
            JOIN {lg} b ON a.item_id=b.item_id
            JOIN {gl} c ON a.base_record_id=c.base_record_id
            JOIN {ll} d ON c.item_id=d.item_id
            WHERE a.variant='clean' AND b.variant='clean'
              AND c.variant='clean' AND d.variant='clean'
            ORDER BY a.depth,a.base_record_id
            """
        )
        for (
            base_record_id,
            depth,
            label,
            gg_ok,
            gg_prediction,
            lg_ok,
            lg_prediction,
            gl_ok,
            gl_prediction,
            ll_ok,
            ll_prediction,
        ) in cursor:
            rows.append(
                {
                    "seed": seed,
                    "base_record_id": str(base_record_id),
                    "depth": int(depth),
                    "label": str(label),
                    "cells": {
                        _cell_key("typed_graph", "typed_graph"): int(gg_ok),
                        _cell_key("linear_trace", "typed_graph"): int(lg_ok),
                        _cell_key("typed_graph", "linear_trace"): int(gl_ok),
                        _cell_key("linear_trace", "linear_trace"): int(ll_ok),
                    },
                    "parsed": {
                        _cell_key("typed_graph", "typed_graph"): gg_prediction is not None,
                        _cell_key("linear_trace", "typed_graph"): lg_prediction is not None,
                        _cell_key("typed_graph", "linear_trace"): gl_prediction is not None,
                        _cell_key("linear_trace", "linear_trace"): ll_prediction is not None,
                    },
                }
            )
        expected = runs[("typed_graph", seed, "typed_graph")].n_clean
        if len(rows) != expected:
            raise AggregationError(
                f"2x2 clean join lost records for seed={seed}: joined={len(rows)}, expected={expected}"
            )
        observations[seed] = rows
    return observations


def _in_band(depth: int, band: tuple[str, int, int]) -> bool:
    return band[1] <= depth <= band[2]


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise AggregationError("cannot compute a mean from an empty sequence")
    return math.fsum(values) / len(values)


def _round(value: float | None, digits: int = 8) -> float | None:
    return round(value, digits) if value is not None else None


def _seed_distribution(values: Mapping[int, float]) -> dict[str, Any]:
    ordered = [float(values[seed]) for seed in SEEDS]
    return {
        "by_seed": {str(seed): _round(values[seed]) for seed in SEEDS},
        "mean": _round(_mean(ordered)),
        "min": _round(min(ordered)),
        "max": _round(max(ordered)),
        "sample_sd": _round(statistics.stdev(ordered)) if len(ordered) > 1 else None,
    }


def _optional_seed_distribution(values: Mapping[int, float | None]) -> dict[str, Any]:
    """Summarize a seed metric that can be undefined, without imputing it.

    Parsed-conditional accuracy has no denominator when a run emits zero strict
    labels.  Keeping that cell as ``null`` is preferable to silently converting
    it to zero or dropping the run without an audit trail.
    """

    defined = {seed: float(value) for seed, value in values.items() if value is not None}
    ordered = [defined[seed] for seed in SEEDS if seed in defined]
    return {
        "by_seed": {
            str(seed): _round(values[seed]) if values[seed] is not None else None
            for seed in SEEDS
        },
        "defined_seeds": [seed for seed in SEEDS if seed in defined],
        "undefined_seeds": [seed for seed in SEEDS if seed not in defined],
        "mean": _round(_mean(ordered)) if ordered else None,
        "min": _round(min(ordered)) if ordered else None,
        "max": _round(max(ordered)) if ordered else None,
        "sample_sd": _round(statistics.stdev(ordered)) if len(ordered) > 1 else None,
    }


def compute_cell_summaries(
    observations: Mapping[int, Sequence[Mapping[str, Any]]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for band in BANDS:
        band_name = band[0]
        cell_payload: dict[str, Any] = {}
        for train_representation, eval_representation in CELL_ORDER:
            cell = _cell_key(train_representation, eval_representation)
            by_seed: dict[int, float] = {}
            parse_rate_by_seed: dict[int, float] = {}
            conditional_accuracy_by_seed: dict[int, float | None] = {}
            per_seed: dict[str, Any] = {}
            for seed in SEEDS:
                subset = [row for row in observations[seed] if _in_band(int(row["depth"]), band)]
                if not subset:
                    raise AggregationError(f"band {band_name} is empty for seed={seed}")
                correct = sum(int(row["cells"][cell]) for row in subset)
                parsed = sum(int(row["parsed"][cell]) for row in subset)
                if correct > parsed:
                    raise AggregationError(
                        f"strict correct count exceeds strict parse count for "
                        f"band={band_name}, cell={cell}, seed={seed}: "
                        f"correct={correct}, parsed={parsed}"
                    )
                accuracy = correct / len(subset)
                parse_rate = parsed / len(subset)
                accuracy_given_parse = correct / parsed if parsed else None
                by_seed[seed] = accuracy
                parse_rate_by_seed[seed] = parse_rate
                conditional_accuracy_by_seed[seed] = accuracy_given_parse
                per_seed[str(seed)] = {
                    "n": len(subset),
                    "correct": correct,
                    "accuracy": _round(accuracy),
                    "parsed": parsed,
                    "parse_rate": _round(parse_rate),
                    "accuracy_given_parse": _round(accuracy_given_parse),
                }
                csv_rows.append(
                    {
                        "band": band_name,
                        "train_representation": train_representation,
                        "eval_representation": eval_representation,
                        "row_type": "seed",
                        "seed": seed,
                        "n": len(subset),
                        "correct": correct,
                        "accuracy": _round(accuracy),
                        "parsed": parsed,
                        "parse_rate": _round(parse_rate),
                        "accuracy_given_parse": _round(accuracy_given_parse),
                        "mean": "",
                        "min": "",
                        "max": "",
                        "sample_sd": "",
                        "parse_rate_mean": "",
                        "parse_rate_min": "",
                        "parse_rate_max": "",
                        "parse_rate_sample_sd": "",
                        "accuracy_given_parse_mean": "",
                        "accuracy_given_parse_min": "",
                        "accuracy_given_parse_max": "",
                        "accuracy_given_parse_sample_sd": "",
                        "accuracy_given_parse_defined_seeds": "",
                    }
                )
            distribution = _seed_distribution(by_seed)
            parse_distribution = _seed_distribution(parse_rate_by_seed)
            conditional_distribution = _optional_seed_distribution(
                conditional_accuracy_by_seed
            )
            cell_payload[cell] = {
                "per_seed": per_seed,
                "across_seeds": distribution,
                "endpoint_decomposition_across_seeds": {
                    "strict_parse_rate": parse_distribution,
                    "accuracy_given_parse": conditional_distribution,
                },
            }
            csv_rows.append(
                {
                    "band": band_name,
                    "train_representation": train_representation,
                    "eval_representation": eval_representation,
                    "row_type": "across_seeds",
                    "seed": "",
                    "n": per_seed[str(SEEDS[0])]["n"],
                    "correct": "",
                    "accuracy": "",
                    "parsed": "",
                    "parse_rate": "",
                    "accuracy_given_parse": "",
                    "mean": distribution["mean"],
                    "min": distribution["min"],
                    "max": distribution["max"],
                    "sample_sd": distribution["sample_sd"],
                    "parse_rate_mean": parse_distribution["mean"],
                    "parse_rate_min": parse_distribution["min"],
                    "parse_rate_max": parse_distribution["max"],
                    "parse_rate_sample_sd": parse_distribution["sample_sd"],
                    "accuracy_given_parse_mean": conditional_distribution["mean"],
                    "accuracy_given_parse_min": conditional_distribution["min"],
                    "accuracy_given_parse_max": conditional_distribution["max"],
                    "accuracy_given_parse_sample_sd": conditional_distribution["sample_sd"],
                    "accuracy_given_parse_defined_seeds": ",".join(
                        str(seed) for seed in conditional_distribution["defined_seeds"]
                    ),
                }
            )
        payload[band_name] = {
            "depth_min": band[1],
            "depth_max": band[2],
            "cells": cell_payload,
        }
    return payload, csv_rows


def compute_paired_train_effects(
    observations: Mapping[int, Sequence[Mapping[str, Any]]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for band in BANDS:
        band_name = band[0]
        eval_payload: dict[str, Any] = {}
        for eval_representation in REPRESENTATIONS:
            graph_cell = _cell_key("typed_graph", eval_representation)
            linear_cell = _cell_key("linear_trace", eval_representation)
            seed_deltas: dict[int, float] = {}
            per_seed: dict[str, Any] = {}
            for seed in SEEDS:
                subset = [row for row in observations[seed] if _in_band(int(row["depth"]), band)]
                graph_correct = sum(int(row["cells"][graph_cell]) for row in subset)
                linear_correct = sum(int(row["cells"][linear_cell]) for row in subset)
                graph_wrong_linear_right = sum(
                    int(row["cells"][graph_cell] == 0 and row["cells"][linear_cell] == 1)
                    for row in subset
                )
                graph_right_linear_wrong = sum(
                    int(row["cells"][graph_cell] == 1 and row["cells"][linear_cell] == 0)
                    for row in subset
                )
                delta = (graph_correct - linear_correct) / len(subset)
                seed_deltas[seed] = delta
                record = {
                    "n": len(subset),
                    "graph_train_correct": graph_correct,
                    "linear_train_correct": linear_correct,
                    "graph_train_accuracy": _round(graph_correct / len(subset)),
                    "linear_train_accuracy": _round(linear_correct / len(subset)),
                    "graph_train_minus_linear_train": _round(delta),
                    "discordant": {
                        "graph_wrong_linear_right": graph_wrong_linear_right,
                        "graph_right_linear_wrong": graph_right_linear_wrong,
                    },
                    "exact_mcnemar_two_sided_p": _round(
                        exact_mcnemar_pvalue(
                            graph_wrong_linear_right, graph_right_linear_wrong
                        ),
                        12,
                    ),
                }
                per_seed[str(seed)] = record
                csv_rows.append(
                    {
                        "band": band_name,
                        "eval_representation": eval_representation,
                        "seed": seed,
                        **{key: value for key, value in record.items() if key != "discordant"},
                        **record["discordant"],
                    }
                )
            eval_payload[eval_representation] = {
                "per_seed": per_seed,
                "across_seeds": _seed_distribution(seed_deltas),
            }
        payload[band_name] = eval_payload
    return payload, csv_rows


def _contrast_vector(cells: Mapping[str, int]) -> tuple[float, ...]:
    gg = float(cells[_cell_key("typed_graph", "typed_graph")])
    lg = float(cells[_cell_key("linear_trace", "typed_graph")])
    gl = float(cells[_cell_key("typed_graph", "linear_trace")])
    ll = float(cells[_cell_key("linear_trace", "linear_trace")])
    typed_eval_train_effect = gg - lg
    linear_eval_train_effect = gl - ll
    train_main = (typed_eval_train_effect + linear_eval_train_effect) / 2.0
    graph_train_eval_effect = gg - gl
    linear_train_eval_effect = lg - ll
    eval_main = (graph_train_eval_effect + linear_train_eval_effect) / 2.0
    interaction = typed_eval_train_effect - linear_eval_train_effect
    matched_render_advantage = interaction / 2.0
    return (
        typed_eval_train_effect,
        linear_eval_train_effect,
        train_main,
        graph_train_eval_effect,
        linear_train_eval_effect,
        eval_main,
        interaction,
        matched_render_advantage,
    )


def _effective_bootstrap_seed(base_seed: int, band_name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{band_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def hierarchical_seed_record_bootstrap(
    observations: Mapping[int, Sequence[Mapping[str, Any]]],
    band: tuple[str, int, int],
    *,
    replicates: int,
    seed: int,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Crossed seed-by-item, depth-stratified percentile bootstrap.

    Every lower-level draw resamples a complete paired 2x2 correctness vector,
    so all cells and all derived contrasts stay synchronized.  Resampling
    separately within each observed depth preserves the frozen benchmark's
    target depth mixture instead of adding avoidable depth-composition noise.
    """

    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - plotting already depends on NumPy.
        raise AggregationError("NumPy is required for the crossed seed-by-item bootstrap") from exc

    arrays: list[dict[int, Any]] = []
    seed_point_values: dict[str, dict[int, float]] = {
        contrast: {} for contrast in CONTRAST_ORDER
    }
    expected_depth_counts: dict[int, int] | None = None
    expected_depth_ids: dict[int, list[str]] | None = None
    for seed_value in SEEDS:
        subset = [row for row in observations[seed_value] if _in_band(int(row["depth"]), band)]
        if not subset:
            raise AggregationError(f"cannot bootstrap empty band {band[0]} for seed={seed_value}")
        depth_arrays: dict[int, Any] = {}
        for depth in sorted({int(row["depth"]) for row in subset}):
            depth_rows = [row for row in subset if int(row["depth"]) == depth]
            depth_arrays[depth] = np.asarray(
                [_contrast_vector(row["cells"]) for row in depth_rows],
                dtype=np.float64,
            )
        depth_counts = {depth: int(array.shape[0]) for depth, array in depth_arrays.items()}
        depth_ids = {
            depth: [
                str(row["base_record_id"])
                for row in subset
                if int(row["depth"]) == depth
            ]
            for depth in depth_arrays
        }
        if expected_depth_counts is None:
            expected_depth_counts = depth_counts
            expected_depth_ids = depth_ids
        elif depth_counts != expected_depth_counts:
            raise AggregationError(
                f"bootstrap depth strata differ across seeds in {band[0]}: "
                f"seed={seed_value}, expected={expected_depth_counts}, actual={depth_counts}"
            )
        elif depth_ids != expected_depth_ids:
            raise AggregationError(
                f"crossed bootstrap item ordering differs across seeds in {band[0]}: "
                f"seed={seed_value}"
            )
        arrays.append(depth_arrays)
        array = np.concatenate(list(depth_arrays.values()), axis=0)
        for index, contrast in enumerate(CONTRAST_ORDER):
            seed_point_values[contrast][seed_value] = float(array[:, index].mean())

    effective_seed = _effective_bootstrap_seed(seed, band[0])
    rng = np.random.default_rng(effective_seed)
    bootstrap_values = np.empty((replicates, len(CONTRAST_ORDER)), dtype=np.float64)
    n_seed_draws = len(SEEDS)
    offset = 0
    while offset < replicates:
        batch = min(chunk_size, replicates - offset)
        selected_seeds = rng.integers(0, len(SEEDS), size=(batch, n_seed_draws))
        # Items are crossed with seeds in this benchmark.  Draw one set of
        # depth-stratified item indices per replicate and apply it to every
        # selected seed cluster, preserving shared item-difficulty covariance.
        shared_item_indices = {
            depth: rng.integers(0, count, size=(batch, count))
            for depth, count in expected_depth_counts.items()
        }
        batch_values = np.zeros((batch, len(CONTRAST_ORDER)), dtype=np.float64)
        for draw_position in range(n_seed_draws):
            chosen = selected_seeds[:, draw_position]
            for source_index, depth_arrays in enumerate(arrays):
                mask = np.flatnonzero(chosen == source_index)
                if mask.size == 0:
                    continue
                sampled_sums = np.zeros(
                    (mask.size, len(CONTRAST_ORDER)), dtype=np.float64
                )
                sampled_n = 0
                for depth, array in depth_arrays.items():
                    sampled_indices = shared_item_indices[depth][mask]
                    sampled_sums += array[sampled_indices].sum(axis=1)
                    sampled_n += int(array.shape[0])
                sampled_means = sampled_sums / sampled_n
                batch_values[mask] += sampled_means
        bootstrap_values[offset : offset + batch] = batch_values / n_seed_draws
        offset += batch

    lower = np.quantile(bootstrap_values, 0.025, axis=0, method="linear")
    upper = np.quantile(bootstrap_values, 0.975, axis=0, method="linear")
    contrasts: dict[str, Any] = {}
    for index, contrast in enumerate(CONTRAST_ORDER):
        distribution = _seed_distribution(seed_point_values[contrast])
        leave_one_seed_out = {
            str(omitted_seed): _round(
                _mean(
                    [
                        value
                        for retained_seed, value in seed_point_values[contrast].items()
                        if retained_seed != omitted_seed
                    ]
                )
            )
            for omitted_seed in SEEDS
        }
        contrasts[contrast] = {
            "seed_values": distribution["by_seed"],
            "seed_mean": distribution["mean"],
            "seed_min": distribution["min"],
            "seed_max": distribution["max"],
            "seed_sample_sd": distribution["sample_sd"],
            "leave_one_seed_out_means": leave_one_seed_out,
            "leave_one_seed_out_min": _round(min(leave_one_seed_out.values())),
            "leave_one_seed_out_max": _round(max(leave_one_seed_out.values())),
            "crossed_seed_by_item_percentile95": [
                _round(float(lower[index])),
                _round(float(upper[index])),
            ],
            # Retained as a compatibility alias for older readers of the v1 schema.
            "hierarchical_percentile95": [
                _round(float(lower[index])),
                _round(float(upper[index])),
            ],
        }
    return {
        "method": (
            "crossed seed-by-item paired percentile bootstrap: sample 3 seed clusters "
            "with replacement, then sample one synchronized set of base_record rows "
            "within depth strata and apply it to every selected seed"
        ),
        "hierarchy": {
            "top_level": "training seed",
            "crossed_level": "paired base_record_id shared across training seeds",
            "lower_level_stratification": "reasoning depth (fixed observed counts)",
        },
        "shared_item_resample_across_selected_seeds": True,
        "small_cluster_caveat": (
            "Only three seed clusters are available; percentile intervals are reported "
            "with seed values/ranges and leave-one-seed-out means for transparency."
        ),
        "base_seed": seed,
        "effective_band_seed": effective_seed,
        "replicates": replicates,
        "seed_clusters": list(SEEDS),
        "depth_stratum_counts_per_seed": expected_depth_counts,
        "contrast_definitions": {
            "graph_train_minus_linear_train__typed_eval": "Y(graph train, typed eval) - Y(linear train, typed eval)",
            "graph_train_minus_linear_train__linear_eval": "Y(graph train, linear eval) - Y(linear train, linear eval)",
            "training_representation_main_effect": "average of the two graph-train minus linear-train simple effects",
            "typed_eval_minus_linear_eval__graph_train": "Y(graph train, typed eval) - Y(graph train, linear eval)",
            "typed_eval_minus_linear_eval__linear_train": "Y(linear train, typed eval) - Y(linear train, linear eval)",
            "eval_representation_main_effect__typed_minus_linear": "average typed-eval minus linear-eval effect across training representations",
            "train_by_eval_interaction": "train-representation effect under typed eval minus that under linear eval",
            "matched_render_advantage": "average matched-render accuracy minus mismatched-render accuracy; one half of the interaction",
        },
        "contrasts": contrasts,
    }


def compute_factorial_contrasts(
    observations: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for band in BANDS:
        result = hierarchical_seed_record_bootstrap(
            observations,
            band,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        )
        payload[band[0]] = result
        for contrast, stats in result["contrasts"].items():
            for seed in SEEDS:
                csv_rows.append(
                    {
                        "band": band[0],
                        "contrast": contrast,
                        "row_type": "seed",
                        "seed": seed,
                        "omitted_seed": "",
                        "estimate": stats["seed_values"][str(seed)],
                        "seed_mean": "",
                        "seed_min": "",
                        "seed_max": "",
                        "seed_sample_sd": "",
                        "leave_one_seed_out_min": "",
                        "leave_one_seed_out_max": "",
                        "bootstrap_ci95_low": "",
                        "bootstrap_ci95_high": "",
                        "bootstrap_replicates": "",
                        "bootstrap_seed": "",
                    }
                )
            for omitted_seed in SEEDS:
                csv_rows.append(
                    {
                        "band": band[0],
                        "contrast": contrast,
                        "row_type": "leave_one_seed_out",
                        "seed": "",
                        "omitted_seed": omitted_seed,
                        "estimate": stats["leave_one_seed_out_means"][str(omitted_seed)],
                        "seed_mean": "",
                        "seed_min": "",
                        "seed_max": "",
                        "seed_sample_sd": "",
                        "leave_one_seed_out_min": "",
                        "leave_one_seed_out_max": "",
                        "bootstrap_ci95_low": "",
                        "bootstrap_ci95_high": "",
                        "bootstrap_replicates": "",
                        "bootstrap_seed": "",
                    }
                )
            csv_rows.append(
                {
                    "band": band[0],
                    "contrast": contrast,
                    "row_type": "aggregate",
                    "seed": "",
                    "omitted_seed": "",
                    "estimate": stats["seed_mean"],
                    "seed_mean": stats["seed_mean"],
                    "seed_min": stats["seed_min"],
                    "seed_max": stats["seed_max"],
                    "seed_sample_sd": stats["seed_sample_sd"],
                    "leave_one_seed_out_min": stats["leave_one_seed_out_min"],
                    "leave_one_seed_out_max": stats["leave_one_seed_out_max"],
                    "bootstrap_ci95_low": stats["hierarchical_percentile95"][0],
                    "bootstrap_ci95_high": stats["hierarchical_percentile95"][1],
                    "bootstrap_replicates": result["replicates"],
                    "bootstrap_seed": result["effective_band_seed"],
                }
            )
    return payload, csv_rows


def compute_depth_curve_rows(
    observations: Mapping[int, Sequence[Mapping[str, Any]]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for train_representation, eval_representation in CELL_ORDER:
        cell = _cell_key(train_representation, eval_representation)
        depths = sorted({int(row["depth"]) for seed in SEEDS for row in observations[seed]})
        for depth in depths:
            rates: dict[int, float] = {}
            n_by_seed: dict[int, int] = {}
            for seed in SEEDS:
                subset = [row for row in observations[seed] if int(row["depth"]) == depth]
                if not subset:
                    raise AggregationError(
                        f"depth curve missing depth={depth} for train={train_representation}, "
                        f"eval={eval_representation}, seed={seed}"
                    )
                correct = sum(int(row["cells"][cell]) for row in subset)
                rate = correct / len(subset)
                rates[seed] = rate
                n_by_seed[seed] = len(subset)
                rows.append(
                    {
                        "train_representation": train_representation,
                        "eval_representation": eval_representation,
                        "depth": depth,
                        "row_type": "seed",
                        "seed": seed,
                        "n": len(subset),
                        "correct": correct,
                        "accuracy": _round(rate),
                        "mean": "",
                        "min": "",
                        "max": "",
                    }
                )
            rows.append(
                {
                    "train_representation": train_representation,
                    "eval_representation": eval_representation,
                    "depth": depth,
                    "row_type": "across_seeds",
                    "seed": "",
                    "n": n_by_seed[SEEDS[0]],
                    "correct": "",
                    "accuracy": "",
                    "mean": _round(_mean(list(rates.values()))),
                    "min": _round(min(rates.values())),
                    "max": _round(max(rates.values())),
                }
            )
    return rows


def compute_seed11_robustness(
    connection: sqlite3.Connection,
    runs: Mapping[tuple[str, int, str], ValidatedRun],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload: dict[str, Any] = {
        "seed": 11,
        "inference": "descriptive paired metrics only; no confidence intervals or p-values",
        "cells": {},
    }
    csv_rows: list[dict[str, Any]] = []
    for train_representation, eval_representation in CELL_ORDER:
        run = runs[(train_representation, 11, eval_representation)]
        cell = _cell_key(train_representation, eval_representation)
        cell_payload: dict[str, Any] = {}
        for variant in PERTURBATIONS:
            records = list(
                connection.execute(
                    f"""
                    SELECT c.correct,v.correct,c.parsed_prediction,v.parsed_prediction
                    FROM {run.table} c JOIN {run.table} v
                      ON c.base_record_id=v.base_record_id
                    WHERE c.variant='clean' AND v.variant=?
                    ORDER BY c.depth,c.base_record_id
                    """,
                    (variant,),
                )
            )
            if len(records) != run.n_clean:
                raise AggregationError(
                    f"seed11 robustness pairing lost records for {cell}/{variant}: "
                    f"pairs={len(records)}, expected={run.n_clean}"
                )
            n = len(records)
            clean_correct = sum(int(row[0]) for row in records)
            variant_correct = sum(int(row[1]) for row in records)
            both_parsed = sum(int(row[2] is not None and row[3] is not None) for row in records)
            correctness_agreement = sum(int(bool(row[0]) == bool(row[1])) for row in records)
            if variant in {"edge_order", "node_rename", "extra_distractors"}:
                semantic_metric = "prediction_invariance"
                semantic_count = sum(
                    int(row[2] is not None and row[3] is not None and row[2] == row[3])
                    for row in records
                )
            elif variant == "one_path_edge_flip":
                semantic_metric = "binary_prediction_reversal"
                semantic_count = sum(
                    int(
                        row[2] in {"TRUE", "FALSE"}
                        and row[3] in {"TRUE", "FALSE"}
                        and row[2] != row[3]
                    )
                    for row in records
                )
            else:
                semantic_metric = "deletion_unknown"
                semantic_count = sum(int(row[3] == "UNKNOWN") for row in records)
            record = {
                "pairs": n,
                "clean_correct": clean_correct,
                "variant_correct": variant_correct,
                "clean_accuracy": _round(clean_correct / n),
                "variant_accuracy": _round(variant_correct / n),
                "accuracy_delta_variant_minus_clean": _round(
                    (variant_correct - clean_correct) / n
                ),
                "both_parsed": both_parsed,
                "correctness_agreement_count": correctness_agreement,
                "correctness_agreement_rate": _round(correctness_agreement / n),
                "semantic_metric": semantic_metric,
                "semantic_consistency_count": semantic_count,
                "semantic_consistency_rate": _round(semantic_count / n),
            }
            cell_payload[variant] = record
            csv_rows.append(
                {
                    "seed": 11,
                    "train_representation": train_representation,
                    "eval_representation": eval_representation,
                    "cell": cell,
                    "variant": variant,
                    **record,
                }
            )
        payload["cells"][cell] = cell_payload
    return payload, csv_rows


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_csv_write(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise AggregationError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    fieldnames = list(rows[0].keys())
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_depth_curves(source_csv: Path, pdf_path: Path, png_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _read_csv(source_csv)
    colors = {"typed_graph": "#0072B2", "linear_trace": "#D55E00"}
    labels = {"typed_graph": "Typed-graph SFT", "linear_trace": "Linear-trace SFT"}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True, constrained_layout=True)
    for axis, eval_representation in zip(axes, REPRESENTATIONS):
        for train_representation in REPRESENTATIONS:
            seed_rows = [
                row
                for row in rows
                if row["eval_representation"] == eval_representation
                and row["train_representation"] == train_representation
                and row["row_type"] == "seed"
            ]
            for seed in SEEDS:
                selected = sorted(
                    (row for row in seed_rows if int(row["seed"]) == seed),
                    key=lambda row: int(row["depth"]),
                )
                axis.plot(
                    [int(row["depth"]) for row in selected],
                    [float(row["accuracy"]) for row in selected],
                    color=colors[train_representation],
                    alpha=0.20,
                    linewidth=0.85,
                )
            aggregate = sorted(
                (
                    row
                    for row in rows
                    if row["eval_representation"] == eval_representation
                    and row["train_representation"] == train_representation
                    and row["row_type"] == "across_seeds"
                ),
                key=lambda row: int(row["depth"]),
            )
            x = [int(row["depth"]) for row in aggregate]
            mean = [float(row["mean"]) for row in aggregate]
            low = [float(row["min"]) for row in aggregate]
            high = [float(row["max"]) for row in aggregate]
            axis.fill_between(x, low, high, color=colors[train_representation], alpha=0.10)
            axis.plot(
                x,
                mean,
                color=colors[train_representation],
                linewidth=2.2,
                marker="o",
                markersize=2.6,
                label=labels[train_representation],
            )
        axis.axvline(10.5, color="#555555", linestyle="--", linewidth=1.0)
        axis.text(10.75, 0.045, "OOD depth", rotation=90, color="#555555", fontsize=8)
        axis.set_title(f"Evaluation rendering: {eval_representation.replace('_', ' ')}")
        axis.set_xlabel("Reasoning depth")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    axes[0].set_ylabel("Strict accuracy")
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("Matched SFT depth generalization (three seeds)", fontsize=12)
    metadata = {"Creator": "aggregate_sft_matrix.py", "CreationDate": None, "ModDate": None}
    fig.savefig(pdf_path, bbox_inches="tight", metadata=metadata)
    fig.savefig(png_path, bbox_inches="tight", dpi=300, metadata={"Software": "aggregate_sft_matrix.py"})
    plt.close(fig)


def plot_robustness(source_csv: Path, pdf_path: Path, png_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = _read_csv(source_csv)
    cell_labels = {
        _cell_key("typed_graph", "typed_graph"): "G train / G eval",
        _cell_key("linear_trace", "typed_graph"): "L train / G eval",
        _cell_key("typed_graph", "linear_trace"): "G train / L eval",
        _cell_key("linear_trace", "linear_trace"): "L train / L eval",
    }
    colors = ("#0072B2", "#56B4E9", "#D55E00", "#E69F00")
    short_variant = {
        "edge_order": "Order",
        "node_rename": "Rename",
        "extra_distractors": "Distractors",
        "one_path_edge_flip": "Edge flip",
        "edge_delete": "Edge delete",
    }
    x = np.arange(len(PERTURBATIONS), dtype=float)
    width = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), constrained_layout=True)
    for cell_index, (train_representation, eval_representation) in enumerate(CELL_ORDER):
        cell = _cell_key(train_representation, eval_representation)
        selected = {row["variant"]: row for row in rows if row["cell"] == cell}
        deltas = [float(selected[variant]["accuracy_delta_variant_minus_clean"]) for variant in PERTURBATIONS]
        consistency = [float(selected[variant]["semantic_consistency_rate"]) for variant in PERTURBATIONS]
        offset = (cell_index - 1.5) * width
        axes[0].bar(
            x + offset,
            deltas,
            width,
            color=colors[cell_index],
            label=cell_labels[cell],
        )
        axes[1].bar(x + offset, consistency, width, color=colors[cell_index])
    variant_labels = [short_variant[variant] for variant in PERTURBATIONS]
    axes[0].axhline(0.0, color="#333333", linewidth=0.8)
    axes[0].set_ylabel("Variant − clean accuracy")
    axes[0].set_title("Accuracy change")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_ylabel("Paired semantic consistency")
    axes[1].set_title("Invariance / flip / deletion consistency")
    for axis in axes:
        axis.set_xticks(x, variant_labels, rotation=25, ha="right")
        axis.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    fig.suptitle("Seed-11 perturbation robustness (descriptive)", fontsize=12)
    metadata = {"Creator": "aggregate_sft_matrix.py", "CreationDate": None, "ModDate": None}
    fig.savefig(pdf_path, bbox_inches="tight", metadata=metadata)
    fig.savefig(png_path, bbox_inches="tight", dpi=300, metadata={"Software": "aggregate_sft_matrix.py"})
    plt.close(fig)


def _artifact_record(path: Path) -> dict[str, Any]:
    stats = _file_stats(path, count_lines=path.suffix in {".csv", ".json", ".jsonl"})
    return stats


def validate_inputs(
    *,
    specs: Sequence[InputSpec],
    manifest_path: Path,
    database_path: Path,
) -> tuple[
    sqlite3.Connection,
    dict[tuple[str, int, str], ValidatedRun],
    dict[str, Any],
]:
    require_input_files(specs)
    manifest, manifest_report = validate_benchmark_manifest(manifest_path)
    connection = sqlite3.connect(database_path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    expected_report = ingest_expected_sources(connection, manifest_path, manifest)
    runs, input_reports = ingest_and_validate_runs(connection, specs)
    pairing_report = validate_matrix_pairing(connection, runs)
    report = {
        "status": "ok",
        "benchmark_manifest": manifest_report,
        "expected_sources": expected_report,
        "inputs": input_reports,
        "pairing_gates": pairing_report,
    }
    return connection, runs, report


def aggregate(
    *,
    results_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    bootstrap_replicates: int,
    bootstrap_seed: int,
    check_inputs: bool = False,
    skip_figures: bool = False,
) -> dict[str, Any]:
    specs = expected_input_specs(results_dir)
    require_input_files(specs)
    with tempfile.TemporaryDirectory(prefix="livegraph-sft-matrix-") as temp_dir:
        database_path = Path(temp_dir) / "matrix.sqlite3"
        connection, runs, validation = validate_inputs(
            specs=specs,
            manifest_path=manifest_path,
            database_path=database_path,
        )
        if check_inputs:
            connection.close()
            return {
                "schema_version": SCHEMA_VERSION,
                "mode": "check-inputs",
                **validation,
            }

        observations = load_clean_observations(connection, runs)
        cells, cell_rows = compute_cell_summaries(observations)
        paired, paired_rows = compute_paired_train_effects(observations)
        contrasts, contrast_rows = compute_factorial_contrasts(
            observations,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
        )
        depth_rows = compute_depth_curve_rows(observations)
        robustness, robustness_rows = compute_seed11_robustness(connection, runs)
        connection.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": output_dir / "sft_matrix_summary.json",
        "cells_csv": output_dir / "sft_matrix_cells.csv",
        "paired_csv": output_dir / "sft_matrix_paired_train_effects.csv",
        "contrasts_csv": output_dir / "sft_matrix_factorial_contrasts.csv",
        "depth_csv": output_dir / "sft_matrix_depth_curves.csv",
        "robustness_csv": output_dir / "sft_matrix_robustness_seed11.csv",
        "depth_pdf": output_dir / "sft_matrix_depth_curves.pdf",
        "depth_png": output_dir / "sft_matrix_depth_curves.png",
        "robustness_pdf": output_dir / "sft_matrix_robustness_seed11.pdf",
        "robustness_png": output_dir / "sft_matrix_robustness_seed11.png",
        "artifact_manifest": output_dir / "sft_matrix_artifact_manifest.json",
    }
    _atomic_csv_write(paths["cells_csv"], cell_rows)
    _atomic_csv_write(paths["paired_csv"], paired_rows)
    _atomic_csv_write(paths["contrasts_csv"], contrast_rows)
    _atomic_csv_write(paths["depth_csv"], depth_rows)
    _atomic_csv_write(paths["robustness_csv"], robustness_rows)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "script": str(Path(__file__).resolve()),
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "python": platform.python_version(),
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_replicates": bootstrap_replicates,
        },
        "design": {
            "training_representations": list(REPRESENTATIONS),
            "evaluation_representations": list(REPRESENTATIONS),
            "seeds": list(SEEDS),
            "bands": [
                {"name": name, "depth_min": low, "depth_max": high}
                for name, low, high in BANDS
            ],
            "seed11_perturbations": list(PERTURBATIONS),
            "endpoint_metrics": {
                "strict_accuracy": (
                    "exact-label correctness over every endpoint-successful item; "
                    "an unparsed response counts as incorrect"
                ),
                "strict_parse_rate": (
                    "fraction whose whitespace-stripped response is exactly TRUE, "
                    "FALSE, or UNKNOWN"
                ),
                "accuracy_given_parse": (
                    "exact-label correctness divided by strict parsed responses; "
                    "descriptive and null when no response parses"
                ),
            },
        },
        "validation": validation,
        "matrix_accuracy": cells,
        "paired_graph_train_minus_linear_train": paired,
        "factorial_contrasts": contrasts,
        "seed11_robustness": robustness,
    }
    _atomic_json_write(paths["summary"], summary)

    generated_figures: list[Path] = []
    if not skip_figures:
        plot_depth_curves(paths["depth_csv"], paths["depth_pdf"], paths["depth_png"])
        plot_robustness(
            paths["robustness_csv"], paths["robustness_pdf"], paths["robustness_png"]
        )
        generated_figures = [
            paths["depth_pdf"],
            paths["depth_png"],
            paths["robustness_pdf"],
            paths["robustness_png"],
        ]

    artifact_paths = [
        paths["summary"],
        paths["cells_csv"],
        paths["paired_csv"],
        paths["contrasts_csv"],
        paths["depth_csv"],
        paths["robustness_csv"],
        *generated_figures,
    ]
    artifacts = {path.name: _artifact_record(path) for path in artifact_paths}
    manifest_payload = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "script": _artifact_record(Path(__file__).resolve()),
        "benchmark_manifest": validation["benchmark_manifest"],
        "prediction_inputs": [report["file"] for report in validation["inputs"]],
        "artifacts": artifacts,
        "figure_sources": {
            "sft_matrix_depth_curves.pdf": {
                "source_csv": paths["depth_csv"].name,
                "source_csv_sha256": artifacts[paths["depth_csv"].name]["sha256"],
            },
            "sft_matrix_depth_curves.png": {
                "source_csv": paths["depth_csv"].name,
                "source_csv_sha256": artifacts[paths["depth_csv"].name]["sha256"],
            },
            "sft_matrix_robustness_seed11.pdf": {
                "source_csv": paths["robustness_csv"].name,
                "source_csv_sha256": artifacts[paths["robustness_csv"].name]["sha256"],
            },
            "sft_matrix_robustness_seed11.png": {
                "source_csv": paths["robustness_csv"].name,
                "source_csv_sha256": artifacts[paths["robustness_csv"].name]["sha256"],
            },
        }
        if generated_figures
        else {},
    }
    _atomic_json_write(paths["artifact_manifest"], manifest_payload)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "aggregate",
        "output_dir": str(output_dir),
        "summary": str(paths["summary"]),
        "artifact_manifest": str(paths["artifact_manifest"]),
        "artifacts": sorted(path.name for path in [*artifact_paths, paths["artifact_manifest"]]),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--manifest", type=Path, default=root / "manifest.json")
    parser.add_argument("--output-dir", type=Path, default=root / "results" / "sft_matrix")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260718)
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Validate all 12 files and benchmark identities, print a report, and write nothing",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Write JSON/CSV only (useful for minimal offline test environments)",
    )
    args = parser.parse_args(argv)
    if args.bootstrap_replicates <= 0:
        parser.error("--bootstrap-replicates must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = aggregate(
            results_dir=args.results_dir,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
            check_inputs=args.check_inputs,
            skip_figures=args.skip_figures,
        )
    except (AggregationError, ValueError, sqlite3.Error) as exc:
        print(f"SFT MATRIX INPUT/AGGREGATION ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

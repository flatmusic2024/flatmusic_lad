#!/usr/bin/env python3
"""Freeze every UNKNOWN-label edge-deletion item byte-for-byte from LiveGraph v3.

The benchmark already contains one ``edge_delete`` record for every held-out
base record and representation.  This script does not select, render, or
normalize those records: it concatenates the original source JSONL lines in
source order.  The deterministic manifest binds the source files, frozen
files, per-depth counts, and the semantic identity shared across views.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from livegraph_eval_common import source_item


SCHEMA_VERSION = "livegraph.edge_delete_unknown_subset.v1"
REPRESENTATIONS = ("typed_graph", "linear_trace")
VARIANT = "edge_delete"
LABEL = "UNKNOWN"
DEPTHS = tuple(range(1, 33))
EXPECTED_PER_DEPTH = 100
EXPECTED_PER_VIEW = len(DEPTHS) * EXPECTED_PER_DEPTH
EXPECTED_SOURCE_ROWS = 19_200
IDENTICAL_FIELDS = (
    "base_record_id",
    "base_semantic_sha256",
    "depth",
    "label",
    "record_seed",
    "semantic_record_id",
    "semantic_sha256",
    "variant",
    "variant_seed",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_source(path: Path) -> Iterator[tuple[dict[str, Any], bytes]]:
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            if not raw.endswith(b"\n"):
                raise ValueError(f"{path}:{line_number}: source line lacks final newline")
            try:
                row = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: row must be a JSON object")
            yield row, raw


def _validate_view(
    rows: Sequence[Mapping[str, Any]], representation: str
) -> dict[str, Any]:
    if len(rows) != EXPECTED_PER_VIEW:
        raise ValueError(
            f"{representation}: expected {EXPECTED_PER_VIEW} {VARIANT} rows, got {len(rows)}"
        )
    item_ids: list[str] = []
    base_ids: list[str] = []
    semantic_ids: list[str] = []
    for index, row in enumerate(rows, 1):
        context = f"{representation} frozen row {index}"
        item = source_item(row, context)
        if item.representation != representation:
            raise ValueError(
                f"{context}: representation={item.representation!r}, expected {representation!r}"
            )
        if item.variant != VARIANT:
            raise ValueError(f"{context}: variant={item.variant!r}, expected {VARIANT!r}")
        if item.label != LABEL:
            raise ValueError(f"{context}: label={item.label!r}, expected {LABEL!r}")
        expected_semantic_id = f"{item.base_record_id}::{VARIANT}"
        if item.semantic_record_id != expected_semantic_id:
            raise ValueError(
                f"{context}: semantic_record_id={item.semantic_record_id!r}, "
                f"expected {expected_semantic_id!r}"
            )
        expected_item_id = f"{item.semantic_record_id}::{representation}"
        if item.item_id != expected_item_id:
            raise ValueError(
                f"{context}: item_id={item.item_id!r}, expected {expected_item_id!r}"
            )
        for seed_name in ("record_seed", "variant_seed"):
            seed = row.get(seed_name)
            if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                raise ValueError(f"{context}: {seed_name} must be a nonnegative integer")
        item_ids.append(item.item_id)
        base_ids.append(item.base_record_id)
        semantic_ids.append(item.semantic_record_id)

    for name, values in (
        ("item_id", item_ids),
        ("base_record_id", base_ids),
        ("semantic_record_id", semantic_ids),
    ):
        if len(set(values)) != EXPECTED_PER_VIEW:
            raise ValueError(f"{representation}: {name} values are not unique")

    depth_counts = Counter(int(row["depth"]) for row in rows)
    expected_depth_counts = Counter({depth: EXPECTED_PER_DEPTH for depth in DEPTHS})
    if depth_counts != expected_depth_counts:
        raise ValueError(
            f"{representation}: edge-delete depth counts differ from "
            f"{dict(expected_depth_counts)}: {dict(depth_counts)}"
        )
    return {
        "n": len(rows),
        "variant_counts": {VARIANT: len(rows)},
        "label_counts": {LABEL: len(rows)},
        "depth_counts": {str(depth): depth_counts[depth] for depth in DEPTHS},
        "item_ids_sha256": sha256_bytes(("\n".join(item_ids) + "\n").encode("utf-8")),
        "base_record_ids_sha256": sha256_bytes(
            ("\n".join(base_ids) + "\n").encode("utf-8")
        ),
        "semantic_record_ids_sha256": sha256_bytes(
            ("\n".join(semantic_ids) + "\n").encode("utf-8")
        ),
    }


def _cross_view_identity(
    rows_by_representation: Mapping[str, Sequence[Mapping[str, Any]]]
) -> dict[str, Any]:
    graph = rows_by_representation["typed_graph"]
    linear = rows_by_representation["linear_trace"]
    graph_base_order = [str(row["base_record_id"]) for row in graph]
    linear_base_order = [str(row["base_record_id"]) for row in linear]
    if graph_base_order != linear_base_order:
        raise ValueError("cross-view edge-delete base-record order differs")

    shared_identities: list[dict[str, Any]] = []
    for index, (graph_row, linear_row) in enumerate(zip(graph, linear), 1):
        mismatches = [
            field for field in IDENTICAL_FIELDS if graph_row.get(field) != linear_row.get(field)
        ]
        if mismatches:
            raise ValueError(
                f"cross-view semantic mismatch at paired row {index} "
                f"({graph_row.get('base_record_id')}): {mismatches}"
            )
        shared_identities.append({field: graph_row.get(field) for field in IDENTICAL_FIELDS})

    base_payload = ("\n".join(graph_base_order) + "\n").encode("utf-8")
    identity_payload = (canonical_json(shared_identities) + "\n").encode("utf-8")
    return {
        "paired_records": len(shared_identities),
        "base_record_order_equal": True,
        "identical_fields": list(IDENTICAL_FIELDS),
        "identical_fields_verified": True,
        "paired_base_record_ids_sha256": sha256_bytes(base_payload),
        "paired_semantic_identity_sha256": sha256_bytes(identity_payload),
    }


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build(root: Path, output_dir: Path, *, check: bool = False) -> dict[str, Any]:
    sources = {
        representation: root / "data" / f"eval_{representation}.jsonl"
        for representation in REPRESENTATIONS
    }
    rows_by_representation: dict[str, list[dict[str, Any]]] = {}
    payloads: dict[str, bytes] = {}
    source_counts: dict[str, int] = {}
    file_metadata: dict[str, Any] = {}

    for representation, source_path in sources.items():
        selected: list[tuple[dict[str, Any], bytes]] = []
        source_count = 0
        for row, raw in _iter_source(source_path):
            source_count += 1
            if row.get("variant") == VARIANT:
                selected.append((row, raw))
        if source_count != EXPECTED_SOURCE_ROWS:
            raise ValueError(
                f"{source_path}: expected {EXPECTED_SOURCE_ROWS} rows, got {source_count}"
            )
        rows = [row for row, _ in selected]
        payload = b"".join(raw for _, raw in selected)
        metadata = _validate_view(rows, representation)
        output_path = output_dir / f"edge_delete_unknown_{representation}.jsonl"
        if check:
            if not output_path.is_file():
                raise FileNotFoundError(output_path)
            if output_path.read_bytes() != payload:
                raise ValueError(
                    f"{output_path}: frozen bytes differ from edge-delete source-line rebuild"
                )
        else:
            _atomic_write(output_path, payload)
        rows_by_representation[representation] = rows
        payloads[representation] = payload
        source_counts[representation] = source_count
        file_metadata[representation] = {
            "path": str(output_path.relative_to(root)),
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
            "copy_semantics": "byte-for-byte concatenation of matching source JSONL lines",
            **metadata,
        }

    cross_view = _cross_view_identity(rows_by_representation)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "selection": {
            "algorithm": "retain every source row whose variant is exactly edge_delete",
            "copy_semantics": (
                "Matching source JSONL lines are concatenated byte-for-byte in source order; "
                "records are never parsed and re-serialized for output."
            ),
            "variant": VARIANT,
            "gold_label": LABEL,
            "depths": list(DEPTHS),
            "records_per_depth_per_view": EXPECTED_PER_DEPTH,
            "records_per_view": EXPECTED_PER_VIEW,
        },
        "sources": {
            representation: {
                "path": str(sources[representation].relative_to(root)),
                "bytes": sources[representation].stat().st_size,
                "sha256": sha256_file(sources[representation]),
                "n": source_counts[representation],
            }
            for representation in REPRESENTATIONS
        },
        "files": file_metadata,
        "cross_view_contract": cross_view,
    }
    manifest_payload = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    manifest_path = output_dir / "manifest.json"
    if check:
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        if manifest_path.read_bytes() != manifest_payload:
            raise ValueError(f"{manifest_path}: manifest differs from deterministic rebuild")
    else:
        _atomic_write(manifest_path, manifest_payload)
    return {
        **manifest,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_bytes(manifest_payload),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail unless frozen files and manifest match a deterministic source rebuild.",
    )
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    args.output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else args.root / "data" / "edge_delete_unknown_v1"
    )
    try:
        args.output_dir.relative_to(args.root)
    except ValueError as exc:
        parser.error(f"--output-dir must be under --root: {exc}")
    return args


def main() -> None:
    args = parse_args()
    print(canonical_json(build(args.root, args.output_dir, check=args.check)))


if __name__ == "__main__":
    main()

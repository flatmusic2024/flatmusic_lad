#!/usr/bin/env python3
"""Freeze the paired 1,920-item/view native-thinking robustness subset.

Selection is intentionally simple and auditable: at every depth, take the
first five TRUE and first five FALSE clean records in source order, then retain
all six variants for those same ten base records.  Selected JSONL lines are
copied byte-for-byte from the benchmark sources; this script never re-renders
or mutates an evaluation item.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


SCHEMA_VERSION = "livegraph.native_robustness_subset.v1"
REPRESENTATIONS = ("typed_graph", "linear_trace")
VARIANTS = (
    "clean",
    "edge_order",
    "node_rename",
    "extra_distractors",
    "one_path_edge_flip",
    "edge_delete",
)
BINARY_VARIANTS = VARIANTS[:-1]
DEPTHS = tuple(range(1, 33))
EXPECTED_PER_DEPTH = 10
EXPECTED_PER_VARIANT = len(DEPTHS) * EXPECTED_PER_DEPTH
EXPECTED_PER_VIEW = len(VARIANTS) * EXPECTED_PER_VARIANT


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
                raise ValueError(f"{path}:{line_number}: row must be an object")
            yield row, raw


def _selected_base_ids(
    records: Iterable[tuple[Mapping[str, Any], bytes]]
) -> tuple[tuple[str, ...], int]:
    buckets: dict[tuple[int, str], list[str]] = defaultdict(list)
    seen: set[str] = set()
    source_count = 0
    for row, _ in records:
        source_count += 1
        if row.get("variant") != "clean":
            continue
        depth = row.get("depth")
        label = row.get("label")
        base_id = row.get("base_record_id")
        if depth not in DEPTHS or label not in {"TRUE", "FALSE"} or not isinstance(base_id, str):
            raise ValueError(f"invalid clean selection identity: {row!r}")
        if base_id in seen:
            raise ValueError(f"duplicate clean base_record_id: {base_id}")
        seen.add(base_id)
        bucket = buckets[(int(depth), str(label))]
        if len(bucket) < 5:
            bucket.append(base_id)

    missing = [
        (depth, label, len(buckets[(depth, label)]))
        for depth in DEPTHS
        for label in ("TRUE", "FALSE")
        if len(buckets[(depth, label)]) != 5
    ]
    if missing:
        raise ValueError(f"could not select five clean items per depth/label: {missing}")
    return (
        tuple(
            base_id
            for depth in DEPTHS
            for label in ("TRUE", "FALSE")
            for base_id in buckets[(depth, label)]
        ),
        source_count,
    )


def _validate_view_rows(
    rows: Sequence[Mapping[str, Any]], representation: str, selected_ids: Sequence[str]
) -> dict[str, Any]:
    if len(rows) != EXPECTED_PER_VIEW:
        raise ValueError(
            f"{representation}: expected {EXPECTED_PER_VIEW} rows, got {len(rows)}"
        )
    item_ids = [row.get("item_id") for row in rows]
    if any(not isinstance(item_id, str) for item_id in item_ids):
        raise ValueError(f"{representation}: every item_id must be a string")
    if len(set(item_ids)) != len(item_ids):
        raise ValueError(f"{representation}: duplicate item_id")

    selected_set = set(selected_ids)
    expected_keys = {(base_id, variant) for base_id in selected_ids for variant in VARIANTS}
    actual_keys = {(row.get("base_record_id"), row.get("variant")) for row in rows}
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)[:5]
        extra = sorted(actual_keys - expected_keys)[:5]
        raise ValueError(f"{representation}: paired key mismatch missing={missing}, extra={extra}")

    counts = Counter(str(row.get("variant")) for row in rows)
    if counts != Counter({variant: EXPECTED_PER_VARIANT for variant in VARIANTS}):
        raise ValueError(f"{representation}: variant counts are not balanced: {counts}")

    by_key = {(str(row["base_record_id"]), str(row["variant"])): row for row in rows}
    depth_variant_counts = Counter((int(row["depth"]), str(row["variant"])) for row in rows)
    for depth in DEPTHS:
        for variant in VARIANTS:
            if depth_variant_counts[(depth, variant)] != EXPECTED_PER_DEPTH:
                raise ValueError(
                    f"{representation}: depth={depth} variant={variant} does not have ten rows"
                )

    for base_id in selected_ids:
        clean = by_key[(base_id, "clean")]
        depth = int(clean["depth"])
        clean_label = str(clean["label"])
        if base_id not in selected_set or clean_label not in {"TRUE", "FALSE"}:
            raise ValueError(f"{representation}: invalid selected clean row {base_id}")
        for variant in VARIANTS:
            row = by_key[(base_id, variant)]
            if row.get("representation") != representation:
                raise ValueError(f"{representation}: representation mismatch for {base_id}/{variant}")
            if int(row["depth"]) != depth:
                raise ValueError(f"{representation}: depth mismatch for {base_id}/{variant}")
            if row.get("base_semantic_sha256") != clean.get("base_semantic_sha256"):
                raise ValueError(
                    f"{representation}: base semantic hash mismatch for {base_id}/{variant}"
                )
            label = str(row["label"])
            if variant in {"clean", "edge_order", "node_rename", "extra_distractors"}:
                expected_label = clean_label
            elif variant == "one_path_edge_flip":
                expected_label = "FALSE" if clean_label == "TRUE" else "TRUE"
            else:
                expected_label = "UNKNOWN"
            if label != expected_label:
                raise ValueError(
                    f"{representation}: label contract failed for {base_id}/{variant}: "
                    f"{label} != {expected_label}"
                )

    binary_depth_label = Counter(
        (str(row["variant"]), int(row["depth"]), str(row["label"]))
        for row in rows
        if row["variant"] in BINARY_VARIANTS
    )
    for variant in BINARY_VARIANTS:
        for depth in DEPTHS:
            for label in ("TRUE", "FALSE"):
                if binary_depth_label[(variant, depth, label)] != 5:
                    raise ValueError(
                        f"{representation}: {variant}/depth={depth}/{label} is not 5"
                    )
    delete_depth_labels = Counter(
        (int(row["depth"]), str(row["label"]))
        for row in rows
        if row["variant"] == "edge_delete"
    )
    for depth in DEPTHS:
        if delete_depth_labels[(depth, "UNKNOWN")] != 10:
            raise ValueError(f"{representation}: edge_delete/depth={depth} is not ten UNKNOWN")

    return {
        "n": len(rows),
        "variant_counts": {variant: counts[variant] for variant in VARIANTS},
        "depth_counts_by_variant": {
            variant: {str(depth): depth_variant_counts[(depth, variant)] for depth in DEPTHS}
            for variant in VARIANTS
        },
        "label_counts_by_variant": {
            variant: dict(
                sorted(Counter(str(row["label"]) for row in rows if row["variant"] == variant).items())
            )
            for variant in VARIANTS
        },
    }


def _validate_cross_view(
    by_rep: Mapping[str, Sequence[Mapping[str, Any]]], selected_ids: Sequence[str]
) -> None:
    indexed = {
        representation: {
            (str(row["base_record_id"]), str(row["variant"])): row for row in rows
        }
        for representation, rows in by_rep.items()
    }
    identical_fields = (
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
    for base_id in selected_ids:
        for variant in VARIANTS:
            graph = indexed["typed_graph"][(base_id, variant)]
            linear = indexed["linear_trace"][(base_id, variant)]
            mismatches = [field for field in identical_fields if graph.get(field) != linear.get(field)]
            if mismatches:
                raise ValueError(
                    f"cross-view semantic mismatch for {base_id}/{variant}: {mismatches}"
                )


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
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
    scans = {
        representation: _selected_base_ids(_iter_source(path))
        for representation, path in sources.items()
    }
    selected_by_rep = {representation: scan[0] for representation, scan in scans.items()}
    source_counts = {representation: scan[1] for representation, scan in scans.items()}
    if any(count != 19_200 for count in source_counts.values()):
        raise ValueError(f"benchmark source counts must be 19,200/view: {source_counts}")
    if selected_by_rep["typed_graph"] != selected_by_rep["linear_trace"]:
        raise ValueError("clean selection differs across representations")
    selected_ids = selected_by_rep["typed_graph"]
    selected_set = set(selected_ids)

    by_rep: dict[str, list[dict[str, Any]]] = {}
    payloads: dict[str, bytes] = {}
    view_metadata: dict[str, Any] = {}
    for representation in REPRESENTATIONS:
        chosen = [
            (row, raw)
            for row, raw in _iter_source(sources[representation])
            if row.get("base_record_id") in selected_set and row.get("variant") in VARIANTS
        ]
        rows = [row for row, _ in chosen]
        payload = b"".join(raw for _, raw in chosen)
        metadata = _validate_view_rows(rows, representation, selected_ids)
        output_path = output_dir / f"native_robustness_{representation}.jsonl"
        if check:
            if not output_path.is_file():
                raise FileNotFoundError(output_path)
            if output_path.read_bytes() != payload:
                raise ValueError(f"{output_path}: frozen subset differs from deterministic rebuild")
        else:
            _atomic_write_bytes(output_path, payload)
        by_rep[representation] = rows
        payloads[representation] = payload
        view_metadata[representation] = {
            "path": str(output_path.relative_to(root)),
            "sha256": sha256_bytes(payload),
            **metadata,
        }

    _validate_cross_view(by_rep, selected_ids)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "selection": {
            "algorithm": (
                "For each depth 1--32, select the first five TRUE and first five FALSE clean "
                "base_record_ids in source order; retain all six variants for exactly those bases."
            ),
            "copy_semantics": "Selected source JSONL lines are copied byte-for-byte without mutation.",
            "depths": list(DEPTHS),
            "base_records_per_depth": EXPECTED_PER_DEPTH,
            "base_records": len(selected_ids),
            "variants": list(VARIANTS),
            "records_per_variant_per_view": EXPECTED_PER_VARIANT,
            "records_per_view": EXPECTED_PER_VIEW,
            "selected_base_record_ids_sha256": sha256_bytes(
                ("\n".join(selected_ids) + "\n").encode("utf-8")
            ),
        },
        "sources": {
            representation: {
                "path": str(path.relative_to(root)),
                "sha256": sha256_file(path),
                "n": source_counts[representation],
            }
            for representation, path in sources.items()
        },
        "files": view_metadata,
        "cross_view_contract": {
            "paired_semantic_records": EXPECTED_PER_VIEW,
            "identical_fields": [
                "base_record_id",
                "base_semantic_sha256",
                "depth",
                "label",
                "record_seed",
                "semantic_record_id",
                "semantic_sha256",
                "variant",
                "variant_seed",
            ],
            "variant_base_sets_equal_to_clean": True,
        },
    }
    manifest_payload = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    manifest_path = output_dir / "manifest.json"
    if check:
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        if manifest_path.read_bytes() != manifest_payload:
            raise ValueError(f"{manifest_path}: manifest differs from deterministic rebuild")
    else:
        _atomic_write_bytes(manifest_path, manifest_payload)
    return {**manifest, "manifest_path": str(manifest_path), "manifest_sha256": sha256_bytes(manifest_payload)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail unless frozen files are byte-identical to a deterministic rebuild.",
    )
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    args.output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else args.root / "data" / "native_robustness_v1"
    )
    try:
        args.output_dir.relative_to(args.root)
    except ValueError as exc:
        parser.error(f"--output-dir must be under --root: {exc}")
    return args


def main() -> None:
    args = parse_args()
    report = build(args.root, args.output_dir, check=args.check)
    print(canonical_json(report))


if __name__ == "__main__":
    main()

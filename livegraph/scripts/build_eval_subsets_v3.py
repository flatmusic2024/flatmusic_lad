#!/usr/bin/env python3
"""Freeze clean and native-thinking subsets from benchmark v3."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "subsets_v3"
REPRESENTATIONS = ("typed_graph", "linear_trace")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    by_rep: dict[str, dict[str, list[dict]]] = {}
    files: dict[str, dict] = {}
    for representation in REPRESENTATIONS:
        source = DATA / f"eval_{representation}.jsonl"
        rows = load(source)
        if len(rows) != 19_200:
            raise ValueError(f"{source}: expected 19,200 rows, got {len(rows)}")
        clean = [row for row in rows if row["variant"] == "clean"]
        if len(clean) != 3_200:
            raise ValueError(f"{source}: expected 3,200 clean rows, got {len(clean)}")
        counts = Counter((row["depth"], row["label"]) for row in clean)
        if any(counts[(depth, label)] != 50 for depth in range(1, 33) for label in ("TRUE", "FALSE")):
            raise ValueError(f"{source}: clean depth/label balance failed")

        # Exactly one deterministic example per depth and binary label.  The
        # semantic IDs are paired across renderers, so this diagnostic does not
        # change examples when comparing representations.
        selected: dict[tuple[int, str], dict] = {}
        for row in clean:
            selected.setdefault((row["depth"], row["label"]), row)
        diagnostic = [selected[(depth, label)] for depth in range(1, 33) for label in ("TRUE", "FALSE")]

        # A higher-powered decoding-protocol sensitivity set: five examples
        # per depth and binary label (10/depth, 320 total).  Source order is
        # frozen, and semantic IDs are checked across the two renderers below.
        buckets: dict[tuple[int, str], list[dict]] = defaultdict(list)
        for row in clean:
            buckets[(row["depth"], row["label"])].append(row)
        diagnostic_320 = [
            row
            for depth in range(1, 33)
            for label in ("TRUE", "FALSE")
            for row in buckets[(depth, label)][:5]
        ]
        if len(diagnostic_320) != 320:
            raise ValueError(f"{source}: expected 320 extended native-thinking rows")

        clean_path = OUT / f"clean_{representation}.jsonl"
        diagnostic_path = OUT / f"native_thinking_{representation}.jsonl"
        diagnostic_320_path = OUT / f"native_thinking_320_{representation}.jsonl"
        write_jsonl(clean_path, clean)
        write_jsonl(diagnostic_path, diagnostic)
        write_jsonl(diagnostic_320_path, diagnostic_320)
        by_rep[representation] = {
            "native_thinking": diagnostic,
            "native_thinking_320": diagnostic_320,
        }
        for name, path, subset_rows in (
            (f"clean_{representation}", clean_path, clean),
            (f"native_thinking_{representation}", diagnostic_path, diagnostic),
            (f"native_thinking_320_{representation}", diagnostic_320_path, diagnostic_320),
        ):
            files[name] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "n": len(subset_rows),
                "depth_counts": dict(sorted(Counter(row["depth"] for row in subset_rows).items())),
                "label_counts": dict(sorted(Counter(row["label"] for row in subset_rows).items())),
            }

    for subset in ("native_thinking", "native_thinking_320"):
        graph_keys = [
            (row["base_record_id"], row["semantic_sha256"], row["label"])
            for row in by_rep["typed_graph"][subset]
        ]
        linear_keys = [
            (row["base_record_id"], row["semantic_sha256"], row["label"])
            for row in by_rep["linear_trace"][subset]
        ]
        if graph_keys != linear_keys:
            raise ValueError(f"{subset} subsets are not pairwise semantic matches")

    manifest = {
        "schema_version": "livegraph.eval_subsets.v3",
        "selection": {
            "clean": "all 100 clean records at every depth 1--32",
            "native_thinking": "first clean record for each depth x {TRUE,FALSE}, paired across representations",
            "native_thinking_320": "first five clean records for each depth x {TRUE,FALSE}, paired across representations",
        },
        "source_manifest_sha256": sha256(ROOT / "manifest.json"),
        "files": files,
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

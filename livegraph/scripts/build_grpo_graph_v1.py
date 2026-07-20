#!/usr/bin/env python3
"""Build the frozen deterministic LiveGraph GRPO/RLVR benchmark.

The task is Boolean propagation over a directed graph. ``supports`` preserves
truth and ``refutes`` negates it.  Every item contains one unique root-to-target
path plus reachable distractor branches.  Graph-view edges are shuffled; the
paired ordered view exposes the same edge multiset with the verified path first.

No model or external API is used.  Given the generator version and constants
below, every output byte is reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


GENERATOR_VERSION = "livegraph-grpo-v1"
SCHEMA_VERSION = "livegraph.boolean-propagation.v1"
RELATIONS = ("supports", "refutes")
SYSTEM_PROMPT = (
    "You are LiveGraph. Follow directed graph edges. The relation 'supports' "
    "preserves a Boolean truth value and 'refutes' negates it. Output exactly "
    "one token: TRUE or FALSE."
)

TRAIN_HOPS = tuple(range(4, 17))
TRAIN_PER_HOP = 256
EVAL_ID_HOPS = tuple(range(4, 17))
EVAL_ID_PER_HOP = 64
EVAL_OOD_HOPS = (20, 24, 28, 32)
EVAL_OOD_PER_HOP = 128

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "grpo_v1"


class SpecError(ValueError):
    """Raised when a semantic graph specification is malformed or ambiguous."""


def canonical_json(value: Any) -> str:
    """Return the canonical JSON representation used for every content hash."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_spec_json(spec: Mapping[str, Any]) -> str:
    return canonical_json(spec)


def spec_hash_from_json(spec_json: str) -> str:
    parsed = json.loads(spec_json)
    return sha256_text(canonical_spec_json(parsed))


def item_id_from_spec_json(spec_json: str) -> str:
    return f"lggrpo1-{spec_hash_from_json(spec_json)[:20]}"


def prompt_hash(prompt: Sequence[Mapping[str, Any]]) -> str:
    return sha256_text(canonical_json(prompt))


def _seed(namespace: str, hop: int, index: int) -> int:
    material = f"{GENERATOR_VERSION}|{namespace}|hop={hop}|item={index}"
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:16], "big")


def _edge_tuple(edge: Mapping[str, Any]) -> tuple[str, str, str]:
    try:
        return str(edge["src"]), str(edge["relation"]), str(edge["dst"])
    except KeyError as exc:
        raise SpecError(f"edge lacks required field: {edge!r}") from exc


def _adjacency(spec: Mapping[str, Any]) -> dict[str, list[tuple[str, str]]]:
    adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for edge in spec["edges"]:
        src, relation, dst = _edge_tuple(edge)
        adjacency[src].append((relation, dst))
    for src in adjacency:
        adjacency[src].sort(key=lambda pair: (pair[1], pair[0]))
    return dict(adjacency)


def _unique_path_edges(spec: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Return the unique root-to-target path, rejecting cycles or ambiguity."""

    root = str(spec["root"])
    target = str(spec["target"])
    adjacency = _adjacency(spec)
    visiting: set[str] = set()
    memo: dict[str, list[list[tuple[str, str, str]]]] = {}

    def paths(node: str) -> list[list[tuple[str, str, str]]]:
        if node == target:
            return [[]]
        if node in visiting:
            raise SpecError(f"cycle reachable from root at node {node!r}")
        if node in memo:
            return memo[node]
        visiting.add(node)
        found: list[list[tuple[str, str, str]]] = []
        for relation, dst in adjacency.get(node, []):
            for suffix in paths(dst):
                found.append([(node, relation, dst), *suffix])
                if len(found) > 1:
                    break
            if len(found) > 1:
                break
        visiting.remove(node)
        memo[node] = found
        return found

    candidates = paths(root)
    if len(candidates) != 1:
        raise SpecError(
            f"expected exactly one root-to-target path, found {len(candidates)} "
            f"for {root!r}->{target!r}"
        )
    return candidates[0]


def solve_spec(spec: Mapping[str, Any]) -> str:
    """Independently propagate truth through a validated semantic graph spec."""

    validate_spec(spec)
    root = str(spec["root"])
    target = str(spec["target"])
    values: dict[str, bool] = {root: bool(spec["root_value"])}
    queue: deque[str] = deque([root])
    adjacency = _adjacency(spec)

    while queue:
        src = queue.popleft()
        for relation, dst in adjacency.get(src, []):
            value = values[src] if relation == "supports" else not values[src]
            if dst in values:
                if values[dst] != value:
                    raise SpecError(f"inconsistent propagated truth at {dst!r}")
                continue
            values[dst] = value
            queue.append(dst)

    if target not in values:
        raise SpecError(f"target {target!r} is not reachable from root {root!r}")
    return "TRUE" if values[target] else "FALSE"


def solve_spec_json(spec_json: str) -> str:
    parsed = json.loads(spec_json)
    if not isinstance(parsed, dict):
        raise SpecError("semantic spec JSON must decode to an object")
    canonical = canonical_spec_json(parsed)
    if canonical != spec_json:
        raise SpecError("semantic spec JSON is not canonical")
    return solve_spec(parsed)


def validate_spec(spec: Mapping[str, Any]) -> None:
    required = {"schema", "hop", "root", "target", "root_value", "edges"}
    missing = required.difference(spec)
    if missing:
        raise SpecError(f"semantic spec missing fields: {sorted(missing)}")
    if spec["schema"] != SCHEMA_VERSION:
        raise SpecError(f"unexpected schema: {spec['schema']!r}")
    if not isinstance(spec["hop"], int) or isinstance(spec["hop"], bool) or spec["hop"] < 1:
        raise SpecError(f"invalid hop: {spec['hop']!r}")
    if not isinstance(spec["root_value"], bool):
        raise SpecError("root_value must be a Boolean")
    if not isinstance(spec["edges"], list) or not spec["edges"]:
        raise SpecError("edges must be a non-empty list")

    root = str(spec["root"])
    target = str(spec["target"])
    if root == target:
        raise SpecError("root and target must be distinct")

    seen_edges: set[tuple[str, str, str]] = set()
    all_nodes = {root, target}
    for edge in spec["edges"]:
        if not isinstance(edge, dict) or set(edge) != {"src", "relation", "dst"}:
            raise SpecError(f"edge must have exactly src/relation/dst: {edge!r}")
        src, relation, dst = _edge_tuple(edge)
        if not src or not dst or src == dst:
            raise SpecError(f"invalid edge endpoints: {edge!r}")
        if relation not in RELATIONS:
            raise SpecError(f"unknown relation {relation!r}")
        triple = (src, relation, dst)
        if triple in seen_edges:
            raise SpecError(f"duplicate edge: {triple!r}")
        seen_edges.add(triple)
        all_nodes.update((src, dst))

    path = _unique_path_edges_unchecked(spec)
    if len(path) != spec["hop"]:
        raise SpecError(f"declared hop={spec['hop']} but unique path has {len(path)} edges")

    reachable = {root}
    queue: deque[str] = deque([root])
    adjacency = _adjacency(spec)
    while queue:
        src = queue.popleft()
        for _, dst in adjacency.get(src, []):
            if dst not in reachable:
                reachable.add(dst)
                queue.append(dst)
    if reachable != all_nodes:
        raise SpecError(f"all nodes must be root-reachable; unreachable={sorted(all_nodes - reachable)}")


def _unique_path_edges_unchecked(spec: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Unique-path implementation used by validation without recursive validation."""

    root = str(spec["root"])
    target = str(spec["target"])
    adjacency = _adjacency(spec)
    visiting: set[str] = set()
    memo: dict[str, list[list[tuple[str, str, str]]]] = {}

    def paths(node: str) -> list[list[tuple[str, str, str]]]:
        if node == target:
            return [[]]
        if node in visiting:
            raise SpecError(f"cycle reachable from root at node {node!r}")
        if node in memo:
            return memo[node]
        visiting.add(node)
        found: list[list[tuple[str, str, str]]] = []
        for relation, dst in adjacency.get(node, []):
            for suffix in paths(dst):
                found.append([(node, relation, dst), *suffix])
                if len(found) > 1:
                    break
            if len(found) > 1:
                break
        visiting.remove(node)
        memo[node] = found
        return found

    candidates = paths(root)
    if len(candidates) != 1:
        raise SpecError(
            f"expected exactly one root-to-target path, found {len(candidates)} "
            f"for {root!r}->{target!r}"
        )
    return candidates[0]


def make_spec(namespace: str, hop: int, index: int) -> dict[str, Any]:
    """Create one balanced, label-hidden semantic graph spec."""

    if hop < 1:
        raise ValueError("hop must be positive")
    rng = random.Random(_seed(namespace, hop, index))
    distractor_count = max(2, hop // 2)

    raw_ids = list(range(hop + 1 + distractor_count))
    rng.shuffle(raw_ids)
    node_ids = [f"v{value:02x}" for value in raw_ids]
    path_nodes = node_ids[: hop + 1]
    distractor_nodes = node_ids[hop + 1 :]

    flips = [rng.getrandbits(1) for _ in range(hop)]
    desired_target = bool(index & 1)  # exact per-hop 50/50 balance for even counts
    root_value = desired_target
    for flip in flips:
        root_value ^= bool(flip)

    path_edges: list[dict[str, str]] = []
    for offset, flip in enumerate(flips):
        path_edges.append(
            {
                "src": path_nodes[offset],
                "relation": "refutes" if flip else "supports",
                "dst": path_nodes[offset + 1],
            }
        )

    distractor_edges: list[dict[str, str]] = []
    for dst in distractor_nodes:
        distractor_edges.append(
            {
                # Excluding the target keeps it a leaf and preserves one target path.
                "src": path_nodes[rng.randrange(hop)],
                "relation": rng.choice(RELATIONS),
                "dst": dst,
            }
        )

    edges = sorted(path_edges + distractor_edges, key=lambda edge: _edge_tuple(edge))
    spec: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "hop": hop,
        "root": path_nodes[0],
        "target": path_nodes[-1],
        "root_value": bool(root_value),
        "edges": edges,
    }
    validate_spec(spec)
    expected = "TRUE" if desired_target else "FALSE"
    solved = solve_spec(spec)
    if solved != expected:
        raise AssertionError(f"generator/verifier mismatch: expected={expected}, solved={solved}")
    return spec


def _format_edge(edge: tuple[str, str, str]) -> str:
    src, relation, dst = edge
    return f"- {src} --{relation}--> {dst}"


def render_user_prompt(spec: Mapping[str, Any], view: str) -> str:
    """Render a semantic spec without changing its information content."""

    validate_spec(spec)
    all_edges = [_edge_tuple(edge) for edge in spec["edges"]]
    path_edges = _unique_path_edges_unchecked(spec)
    path_set = set(path_edges)

    if view == "graph":
        rng = random.Random(int(spec_hash_from_json(canonical_spec_json(spec))[16:48], 16))
        shown = list(all_edges)
        rng.shuffle(shown)
        edge_block = "[DIRECTED GRAPH; EDGE ORDER IS ARBITRARY]\n" + "\n".join(
            _format_edge(edge) for edge in shown
        )
    elif view == "ordered":
        other_edges = sorted((edge for edge in all_edges if edge not in path_set), key=lambda edge: edge)
        path_block = "\n".join(_format_edge(edge) for edge in path_edges)
        other_block = "\n".join(_format_edge(edge) for edge in other_edges)
        edge_block = (
            "[VERIFIED PATH EDGES; ROOT-TO-TARGET ORDER]\n"
            f"{path_block}\n\n"
            "[OTHER GRAPH EDGES; NOT ON THE TARGET PATH]\n"
            f"{other_block}"
        )
    else:
        raise ValueError(f"unknown view {view!r}; expected 'graph' or 'ordered'")

    root_label = "TRUE" if spec["root_value"] else "FALSE"
    return (
        f"{edge_block}\n\n"
        f"[VERIFIED ROOT]\n{spec['root']} = {root_label}\n\n"
        f"[TARGET]\n{spec['target']}\n\n"
        "[QUERY]\nPropagate truth from the verified root to the target. "
        "Output exactly TRUE or FALSE."
    )


def make_row(namespace: str, split: str, hop: int, index: int, view: str) -> dict[str, Any]:
    spec = make_spec(namespace, hop, index)
    spec_json = canonical_spec_json(spec)
    user_prompt = render_user_prompt(spec, view)
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return {
        "schema": SCHEMA_VERSION,
        "generator": GENERATOR_VERSION,
        "split": split,
        "view": view,
        "hop": hop,
        "item_id": item_id_from_spec_json(spec_json),
        "spec_hash": spec_hash_from_json(spec_json),
        "prompt_hash": prompt_hash(prompt),
        "gold": solve_spec_json(spec_json),
        "prompt": prompt,
        "spec_json": spec_json,
    }


def _build_rows(namespace: str, split: str, hops: Iterable[int], per_hop: int, view: str) -> list[dict[str, Any]]:
    return [make_row(namespace, split, hop, index, view) for hop in hops for index in range(per_hop)]


def build_all() -> dict[str, list[dict[str, Any]]]:
    datasets = {
        "train.jsonl": _build_rows("train", "train", TRAIN_HOPS, TRAIN_PER_HOP, "graph"),
        "eval_id_graph.jsonl": _build_rows(
            "eval-id", "eval_id", EVAL_ID_HOPS, EVAL_ID_PER_HOP, "graph"
        ),
        "eval_id_ordered.jsonl": _build_rows(
            "eval-id", "eval_id", EVAL_ID_HOPS, EVAL_ID_PER_HOP, "ordered"
        ),
        "eval_ood_graph.jsonl": _build_rows(
            "eval-ood", "eval_ood", EVAL_OOD_HOPS, EVAL_OOD_PER_HOP, "graph"
        ),
        "eval_ood_ordered.jsonl": _build_rows(
            "eval-ood", "eval_ood", EVAL_OOD_HOPS, EVAL_OOD_PER_HOP, "ordered"
        ),
    }
    validate_datasets(datasets)
    return datasets


def validate_row(row: Mapping[str, Any]) -> None:
    required = {
        "schema",
        "generator",
        "split",
        "view",
        "hop",
        "item_id",
        "spec_hash",
        "prompt_hash",
        "gold",
        "prompt",
        "spec_json",
    }
    missing = required.difference(row)
    if missing:
        raise SpecError(f"row missing fields: {sorted(missing)}")
    if row["schema"] != SCHEMA_VERSION or row["generator"] != GENERATOR_VERSION:
        raise SpecError("row schema/generator mismatch")
    if row["view"] not in {"graph", "ordered"}:
        raise SpecError(f"invalid row view: {row['view']!r}")
    if not isinstance(row["prompt"], list) or [m.get("role") for m in row["prompt"]] != ["system", "user"]:
        raise SpecError("GRPO prompt must contain exactly system and user messages")
    if row["prompt"][0].get("content") != SYSTEM_PROMPT:
        raise SpecError("system prompt mismatch")
    if row["prompt_hash"] != prompt_hash(row["prompt"]):
        raise SpecError(f"prompt hash mismatch for {row['item_id']}")
    if row["spec_hash"] != spec_hash_from_json(row["spec_json"]):
        raise SpecError(f"spec hash mismatch for {row['item_id']}")
    if row["item_id"] != item_id_from_spec_json(row["spec_json"]):
        raise SpecError(f"item ID mismatch for {row['item_id']}")
    if row["gold"] != solve_spec_json(row["spec_json"]):
        raise SpecError(f"stored gold disagrees with verifier for {row['item_id']}")
    parsed = json.loads(row["spec_json"])
    if row["hop"] != parsed["hop"]:
        raise SpecError(f"row/spec hop mismatch for {row['item_id']}")


def _assert_balanced(rows: Sequence[Mapping[str, Any]], expected_per_hop: int) -> None:
    by_hop: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_hop[int(row["hop"])].append(row)
    for hop, items in sorted(by_hop.items()):
        if len(items) != expected_per_hop:
            raise AssertionError(f"hop {hop}: expected {expected_per_hop} rows, got {len(items)}")
        labels = Counter(str(item["gold"]) for item in items)
        expected_labels = Counter({"TRUE": expected_per_hop // 2, "FALSE": expected_per_hop // 2})
        if labels != expected_labels:
            raise AssertionError(f"hop {hop}: unbalanced labels {dict(labels)}")


def _paired_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, str, int]]:
    return {
        str(row["item_id"]): (str(row["spec_hash"]), str(row["gold"]), int(row["hop"]))
        for row in rows
    }


def validate_datasets(datasets: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    expected_counts = {
        "train.jsonl": len(TRAIN_HOPS) * TRAIN_PER_HOP,
        "eval_id_graph.jsonl": len(EVAL_ID_HOPS) * EVAL_ID_PER_HOP,
        "eval_id_ordered.jsonl": len(EVAL_ID_HOPS) * EVAL_ID_PER_HOP,
        "eval_ood_graph.jsonl": len(EVAL_OOD_HOPS) * EVAL_OOD_PER_HOP,
        "eval_ood_ordered.jsonl": len(EVAL_OOD_HOPS) * EVAL_OOD_PER_HOP,
    }
    if set(datasets) != set(expected_counts):
        raise AssertionError(f"unexpected dataset files: {sorted(datasets)}")

    all_prompt_hashes: set[str] = set()
    for name, rows in datasets.items():
        if len(rows) != expected_counts[name]:
            raise AssertionError(f"{name}: expected {expected_counts[name]} rows, got {len(rows)}")
        for row in rows:
            validate_row(row)
            value = str(row["prompt_hash"])
            if value in all_prompt_hashes:
                raise AssertionError(f"duplicate prompt hash across frozen data: {value}")
            all_prompt_hashes.add(value)

    train = datasets["train.jsonl"]
    eval_id_graph = datasets["eval_id_graph.jsonl"]
    eval_id_ordered = datasets["eval_id_ordered.jsonl"]
    eval_ood_graph = datasets["eval_ood_graph.jsonl"]
    eval_ood_ordered = datasets["eval_ood_ordered.jsonl"]

    _assert_balanced(train, TRAIN_PER_HOP)
    _assert_balanced(eval_id_graph, EVAL_ID_PER_HOP)
    _assert_balanced(eval_id_ordered, EVAL_ID_PER_HOP)
    _assert_balanced(eval_ood_graph, EVAL_OOD_PER_HOP)
    _assert_balanced(eval_ood_ordered, EVAL_OOD_PER_HOP)

    train_ids = {str(row["item_id"]) for row in train}
    eval_id_ids = {str(row["item_id"]) for row in eval_id_graph}
    eval_ood_ids = {str(row["item_id"]) for row in eval_ood_graph}
    if train_ids & eval_id_ids or train_ids & eval_ood_ids or eval_id_ids & eval_ood_ids:
        raise AssertionError("semantic item overlap across train/ID/OOD splits")

    if _paired_map(eval_id_graph) != _paired_map(eval_id_ordered):
        raise AssertionError("ID graph/ordered views are not semantic pairs")
    if _paired_map(eval_ood_graph) != _paired_map(eval_ood_ordered):
        raise AssertionError("OOD graph/ordered views are not semantic pairs")


def rows_to_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return ("".join(canonical_json(row) + "\n" for row in rows)).encode("utf-8")


def _manifest(datasets: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for name, rows in datasets.items():
        payload = rows_to_bytes(rows)
        files[name] = {
            "sha256": sha256_bytes(payload),
            "rows": len(rows),
            "hop_counts": dict(sorted(Counter(str(row["hop"]) for row in rows).items())),
            "label_counts": dict(sorted(Counter(str(row["gold"]) for row in rows).items())),
            "view_counts": dict(sorted(Counter(str(row["view"]) for row in rows).items())),
        }
    return {
        "generator": GENERATOR_VERSION,
        "schema": SCHEMA_VERSION,
        "deterministic": True,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "files": files,
        "validation": {
            "semantic_item_overlap": 0,
            "prompt_hash_overlap_or_duplicates": 0,
            "all_gold_recomputed": True,
            "all_eval_views_semantically_paired": True,
            "labels_balanced_within_each_hop": True,
        },
    }


def _atomic_write(path: Path, payload: bytes, force: bool) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_bytes()
        if existing == payload:
            return "unchanged"
        if not force:
            raise FileExistsError(
                f"refusing to replace non-identical frozen artifact {path}; pass --force explicitly"
            )
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return "written"


def write_all(output_dir: Path, datasets: Mapping[str, Sequence[Mapping[str, Any]]], force: bool) -> None:
    statuses: dict[str, str] = {}
    for name, rows in datasets.items():
        statuses[name] = _atomic_write(output_dir / name, rows_to_bytes(rows), force)
    manifest_payload = (canonical_json(_manifest(datasets)) + "\n").encode("utf-8")
    statuses["manifest.json"] = _atomic_write(output_dir / "manifest.json", manifest_payload, force)
    for name in sorted(statuses):
        print(f"{statuses[name]:>9}  {output_dir / name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--check-only", action="store_true", help="validate in memory without writing files")
    parser.add_argument("--force", action="store_true", help="replace a non-identical existing frozen artifact")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = build_all()
    manifest = _manifest(datasets)
    print(canonical_json(manifest))
    if not args.check_only:
        write_all(args.output_dir.resolve(), datasets, args.force)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exact verifier for the deterministic LiveGraph parity benchmark v3.

The verifier consumes the semantic record, never the rendered prompt.  A legal
record has one root fact at the query source and at most one directed source to
target path.  ``supports`` preserves a Boolean value and ``refutes`` negates it.
No path is reported as UNKNOWN; multiple paths are rejected as malformed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


LABELS = ("TRUE", "FALSE", "UNKNOWN")
RELATIONS = ("supports", "refutes")


class VerificationError(ValueError):
    """Raised when a semantic record violates the benchmark contract."""


@dataclass(frozen=True)
class VerificationResult:
    label: str
    path_edge_ids: Tuple[str, ...]
    path_relations: Tuple[str, ...]
    root_value: str


def _validate_record(record: Mapping[str, Any]) -> Tuple[set[str], Dict[str, bool]]:
    nodes = record.get("nodes")
    edges = record.get("edges")
    roots = record.get("root_facts")
    query = record.get("query")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise VerificationError("nodes and edges must be lists")
    if not isinstance(roots, list) or not isinstance(query, Mapping):
        raise VerificationError("root_facts/query missing")

    node_ids = [n.get("id") for n in nodes if isinstance(n, Mapping)]
    if len(node_ids) != len(nodes) or any(not isinstance(x, str) for x in node_ids):
        raise VerificationError("every node needs a string id")
    if len(set(node_ids)) != len(node_ids):
        raise VerificationError("duplicate node id")
    node_set = set(node_ids)

    edge_ids: set[str] = set()
    for edge in edges:
        if not isinstance(edge, Mapping):
            raise VerificationError("edge must be an object")
        edge_id = edge.get("id")
        if not isinstance(edge_id, str) or edge_id in edge_ids:
            raise VerificationError("missing or duplicate edge id")
        edge_ids.add(edge_id)
        if edge.get("src") not in node_set or edge.get("dst") not in node_set:
            raise VerificationError(f"edge {edge_id} references an unknown node")
        if edge.get("relation") not in RELATIONS:
            raise VerificationError(f"edge {edge_id} has an illegal relation")

    root_map: Dict[str, bool] = {}
    for fact in roots:
        if not isinstance(fact, Mapping) or fact.get("node_id") not in node_set:
            raise VerificationError("invalid root fact")
        value = fact.get("value")
        if value not in ("TRUE", "FALSE"):
            raise VerificationError("root values must be TRUE/FALSE")
        node_id = str(fact["node_id"])
        if node_id in root_map:
            raise VerificationError("duplicate root fact")
        root_map[node_id] = value == "TRUE"

    source = query.get("source")
    target = query.get("target")
    if source not in node_set or target not in node_set or source == target:
        raise VerificationError("query source/target is invalid")
    if source not in root_map:
        raise VerificationError("query source must have a root fact")
    return node_set, root_map


def directed_paths(
    record: Mapping[str, Any], *, max_paths: int = 2
) -> List[List[Mapping[str, Any]]]:
    """Return up to ``max_paths`` simple directed query paths deterministically."""

    node_set, _ = _validate_record(record)
    del node_set
    source = record["query"]["source"]
    target = record["query"]["target"]
    adjacency: Dict[str, List[Mapping[str, Any]]] = {}
    for edge in record["edges"]:
        adjacency.setdefault(str(edge["src"]), []).append(edge)
    for outgoing in adjacency.values():
        outgoing.sort(key=lambda e: (str(e["dst"]), str(e["relation"]), str(e["id"])))

    found: List[List[Mapping[str, Any]]] = []
    stack: List[Tuple[str, List[Mapping[str, Any]], frozenset[str]]] = [
        (str(source), [], frozenset((str(source),)))
    ]
    while stack and len(found) < max_paths:
        node, path, seen = stack.pop()
        if node == target:
            found.append(path)
            continue
        # Reverse so the lexicographically first edge is popped first.
        for edge in reversed(adjacency.get(node, [])):
            dst = str(edge["dst"])
            if dst in seen:
                continue
            stack.append((dst, path + [edge], seen | {dst}))
    return found


def verify(record: Mapping[str, Any]) -> VerificationResult:
    """Derive the exact label and an auditable witness path."""

    _, root_map = _validate_record(record)
    paths = directed_paths(record, max_paths=2)
    source = str(record["query"]["source"])
    root_value = root_map[source]
    if not paths:
        return VerificationResult(
            label="UNKNOWN",
            path_edge_ids=(),
            path_relations=(),
            root_value="TRUE" if root_value else "FALSE",
        )
    if len(paths) != 1:
        raise VerificationError("query must have a unique directed path")

    value = root_value
    relations: List[str] = []
    edge_ids: List[str] = []
    for edge in paths[0]:
        relation = str(edge["relation"])
        relations.append(relation)
        edge_ids.append(str(edge["id"]))
        if relation == "refutes":
            value = not value
    return VerificationResult(
        label="TRUE" if value else "FALSE",
        path_edge_ids=tuple(edge_ids),
        path_relations=tuple(relations),
        root_value="TRUE" if root_value else "FALSE",
    )


def exact_match(prediction: str, record: Mapping[str, Any]) -> bool:
    """Strict benchmark scorer: whitespace is stripped, all else is exact."""

    return prediction.strip() == verify(record).label


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit exact labels in semantic JSON/JSONL records")
    parser.add_argument("semantic_file", type=Path)
    args = parser.parse_args()
    counts: Counter[str] = Counter()
    checked = 0
    with args.semantic_file.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            result = verify(record)
            if record.get("label") != result.label:
                raise SystemExit(
                    f"label mismatch at line {line_no}: stored={record.get('label')} exact={result.label}"
                )
            counts[result.label] += 1
            checked += 1
    print(json.dumps({"status": "ok", "checked": checked, "labels": counts}, sort_keys=True))


if __name__ == "__main__":
    main()

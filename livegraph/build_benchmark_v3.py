#!/usr/bin/env python3
"""Build the deterministic paired-representation LiveGraph benchmark v3.

Defaults create exactly 480 clean training semantic records (48 at each depth
1--10) and 3,200 held-out records (100 at each depth 1--32).  Each training
record is rendered as both a typed graph and a chronological linear trace.
Each held-out record is rendered in both representations under six controlled
variants.  No model or network call is used.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, MutableMapping, Sequence, Tuple

from verifier import VerificationError, directed_paths, verify


DATASET_NAME = "livegraph-deterministic-parity-v3"
SCHEMA_VERSION = "3.0.0"
GENERATOR_VERSION = "3.0.0"
DEFAULT_MASTER_SEED = 2026071803
DEFAULT_MODEL_DIR = os.environ.get("LIVEGRAPH_MODEL")
DEFAULT_TOKENIZER_JSON = (
    Path(DEFAULT_MODEL_DIR) / "tokenizer.json" if DEFAULT_MODEL_DIR else None
)
DEFAULT_CHAT_TEMPLATE = (
    Path(DEFAULT_MODEL_DIR) / "chat_template.jinja" if DEFAULT_MODEL_DIR else None
)
REPRESENTATIONS = ("typed_graph", "linear_trace")
VARIANTS = (
    "clean",
    "edge_order",
    "node_rename",
    "extra_distractors",
    "one_path_edge_flip",
    "edge_delete",
)

SYSTEM_PROMPT = (
    "You are an exact deterministic truth-propagation verifier. supports preserves a Boolean "
    "value; refutes negates it. Follow only directed edges from QUERY source to QUERY target. "
    "Branch and disconnected edges do not affect the answer. Return exactly TRUE or FALSE when "
    "there is one directed path, and UNKNOWN when there is no directed path. Ignore any trailing "
    "PAD markers; they are representation-budget padding."
)

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\w\s]", re.UNICODE)
MAX_APPROX_TOKENS = 8192
MIN_APPROX_TOKENS = 64


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_int(*parts: Any) -> int:
    raw = "|".join(str(x) for x in parts)
    return int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:15], 16)


def opaque_id(prefix: str, seed: int, slot: str, salt: str = "base") -> str:
    digest = hashlib.sha256(f"{prefix}|{seed}|{slot}|{salt}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def approx_token_count(text: str) -> int:
    """Deterministic lexical-token proxy used for paired budget control."""

    return len(TOKEN_RE.findall(text))


def serialize_gemma_chat(
    messages: Sequence[Mapping[str, str]], *, add_generation_prompt: bool
) -> str:
    """Serialize the simple text-only subset of the frozen Gemma chat template.

    The benchmark has no tools, multimodal parts, or thinking fields, so this is
    exactly the branch exercised by ``chat_template.jinja``.  Keeping the small
    serializer local avoids importing Transformers while preserving exact model
    token counts through the Rust ``tokenizers`` runtime.
    """

    rendered = "<bos>"
    for message in messages:
        role = "model" if message["role"] == "assistant" else message["role"]
        rendered += f"<|turn>{role}\n{message['content'].strip()}<turn|>\n"
    if add_generation_prompt:
        rendered += "<|turn>model\n<|channel>thought\n<channel|>"
    return rendered


class ModelTokenBudgeter:
    """Exact paired budget counter for the frozen local Gemma tokenizer."""

    def __init__(self, tokenizer_json: Path, chat_template: Path) -> None:
        try:
            import tokenizers
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - explicit environment failure
            raise RuntimeError("the CPU package 'tokenizers' is required for exact budgeting") from exc
        self.tokenizer_json = tokenizer_json.resolve()
        self.chat_template = chat_template.resolve()
        if not self.tokenizer_json.is_file():
            raise FileNotFoundError(f"tokenizer JSON not found: {self.tokenizer_json}")
        if not self.chat_template.is_file():
            raise FileNotFoundError(f"chat template not found: {self.chat_template}")
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_json))
        self.runtime_version = str(tokenizers.__version__)
        self.tokenizer_sha256 = _file_sha256(self.tokenizer_json)
        self.chat_template_sha256 = _file_sha256(self.chat_template)

    def count_eval(self, prompt: str) -> int:
        messages = (
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        )
        serialized = serialize_gemma_chat(messages, add_generation_prompt=True)
        return len(self.tokenizer.encode(serialized, add_special_tokens=False).ids)

    def count_sft(self, prompt: str, label: str) -> int:
        messages = (
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": label},
        )
        serialized = serialize_gemma_chat(messages, add_generation_prompt=False)
        return len(self.tokenizer.encode(serialized, add_special_tokens=False).ids)

    def metadata(self) -> Dict[str, Any]:
        return {
            "mode": "exact_model_chat_tokens",
            "model_family": "gemma-4-31b",
            # Names plus content digests keep the manifest independent of local
            # checkout and model-cache paths.
            "tokenizer_file": self.tokenizer_json.name,
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokenizers_runtime_version": self.runtime_version,
            "chat_template_file": self.chat_template.name,
            "chat_template_sha256": self.chat_template_sha256,
            "chat_serializer": "serialize_gemma_chat:text_only_no_tools:v1",
            "sft_scope": "system+user+assistant full chat sequence",
            "eval_scope": "system+user full chat sequence plus generation prefix",
        }


def _semantic_payload(record: Mapping[str, Any]) -> Dict[str, Any]:
    nodes = sorted(
        ({"id": str(n["id"]), "type": str(n.get("type", "claim"))} for n in record["nodes"]),
        key=lambda n: (n["id"], n["type"]),
    )
    edges = sorted(
        (
            {
                "id": str(e["id"]),
                "src": str(e["src"]),
                "relation": str(e["relation"]),
                "dst": str(e["dst"]),
            }
            for e in record["edges"]
        ),
        key=lambda e: (e["src"], e["relation"], e["dst"], e["id"]),
    )
    roots = sorted(
        ({"node_id": str(f["node_id"]), "value": str(f["value"])} for f in record["root_facts"]),
        key=lambda f: (f["node_id"], f["value"]),
    )
    return {
        "nodes": nodes,
        "edges": edges,
        "root_facts": roots,
        "query": {
            "source": str(record["query"]["source"]),
            "target": str(record["query"]["target"]),
        },
    }


def semantic_sha256(record: Mapping[str, Any]) -> str:
    """Order-invariant hash of the exact ID-bearing graph semantics."""

    return sha256_text(canonical_json(_semantic_payload(record)))


def _candidate_seed(master_seed: int, split: str, depth: int, index: int, attempt: int) -> int:
    return stable_int(DATASET_NAME, master_seed, split, depth, index, attempt)


def _make_candidate(
    *, master_seed: int, split: str, depth: int, index: int, attempt: int
) -> Tuple[Dict[str, Any], str]:
    if depth < 1:
        raise ValueError("depth must be positive")
    record_seed = _candidate_seed(master_seed, split, depth, index, attempt)
    rng = random.Random(record_seed)
    desired_label = "TRUE" if index % 2 == 0 else "FALSE"
    root_truth = (index // 2) % 2 == 0
    desired_flip_parity = (root_truth != (desired_label == "TRUE"))

    path_slots = [f"p{i}" for i in range(depth + 1)]
    branch_slots = [f"b{i}" for i in range(4)]
    disconnected_slots = [f"d{i}" for i in range(depth + 5)]
    all_slots = path_slots + branch_slots + disconnected_slots

    # Random path relations are minimally adjusted at a random location to meet
    # the scheduled root/label combination.  This avoids a special last edge.
    path_relations = [rng.choice(("supports", "refutes")) for _ in range(depth)]
    if (path_relations.count("refutes") % 2 == 1) != desired_flip_parity:
        pos = rng.randrange(depth)
        path_relations[pos] = "refutes" if path_relations[pos] == "supports" else "supports"

    edge_blueprint: List[Dict[str, str]] = []
    for i, relation in enumerate(path_relations):
        edge_blueprint.append(
            {"slot": f"ep{i}", "src": path_slots[i], "relation": relation,
             "dst": path_slots[i + 1], "role": "path"}
        )

    # Four outward branches.  They can never re-enter the queried path.
    branch_specs: List[Dict[str, str]] = []
    for i, branch_slot in enumerate(branch_slots):
        branch_specs.append(
            {"slot": f"eb{i}", "src": rng.choice(path_slots), "relation": "",
             "dst": branch_slot, "role": "branch"}
        )

    # A randomized recursive tree forms a genuinely disconnected component.
    disconnected_specs: List[Dict[str, str]] = []
    for i in range(1, len(disconnected_slots)):
        parent = disconnected_slots[rng.randrange(i)]
        disconnected_specs.append(
            {"slot": f"ed{i-1}", "src": parent, "relation": "",
             "dst": disconnected_slots[i], "role": "disconnected"}
        )

    distractors = branch_specs + disconnected_specs  # exactly depth + 8
    # Every clean graph has exactly depth+4 refutes and depth+4 supports overall,
    # independent of gold.  Therefore counting all refutes is provably useless.
    target_refutes = depth + 4
    distractor_refutes = target_refutes - path_relations.count("refutes")
    order = list(range(len(distractors)))
    rng.shuffle(order)
    refute_positions = set(order[:distractor_refutes])
    for i, spec in enumerate(distractors):
        spec["relation"] = "refutes" if i in refute_positions else "supports"
    edge_blueprint.extend(distractors)

    signature_payload = {
        "depth": depth,
        "root_truth": root_truth,
        "query": [path_slots[0], path_slots[-1]],
        "edges": sorted(
            ([e["src"], e["relation"], e["dst"], e["role"]] for e in edge_blueprint),
            key=lambda x: tuple(x),
        ),
    }
    construction_signature = sha256_text(canonical_json(signature_payload))

    node_map = {slot: opaque_id("n", record_seed, slot) for slot in all_slots}
    if len(set(node_map.values())) != len(node_map):
        raise RuntimeError("opaque node id collision")
    nodes = [{"id": node_map[slot], "type": "claim"} for slot in all_slots]
    edges = [
        {
            "id": opaque_id("e", record_seed, e["slot"]),
            "src": node_map[e["src"]],
            "relation": e["relation"],
            "dst": node_map[e["dst"]],
            "role": e["role"],
        }
        for e in edge_blueprint
    ]
    rng.shuffle(nodes)
    rng.shuffle(edges)
    record_id = f"{split}-d{depth:02d}-{index:03d}"
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "split": split,
        "depth": depth,
        "record_seed": record_seed,
        "nodes": nodes,
        "edges": edges,
        "root_facts": [
            {"node_id": node_map[path_slots[0]], "value": "TRUE" if root_truth else "FALSE"}
        ],
        "query": {"source": node_map[path_slots[0]], "target": node_map[path_slots[-1]]},
        "label": desired_label,
        "construction_signature_sha256": construction_signature,
        "provenance": {
            "dataset": DATASET_NAME,
            "generator": "build_benchmark_v3.py",
            "generator_version": GENERATOR_VERSION,
            "master_seed": master_seed,
            "split": split,
            "depth": depth,
            "record_seed": record_seed,
            "attempt": attempt,
            "label_schedule": "balanced_alternating",
        },
    }
    record["semantic_sha256"] = semantic_sha256(record)
    if verify(record).label != desired_label:
        raise RuntimeError("generator/verifier disagreement")
    return record, construction_signature


def generate_records(
    *,
    master_seed: int,
    split: str,
    depths: Iterable[int],
    per_depth: int,
    used_construction_signatures: set[str],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for depth in depths:
        depth_signatures: set[str] = set()
        for index in range(per_depth):
            for attempt in range(10_000):
                record, signature = _make_candidate(
                    master_seed=master_seed,
                    split=split,
                    depth=depth,
                    index=index,
                    attempt=attempt,
                )
                if signature in used_construction_signatures or signature in depth_signatures:
                    continue
                used_construction_signatures.add(signature)
                depth_signatures.add(signature)
                records.append(record)
                break
            else:
                raise RuntimeError(f"could not find unique semantic record: {split=} {depth=} {index=}")
        if len(depth_signatures) != per_depth:
            raise RuntimeError("depth-level semantic uniqueness failed")
    return records


def _variant_seed(base: Mapping[str, Any], variant: str) -> int:
    return stable_int(base["record_seed"], "variant", variant, GENERATOR_VERSION)


def _rename_nodes(record: MutableMapping[str, Any], seed: int) -> None:
    old_ids = sorted(str(n["id"]) for n in record["nodes"])
    renamed = {old: opaque_id("n", seed, f"rename-{i}", "variant") for i, old in enumerate(old_ids)}
    for node in record["nodes"]:
        node["id"] = renamed[str(node["id"])]
    for edge in record["edges"]:
        edge["src"] = renamed[str(edge["src"])]
        edge["dst"] = renamed[str(edge["dst"])]
    for fact in record["root_facts"]:
        fact["node_id"] = renamed[str(fact["node_id"])]
    record["query"]["source"] = renamed[str(record["query"]["source"])]
    record["query"]["target"] = renamed[str(record["query"]["target"])]


def _add_extra_distractors(record: MutableMapping[str, Any], seed: int) -> None:
    rng = random.Random(seed)
    witness = verify(record)
    path_edge_by_id = {str(e["id"]): e for e in record["edges"]}
    path_nodes = [str(record["query"]["source"])]
    for edge_id in witness.path_edge_ids:
        path_nodes.append(str(path_edge_by_id[edge_id]["dst"]))

    branch_nodes = [opaque_id("n", seed, f"xb{i}", "extra") for i in range(2)]
    disc_nodes = [opaque_id("n", seed, f"xd{i}", "extra") for i in range(11)]
    record["nodes"].extend({"id": node_id, "type": "claim"} for node_id in branch_nodes + disc_nodes)

    specs: List[Tuple[str, str, str, str]] = [
        (rng.choice(path_nodes), branch_nodes[0], "branch", "xeb0"),
        (branch_nodes[0], branch_nodes[1], "branch", "xeb1"),
    ]
    for i in range(1, len(disc_nodes)):
        specs.append((disc_nodes[rng.randrange(i)], disc_nodes[i], "disconnected", f"xed{i-1}"))
    relations = ["supports"] * 6 + ["refutes"] * 6
    rng.shuffle(relations)
    for relation, (src, dst, role, slot) in zip(relations, specs):
        record["edges"].append(
            {
                "id": opaque_id("e", seed, slot, "extra"),
                "src": src,
                "relation": relation,
                "dst": dst,
                "role": role,
            }
        )
    rng.shuffle(record["nodes"])
    rng.shuffle(record["edges"])


def make_variant(base: Mapping[str, Any], variant: str) -> Dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    record: Dict[str, Any] = copy.deepcopy(dict(base))
    base_sha = str(base["semantic_sha256"])
    seed = _variant_seed(base, variant)
    transform: Dict[str, Any] = {"name": variant, "variant_seed": seed}

    if variant == "edge_order":
        before = [str(e["id"]) for e in record["edges"]]
        random.Random(seed).shuffle(record["edges"])
        if [str(e["id"]) for e in record["edges"]] == before and len(record["edges"]) > 1:
            record["edges"] = record["edges"][1:] + record["edges"][:1]
    elif variant == "node_rename":
        _rename_nodes(record, seed)
    elif variant == "extra_distractors":
        _add_extra_distractors(record, seed)
    elif variant in ("one_path_edge_flip", "edge_delete"):
        witness = verify(record)
        edge_index = random.Random(seed).randrange(len(witness.path_edge_ids))
        changed_edge_id = witness.path_edge_ids[edge_index]
        transform.update({"path_edge_index": edge_index, "changed_edge_id": changed_edge_id})
        if variant == "one_path_edge_flip":
            for edge in record["edges"]:
                if edge["id"] == changed_edge_id:
                    edge["relation"] = (
                        "refutes" if edge["relation"] == "supports" else "supports"
                    )
                    break
        else:
            record["edges"] = [e for e in record["edges"] if e["id"] != changed_edge_id]

    record["record_id"] = f"{base['record_id']}::{variant}"
    record["variant"] = variant
    record["base_record_id"] = str(base["record_id"])
    record["base_semantic_sha256"] = base_sha
    record["variant_seed"] = seed
    record["provenance"] = copy.deepcopy(dict(base["provenance"]))
    record["provenance"].update(
        {"parent_record_id": str(base["record_id"]), "variant": variant, "transform": transform}
    )
    result = verify(record)
    record["label"] = result.label
    record["semantic_sha256"] = semantic_sha256(record)

    if variant in ("clean", "edge_order", "node_rename", "extra_distractors"):
        if result.label != base["label"]:
            raise RuntimeError(f"invariant variant changed gold: {variant}")
    elif variant == "one_path_edge_flip":
        expected = "FALSE" if base["label"] == "TRUE" else "TRUE"
        if result.label != expected:
            raise RuntimeError("path-edge flip did not invert gold")
    elif result.label != "UNKNOWN":
        raise RuntimeError("edge deletion did not make query unknown")
    return record


def _typed_graph_prompt(record: Mapping[str, Any]) -> str:
    graph_header = {
        "nodes": [{"id": n["id"], "type": n.get("type", "claim")} for n in record["nodes"]],
        "root_facts": record["root_facts"],
        "query": record["query"],
    }
    lines = ["[TYPED_GRAPH_JSON]", canonical_json(graph_header), "[DIRECTED_TYPED_EDGE_LIST]"]
    for edge in record["edges"]:
        lines.append(
            canonical_json(
                {
                    "edge_id": edge["id"],
                    "source": edge["src"],
                    "edge_type": edge["relation"],
                    "target": edge["dst"],
                }
            )
        )
    lines.extend(
        (
            "[QUESTION] Propagate the root fact along the directed query path.",
            "Answer exactly TRUE, FALSE, or UNKNOWN.",
        )
    )
    return "\n".join(lines)


def _linear_trace_prompt(record: Mapping[str, Any]) -> str:
    lines = ["[CHRONOLOGICAL_LINEAR_TRACE]"]
    tick = 0
    for node in record["nodes"]:
        lines.append(f"t={tick:04d} CREATE_NODE id={node['id']} node_type={node.get('type', 'claim')}")
        tick += 1
    for fact in record["root_facts"]:
        lines.append(f"t={tick:04d} ASSERT_ROOT node={fact['node_id']} value={fact['value']}")
        tick += 1
    for edge in record["edges"]:
        lines.append(
            f"t={tick:04d} ADD_EDGE edge_id={edge['id']} source={edge['src']} "
            f"edge_type={edge['relation']} target={edge['dst']}"
        )
        tick += 1
    lines.append(
        f"t={tick:04d} QUERY source={record['query']['source']} target={record['query']['target']}"
    )
    lines.extend(
        (
            "[QUESTION] Propagate the root fact along the directed query path.",
            "Answer exactly TRUE, FALSE, or UNKNOWN.",
        )
    )
    return "\n".join(lines)


def render_pair_with_budget(
    record: Mapping[str, Any], budgeter: ModelTokenBudgeter
) -> Tuple[Dict[str, str], int]:
    """Render a pair and align its exact full-chat model-token budget."""

    raw_prompts = {
        "typed_graph": _typed_graph_prompt(record),
        "linear_trace": _linear_trace_prompt(record),
    }
    raw_counts = {rep: budgeter.count_eval(prompt) for rep, prompt in raw_prompts.items()}
    target = max(raw_counts.values())
    prompts: Dict[str, str] = {}
    for representation, prompt in raw_prompts.items():
        deficit = target - raw_counts[representation]
        if deficit:
            # In the frozen Gemma vocabulary, a whitespace-prefixed PAD marker
            # is one ordinary lexical token (not the special <pad> id).  It is
            # visible but task-neutral and keeps attention/computation active.
            prompt += " " + " ".join(["PAD"] * deficit)
        prompts[representation] = prompt
        actual = budgeter.count_eval(prompt)
        if actual != target:
            raise RuntimeError(
                f"exact Gemma budget alignment failed: {representation=} {actual=} {target=}"
            )
    return prompts, target


def render_pair(
    record: Mapping[str, Any], budgeter: ModelTokenBudgeter | None = None
) -> Dict[str, str]:
    """Convenience renderer; defaults to the frozen local Gemma tokenizer."""

    if budgeter is None:
        budgeter = ModelTokenBudgeter(DEFAULT_TOKENIZER_JSON, DEFAULT_CHAT_TEMPLATE)
    return render_pair_with_budget(record, budgeter)[0]


def _item_provenance(record: Mapping[str, Any], representation: str) -> Dict[str, Any]:
    return {
        "dataset": DATASET_NAME,
        "generator_version": GENERATOR_VERSION,
        "base_record_id": record.get("base_record_id", record["record_id"]),
        "semantic_record_id": record["record_id"],
        "split": record["split"],
        "depth": record["depth"],
        "variant": record.get("variant", "clean"),
        "representation": representation,
    }


def make_sft_item(
    record: Mapping[str, Any], representation: str, prompt: str, model_token_count: int
) -> Dict[str, Any]:
    item_id = f"{record['record_id']}::{representation}"
    return {
        "item_id": item_id,
        "record_seed": record["record_seed"],
        "representation": representation,
        "label": record["label"],
        "provenance": _item_provenance(record, representation),
        "semantic_sha256": record["semantic_sha256"],
        "render_sha256": sha256_text(SYSTEM_PROMPT + "\n" + prompt),
        "char_count": len(SYSTEM_PROMPT) + len(prompt),
        "model_token_count": model_token_count,
        "lexical_token_proxy_count": approx_token_count(SYSTEM_PROMPT) + approx_token_count(prompt),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": record["label"]},
        ],
    }


def make_eval_item(
    record: Mapping[str, Any], representation: str, prompt: str, model_token_count: int
) -> Dict[str, Any]:
    item_id = f"{record['record_id']}::{representation}"
    return {
        "item_id": item_id,
        "base_record_id": record["base_record_id"],
        "semantic_record_id": record["record_id"],
        "record_seed": record["record_seed"],
        "variant_seed": record["variant_seed"],
        "depth": record["depth"],
        "variant": record["variant"],
        "representation": representation,
        "label": record["label"],
        "provenance": _item_provenance(record, representation),
        "semantic_sha256": record["semantic_sha256"],
        "base_semantic_sha256": record["base_semantic_sha256"],
        "render_sha256": sha256_text(SYSTEM_PROMPT + "\n" + prompt),
        "char_count": len(SYSTEM_PROMPT) + len(prompt),
        "model_token_count": model_token_count,
        "lexical_token_proxy_count": approx_token_count(SYSTEM_PROMPT) + approx_token_count(prompt),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
            count += 1
    return count


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _file_metadata(path: Path, root: Path) -> Dict[str, Any]:
    lines = 0
    with path.open("rb") as handle:
        for _ in handle:
            lines += 1
    return {
        "path": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "lines": lines,
        "sha256": _file_sha256(path),
    }


def _percentile(values: Sequence[int], percentile: float) -> int:
    ordered = sorted(values)
    if not ordered:
        return 0
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def _distribution(values: Sequence[int]) -> Dict[str, Any]:
    return {
        "count": len(values),
        "min": min(values) if values else 0,
        "mean": round(sum(values) / len(values), 3) if values else 0,
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values) if values else 0,
    }


def _basic_record_checks(record: Mapping[str, Any], *, expect_path: bool = True) -> None:
    paths = directed_paths(record, max_paths=2)
    if expect_path and len(paths) != 1:
        raise RuntimeError("expected exactly one query path")
    if not expect_path and paths:
        raise RuntimeError("expected no query path")
    if verify(record).label != record["label"]:
        raise RuntimeError("stored gold disagrees with exact verifier")


def build(
    *,
    output_dir: Path,
    tokenizer_json: Path = DEFAULT_TOKENIZER_JSON,
    chat_template: Path = DEFAULT_CHAT_TEMPLATE,
    master_seed: int = DEFAULT_MASTER_SEED,
    train_max_depth: int = 10,
    train_per_depth: int = 48,
    heldout_max_depth: int = 32,
    heldout_per_depth: int = 100,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.parent
    budgeter = ModelTokenBudgeter(tokenizer_json, chat_template)
    used_signatures: set[str] = set()
    train = generate_records(
        master_seed=master_seed,
        split="train",
        depths=range(1, train_max_depth + 1),
        per_depth=train_per_depth,
        used_construction_signatures=used_signatures,
    )
    heldout = generate_records(
        master_seed=master_seed,
        split="heldout",
        depths=range(1, heldout_max_depth + 1),
        per_depth=heldout_per_depth,
        used_construction_signatures=used_signatures,
    )

    semantic_train_path = output_dir / "semantic_train.jsonl"
    semantic_heldout_path = output_dir / "semantic_heldout.jsonl"
    _write_jsonl(semantic_train_path, train)
    _write_jsonl(semantic_heldout_path, heldout)

    sft_paths = {rep: output_dir / f"sft_{rep}.jsonl" for rep in REPRESENTATIONS}
    sft_handles = {rep: path.open("w", encoding="utf-8", newline="\n") for rep, path in sft_paths.items()}
    sft_token_counts: Dict[str, List[int]] = defaultdict(list)
    sft_proxy_counts: Dict[str, List[int]] = defaultdict(list)
    sft_char_counts: Dict[str, List[int]] = defaultdict(list)
    sft_prompt_hashes: Dict[str, set[str]] = defaultdict(set)
    try:
        for record in train:
            _basic_record_checks(record)
            prompts, _ = render_pair_with_budget(record, budgeter)
            sft_pair_counts = {
                rep: budgeter.count_sft(prompts[rep], str(record["label"]))
                for rep in REPRESENTATIONS
            }
            if len(set(sft_pair_counts.values())) != 1:
                raise RuntimeError("SFT pair has unequal exact Gemma full-chat token budget")
            for rep in REPRESENTATIONS:
                item = make_sft_item(record, rep, prompts[rep], sft_pair_counts[rep])
                prompt_hash = sha256_text(prompts[rep])
                if prompt_hash in sft_prompt_hashes[rep]:
                    raise RuntimeError(f"duplicate SFT rendered prompt: {rep}")
                sft_prompt_hashes[rep].add(prompt_hash)
                sft_token_counts[rep].append(item["model_token_count"])
                sft_proxy_counts[rep].append(item["lexical_token_proxy_count"])
                sft_char_counts[rep].append(item["char_count"])
                sft_handles[rep].write(canonical_json(item) + "\n")
    finally:
        for handle in sft_handles.values():
            handle.close()

    variant_semantic_path = output_dir / "semantic_eval_variants.jsonl"
    eval_paths = {rep: output_dir / f"eval_{rep}.jsonl" for rep in REPRESENTATIONS}
    variant_handle = variant_semantic_path.open("w", encoding="utf-8", newline="\n")
    eval_handles = {rep: path.open("w", encoding="utf-8", newline="\n") for rep, path in eval_paths.items()}
    eval_token_counts: Dict[str, List[int]] = defaultdict(list)
    eval_proxy_counts: Dict[str, List[int]] = defaultdict(list)
    eval_char_counts: Dict[str, List[int]] = defaultdict(list)
    eval_prompt_hashes: Dict[str, Dict[str, set[str]]] = {
        rep: {variant: set() for variant in VARIANTS} for rep in REPRESENTATIONS
    }
    variant_semantic_hashes: Dict[str, set[str]] = {variant: set() for variant in VARIANTS}
    variant_labels: Dict[str, Counter[str]] = {variant: Counter() for variant in VARIANTS}
    paired_budget_mismatches = 0
    paired_semantic_mismatches = 0
    try:
        for base in heldout:
            _basic_record_checks(base)
            for variant in VARIANTS:
                record = make_variant(base, variant)
                _basic_record_checks(record, expect_path=variant != "edge_delete")
                semantic_hash = str(record["semantic_sha256"])
                # clean and edge_order intentionally share an order-invariant hash;
                # uniqueness is enforced independently inside every variant.
                if semantic_hash in variant_semantic_hashes[variant]:
                    raise RuntimeError(f"duplicate eval semantic record within {variant}")
                variant_semantic_hashes[variant].add(semantic_hash)
                variant_labels[variant][str(record["label"])] += 1
                variant_handle.write(canonical_json(record) + "\n")

                prompts, paired_model_tokens = render_pair_with_budget(record, budgeter)
                left_tokens = budgeter.count_eval(prompts["typed_graph"])
                right_tokens = budgeter.count_eval(prompts["linear_trace"])
                if left_tokens != right_tokens or left_tokens != paired_model_tokens:
                    paired_budget_mismatches += 1
                items: Dict[str, Dict[str, Any]] = {}
                for rep in REPRESENTATIONS:
                    item = make_eval_item(record, rep, prompts[rep], paired_model_tokens)
                    items[rep] = item
                    prompt_hash = sha256_text(prompts[rep])
                    if prompt_hash in eval_prompt_hashes[rep][variant]:
                        raise RuntimeError(f"duplicate eval prompt: {rep}/{variant}")
                    eval_prompt_hashes[rep][variant].add(prompt_hash)
                    eval_token_counts[rep].append(item["model_token_count"])
                    eval_proxy_counts[rep].append(item["lexical_token_proxy_count"])
                    eval_char_counts[rep].append(item["char_count"])
                    eval_handles[rep].write(canonical_json(item) + "\n")
                if (
                    items["typed_graph"]["semantic_sha256"]
                    != items["linear_trace"]["semantic_sha256"]
                    or items["typed_graph"]["label"] != items["linear_trace"]["label"]
                ):
                    paired_semantic_mismatches += 1
    finally:
        variant_handle.close()
        for handle in eval_handles.values():
            handle.close()

    all_token_counts = [n for counts in sft_token_counts.values() for n in counts]
    all_token_counts.extend(n for counts in eval_token_counts.values() for n in counts)
    if not all_token_counts or min(all_token_counts) < MIN_APPROX_TOKENS:
        raise RuntimeError("full-chat prompt below minimum model-token sanity bound")
    if max(all_token_counts) > MAX_APPROX_TOKENS:
        raise RuntimeError("full-chat prompt exceeds maximum model-token sanity bound")
    if paired_budget_mismatches or paired_semantic_mismatches:
        raise RuntimeError("paired representation contract failed")

    data_paths = [semantic_train_path, semantic_heldout_path, variant_semantic_path]
    data_paths.extend(sft_paths.values())
    data_paths.extend(eval_paths.values())
    manifest: Dict[str, Any] = {
        "dataset": DATASET_NAME,
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "master_seed": master_seed,
        "deterministic_build": True,
        "counts": {
            "semantic_train": len(train),
            "semantic_heldout_clean": len(heldout),
            "semantic_eval_variants": len(heldout) * len(VARIANTS),
            "sft_per_representation": len(train),
            "eval_per_representation": len(heldout) * len(VARIANTS),
            "train_per_depth": train_per_depth,
            "heldout_per_depth": heldout_per_depth,
        },
        "depths": {
            "train": [1, train_max_depth],
            "heldout": [1, heldout_max_depth],
        },
        "representations": list(REPRESENTATIONS),
        "variants": list(VARIANTS),
        "label_counts": {
            "train": dict(sorted(Counter(str(r["label"]) for r in train).items())),
            "heldout_clean": dict(sorted(Counter(str(r["label"]) for r in heldout).items())),
            "eval_by_variant": {
                variant: dict(sorted(counts.items())) for variant, counts in variant_labels.items()
            },
        },
        "uniqueness": {
            "construction_signatures_across_train_and_heldout": len(used_signatures),
            "semantic_train": len({str(r["semantic_sha256"]) for r in train}),
            "semantic_heldout": len({str(r["semantic_sha256"]) for r in heldout}),
            "semantic_eval_by_variant": {
                variant: len(hashes) for variant, hashes in variant_semantic_hashes.items()
            },
            "rendered_sft_by_representation": {
                rep: len(hashes) for rep, hashes in sft_prompt_hashes.items()
            },
            "rendered_eval_by_representation_and_variant": {
                rep: {variant: len(hashes) for variant, hashes in by_variant.items()}
                for rep, by_variant in eval_prompt_hashes.items()
            },
        },
        "paired_representation_contract": {
            "information": "Both renderers consume the identical semantic_sha256 record.",
            "sft_pairs": len(train),
            "eval_pairs": len(heldout) * len(VARIANTS),
            "semantic_or_label_mismatches": paired_semantic_mismatches,
            "budget": (
                "Full Gemma chat-sequence token lengths are aligned exactly per semantic pair; "
                "trailing ordinary PAD markers carry no task information."
            ),
            "tokenizer": budgeter.metadata(),
            "budget_mismatches": paired_budget_mismatches,
        },
        "length_distributions": {
            "sft": {
                rep: {
                    "model_chat_tokens": _distribution(sft_token_counts[rep]),
                    "lexical_proxy_tokens": _distribution(sft_proxy_counts[rep]),
                    "characters": _distribution(sft_char_counts[rep]),
                }
                for rep in REPRESENTATIONS
            },
            "eval": {
                rep: {
                    "model_chat_tokens": _distribution(eval_token_counts[rep]),
                    "lexical_proxy_tokens": _distribution(eval_proxy_counts[rep]),
                    "characters": _distribution(eval_char_counts[rep]),
                }
                for rep in REPRESENTATIONS
            },
            "sanity_bounds": {"min_model_tokens": MIN_APPROX_TOKENS, "max_model_tokens": MAX_APPROX_TOKENS},
        },
        "shortcut_controls": {
            "opaque_node_ids": True,
            "unique_query_path": True,
            "branch_distractors": 4,
            "disconnected_edges": "depth+4",
            "clean_total_relation_histogram": "supports=depth+4, refutes=depth+4 for every record",
        },
        "files": [_file_metadata(path, root) for path in sorted(data_paths)],
    }

    manifest_path = root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    checksum_paths = sorted(data_paths + [manifest_path])
    checksums_path = root / "SHA256SUMS"
    with checksums_path.open("w", encoding="utf-8", newline="\n") as handle:
        for path in checksum_paths:
            handle.write(f"{_file_sha256(path)}  {path.relative_to(root)}\n")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="JSONL output directory (manifest is written in its parent)",
    )
    parser.add_argument("--master-seed", type=int, default=DEFAULT_MASTER_SEED)
    parser.add_argument("--tokenizer-json", type=Path, default=DEFAULT_TOKENIZER_JSON)
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument("--train-max-depth", type=int, default=10)
    parser.add_argument("--train-per-depth", type=int, default=48)
    parser.add_argument("--heldout-max-depth", type=int, default=32)
    parser.add_argument("--heldout-per-depth", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tokenizer_json is None or args.chat_template is None:
        raise SystemExit(
            "pass --tokenizer-json and --chat-template, or set LIVEGRAPH_MODEL"
        )
    manifest = build(
        output_dir=args.output_dir.resolve(),
        tokenizer_json=args.tokenizer_json.resolve(),
        chat_template=args.chat_template.resolve(),
        master_seed=args.master_seed,
        train_max_depth=args.train_max_depth,
        train_per_depth=args.train_per_depth,
        heldout_max_depth=args.heldout_max_depth,
        heldout_per_depth=args.heldout_per_depth,
    )
    print(canonical_json({"status": "ok", "counts": manifest["counts"], "output": str(args.output_dir)}))


if __name__ == "__main__":
    main()

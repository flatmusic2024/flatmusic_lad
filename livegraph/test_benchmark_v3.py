#!/usr/bin/env python3
"""CPU-only integrity tests for generated LiveGraph benchmark v3 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping

import build_benchmark_v3 as builder
from verifier import directed_paths, exact_match, verify


DATA_DIR = Path(__file__).resolve().parent / "data"
ROOT_DIR = DATA_DIR.parent
TOKENIZER_JSON = (
    Path(os.environ["LIVEGRAPH_TOKENIZER_JSON"]).resolve()
    if os.environ.get("LIVEGRAPH_TOKENIZER_JSON")
    else None
)
CHAT_TEMPLATE = (
    Path(os.environ["LIVEGRAPH_CHAT_TEMPLATE"]).resolve()
    if os.environ.get("LIVEGRAPH_CHAT_TEMPLATE")
    else None
)
NODE_ID_RE = re.compile(r"^n_[0-9a-f]{12}$")
EDGE_ID_RE = re.compile(r"^e_[0-9a-f]{12}$")


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise AssertionError(f"invalid JSON at {path}:{line_no}: {exc}") from exc


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return list(iter_jsonl(path))


class BenchmarkV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (DATA_DIR / "semantic_train.jsonl").exists():
            raise unittest.SkipTest("build data first: python build_benchmark_v3.py")
        cls.train = load_jsonl(DATA_DIR / "semantic_train.jsonl")
        cls.heldout = load_jsonl(DATA_DIR / "semantic_heldout.jsonl")
        cls.manifest = json.loads((ROOT_DIR / "manifest.json").read_text(encoding="utf-8"))
        tokenizer_meta = cls.manifest["paired_representation_contract"]["tokenizer"]
        tokenizer_json = TOKENIZER_JSON
        chat_template = CHAT_TEMPLATE
        # Backward compatibility for the original frozen paper manifest.
        if tokenizer_json is None and tokenizer_meta.get("tokenizer_path"):
            candidate = Path(tokenizer_meta["tokenizer_path"])
            tokenizer_json = candidate if candidate.is_file() else None
        if chat_template is None and tokenizer_meta.get("chat_template_path"):
            candidate = Path(tokenizer_meta["chat_template_path"])
            chat_template = candidate if candidate.is_file() else None
        if tokenizer_json is None or chat_template is None:
            raise RuntimeError(
                "set LIVEGRAPH_TOKENIZER_JSON and LIVEGRAPH_CHAT_TEMPLATE, "
                "or pass their CLI options"
            )
        cls.tokenizer_json = tokenizer_json
        cls.chat_template = chat_template
        cls.budgeter = builder.ModelTokenBudgeter(
            cls.tokenizer_json, cls.chat_template
        )

    def test_01_exact_counts_depth_balance_and_semantic_uniqueness(self) -> None:
        self.assertEqual(len(self.train), 480)
        self.assertEqual(len(self.heldout), 3200)
        train_depths = Counter(int(r["depth"]) for r in self.train)
        heldout_depths = Counter(int(r["depth"]) for r in self.heldout)
        self.assertEqual(train_depths, Counter({depth: 48 for depth in range(1, 11)}))
        self.assertEqual(heldout_depths, Counter({depth: 100 for depth in range(1, 33)}))

        all_construction_signatures: set[str] = set()
        all_record_ids: set[str] = set()
        all_seeds: set[int] = set()
        split_semantic_hashes: Dict[str, set[str]] = {}
        for split, rows, expected_per_label in (
            ("train", self.train, 24),
            ("heldout", self.heldout, 50),
        ):
            hashes: set[str] = set()
            for depth, group_iter in itertools.groupby(rows, key=lambda r: int(r["depth"])):
                group = list(group_iter)
                self.assertEqual(
                    Counter(str(r["label"]) for r in group),
                    Counter({"TRUE": expected_per_label, "FALSE": expected_per_label}),
                )
                # This is the critical depth-level ID-independent uniqueness check.
                self.assertEqual(
                    len({str(r["construction_signature_sha256"]) for r in group}),
                    len(group),
                    f"normalized semantic duplicate at {split=} {depth=}",
                )
                root_label_cells = Counter(
                    (str(r["root_facts"][0]["value"]), str(r["label"])) for r in group
                )
                expected_cell = len(group) // 4
                self.assertEqual(set(root_label_cells.values()), {expected_cell})
            for record in rows:
                signature = str(record["construction_signature_sha256"])
                self.assertNotIn(signature, all_construction_signatures)
                all_construction_signatures.add(signature)
                self.assertNotIn(record["record_id"], all_record_ids)
                all_record_ids.add(str(record["record_id"]))
                self.assertNotIn(record["record_seed"], all_seeds)
                all_seeds.add(int(record["record_seed"]))
                self.assertNotIn(record["semantic_sha256"], hashes)
                hashes.add(str(record["semantic_sha256"]))
            split_semantic_hashes[split] = hashes
        self.assertTrue(split_semantic_hashes["train"].isdisjoint(split_semantic_hashes["heldout"]))

    def test_02_path_correctness_opaque_ids_and_count_shortcut_control(self) -> None:
        for record in self.train + self.heldout:
            depth = int(record["depth"])
            witness = verify(record)
            self.assertEqual(witness.label, record["label"])
            self.assertEqual(len(witness.path_edge_ids), depth)
            self.assertEqual(len(directed_paths(record, max_paths=2)), 1)
            self.assertTrue(exact_match(str(record["label"]), record))
            self.assertFalse(exact_match(str(record["label"]).lower(), record))

            node_ids = [str(n["id"]) for n in record["nodes"]]
            edge_ids = [str(e["id"]) for e in record["edges"]]
            self.assertTrue(all(NODE_ID_RE.fullmatch(node_id) for node_id in node_ids))
            self.assertTrue(all(EDGE_ID_RE.fullmatch(edge_id) for edge_id in edge_ids))
            self.assertEqual(len(node_ids), len(set(node_ids)))
            self.assertEqual(len(edge_ids), len(set(edge_ids)))
            relation_counts = Counter(str(e["relation"]) for e in record["edges"])
            self.assertEqual(relation_counts, Counter({"supports": depth + 4, "refutes": depth + 4}))
            role_counts = Counter(str(e["role"]) for e in record["edges"])
            self.assertEqual(role_counts["path"], depth)
            self.assertEqual(role_counts["branch"], 4)
            self.assertEqual(role_counts["disconnected"], depth + 4)

    def test_03_deterministic_generation(self) -> None:
        first, first_sig = builder._make_candidate(
            master_seed=builder.DEFAULT_MASTER_SEED,
            split="heldout",
            depth=17,
            index=41,
            attempt=0,
        )
        second, second_sig = builder._make_candidate(
            master_seed=builder.DEFAULT_MASTER_SEED,
            split="heldout",
            depth=17,
            index=41,
            attempt=0,
        )
        self.assertEqual(first_sig, second_sig)
        self.assertEqual(builder.canonical_json(first), builder.canonical_json(second))

    def test_04_variants_are_causal_and_unique(self) -> None:
        expected_rows = len(self.heldout) * len(builder.VARIANTS)
        path = DATA_DIR / "semantic_eval_variants.jsonl"
        rows_seen = 0
        variant_hashes: Dict[str, set[str]] = {variant: set() for variant in builder.VARIANTS}
        variant_depth_counts: Counter[tuple[str, int]] = Counter()
        variant_labels: Dict[str, Counter[str]] = defaultdict(Counter)
        stream = iter_jsonl(path)
        for base in self.heldout:
            group = [next(stream) for _ in builder.VARIANTS]
            self.assertEqual([r["variant"] for r in group], list(builder.VARIANTS))
            by_variant = {str(r["variant"]): r for r in group}
            clean = by_variant["clean"]
            self.assertEqual(clean["semantic_sha256"], base["semantic_sha256"])
            self.assertEqual(clean["label"], base["label"])
            self.assertEqual(
                by_variant["edge_order"]["semantic_sha256"], clean["semantic_sha256"]
            )
            self.assertNotEqual(
                [e["id"] for e in by_variant["edge_order"]["edges"]],
                [e["id"] for e in clean["edges"]],
            )

            for invariant in ("node_rename", "extra_distractors"):
                self.assertEqual(by_variant[invariant]["label"], clean["label"])
                self.assertEqual(
                    verify(by_variant[invariant]).path_relations,
                    verify(clean).path_relations,
                )
            self.assertTrue(
                set(str(n["id"]) for n in by_variant["node_rename"]["nodes"]).isdisjoint(
                    str(n["id"]) for n in clean["nodes"]
                )
            )
            self.assertEqual(
                len(by_variant["extra_distractors"]["edges"]), len(clean["edges"]) + 12
            )

            flipped = by_variant["one_path_edge_flip"]
            self.assertEqual(flipped["label"], "FALSE" if clean["label"] == "TRUE" else "TRUE")
            clean_edges = {str(e["id"]): str(e["relation"]) for e in clean["edges"]}
            flipped_edges = {str(e["id"]): str(e["relation"]) for e in flipped["edges"]}
            self.assertEqual(
                sum(clean_edges[edge_id] != flipped_edges[edge_id] for edge_id in clean_edges), 1
            )
            deleted = by_variant["edge_delete"]
            self.assertEqual(deleted["label"], "UNKNOWN")
            self.assertEqual(len(deleted["edges"]), len(clean["edges"]) - 1)
            self.assertEqual(directed_paths(deleted, max_paths=2), [])

            for row in group:
                variant = str(row["variant"])
                semantic_hash = str(row["semantic_sha256"])
                self.assertNotIn(semantic_hash, variant_hashes[variant])
                variant_hashes[variant].add(semantic_hash)
                variant_depth_counts[(variant, int(row["depth"]))] += 1
                variant_labels[variant][str(row["label"])] += 1
                self.assertEqual(verify(row).label, row["label"])
                rows_seen += 1
        self.assertEqual(list(stream), [])
        self.assertEqual(rows_seen, expected_rows)
        for variant in builder.VARIANTS:
            self.assertEqual(len(variant_hashes[variant]), 3200)
            for depth in range(1, 33):
                self.assertEqual(variant_depth_counts[(variant, depth)], 100)
        for variant in ("clean", "edge_order", "node_rename", "extra_distractors", "one_path_edge_flip"):
            self.assertEqual(variant_labels[variant], Counter({"TRUE": 1600, "FALSE": 1600}))
        self.assertEqual(variant_labels["edge_delete"], Counter({"UNKNOWN": 3200}))

    def test_05_sft_rendered_prompt_uniqueness_and_pairing(self) -> None:
        by_rep = {rep: load_jsonl(DATA_DIR / f"sft_{rep}.jsonl") for rep in builder.REPRESENTATIONS}
        for rep, rows in by_rep.items():
            self.assertEqual(len(rows), 480)
            self.assertEqual(len({str(r["item_id"]) for r in rows}), 480)
            self.assertEqual(len({str(r["render_sha256"]) for r in rows}), 480)
            self.assertTrue(all(r["representation"] == rep for r in rows))
            self.assertTrue(
                all(r["messages"][-1] == {"role": "assistant", "content": r["label"]} for r in rows)
            )
        for typed, linear in zip(by_rep["typed_graph"], by_rep["linear_trace"]):
            self.assertEqual(typed["semantic_sha256"], linear["semantic_sha256"])
            self.assertEqual(typed["label"], linear["label"])
            self.assertEqual(typed["record_seed"], linear["record_seed"])
            self.assertEqual(typed["model_token_count"], linear["model_token_count"])
            for item in (typed, linear):
                prompt = str(item["messages"][1]["content"])
                self.assertEqual(
                    self.budgeter.count_sft(prompt, str(item["label"])),
                    item["model_token_count"],
                )
            self.assertNotEqual(typed["render_sha256"], linear["render_sha256"])

    def test_06_eval_rendered_uniqueness_depth100_pairing_and_budget(self) -> None:
        typed_stream = iter_jsonl(DATA_DIR / "eval_typed_graph.jsonl")
        linear_stream = iter_jsonl(DATA_DIR / "eval_linear_trace.jsonl")
        prompt_hashes: Dict[str, Dict[tuple[str, int], set[str]]] = {
            rep: defaultdict(set) for rep in builder.REPRESENTATIONS
        }
        item_ids: Dict[str, set[str]] = {rep: set() for rep in builder.REPRESENTATIONS}
        tokens: Dict[str, List[int]] = defaultdict(list)
        proxies: Dict[str, List[int]] = defaultdict(list)
        chars: Dict[str, List[int]] = defaultdict(list)
        rows = 0
        for typed, linear in itertools.zip_longest(typed_stream, linear_stream):
            self.assertIsNotNone(typed)
            self.assertIsNotNone(linear)
            assert typed is not None and linear is not None
            self.assertEqual(typed["semantic_record_id"], linear["semantic_record_id"])
            self.assertEqual(typed["semantic_sha256"], linear["semantic_sha256"])
            self.assertEqual(typed["label"], linear["label"])
            self.assertEqual(typed["variant"], linear["variant"])
            self.assertEqual(typed["depth"], linear["depth"])
            self.assertEqual(typed["model_token_count"], linear["model_token_count"])
            for rep, item in (("typed_graph", typed), ("linear_trace", linear)):
                key = (str(item["variant"]), int(item["depth"]))
                render_hash = str(item["render_sha256"])
                self.assertNotIn(render_hash, prompt_hashes[rep][key])
                prompt_hashes[rep][key].add(render_hash)
                self.assertNotIn(item["item_id"], item_ids[rep])
                item_ids[rep].add(str(item["item_id"]))
                count = int(item["model_token_count"])
                self.assertGreaterEqual(count, builder.MIN_APPROX_TOKENS)
                self.assertLessEqual(count, builder.MAX_APPROX_TOKENS)
                prompt = str(item["messages"][1]["content"])
                self.assertEqual(self.budgeter.count_eval(prompt), count)
                tokens[rep].append(count)
                proxies[rep].append(int(item["lexical_token_proxy_count"]))
                chars[rep].append(int(item["char_count"]))
            rows += 1
        self.assertEqual(rows, 3200 * len(builder.VARIANTS))
        for rep in builder.REPRESENTATIONS:
            self.assertEqual(len(item_ids[rep]), rows)
            for variant in builder.VARIANTS:
                for depth in range(1, 33):
                    self.assertEqual(
                        len(prompt_hashes[rep][(variant, depth)]),
                        100,
                        f"rendered prompt uniqueness failed: {rep}/{variant}/depth={depth}",
                    )
                self.assertEqual(
                    sum(len(prompt_hashes[rep][(variant, d)]) for d in range(1, 33)), 3200
                )
            stats = self.manifest["length_distributions"]["eval"][rep]
            self.assertEqual(builder._distribution(tokens[rep]), stats["model_chat_tokens"])
            self.assertEqual(builder._distribution(proxies[rep]), stats["lexical_proxy_tokens"])
            self.assertEqual(builder._distribution(chars[rep]), stats["characters"])

    def test_07_renderer_equal_information_on_audited_sample(self) -> None:
        # Exhaustive pairing is checked by semantic hashes above.  This sample also
        # checks that both concrete renderers actually expose every semantic atom.
        sample_indices = [0, 1, 47, 48, 399, 799, 1599, 2399, 3199]
        for index in sample_indices:
            record = self.heldout[index]
            prompts = builder.render_pair(record, self.budgeter)
            for prompt in prompts.values():
                for node in record["nodes"]:
                    self.assertIn(str(node["id"]), prompt)
                for edge in record["edges"]:
                    self.assertIn(str(edge["id"]), prompt)
                    self.assertIn(str(edge["src"]), prompt)
                    self.assertIn(str(edge["relation"]), prompt)
                    self.assertIn(str(edge["dst"]), prompt)
                self.assertIn(str(record["root_facts"][0]["node_id"]), prompt)
                self.assertIn(str(record["root_facts"][0]["value"]), prompt)
                self.assertIn(str(record["query"]["source"]), prompt)
                self.assertIn(str(record["query"]["target"]), prompt)
            self.assertEqual(
                self.budgeter.count_eval(prompts["typed_graph"]),
                self.budgeter.count_eval(prompts["linear_trace"]),
            )

    def test_08_manifest_and_sha256sums(self) -> None:
        counts = self.manifest["counts"]
        self.assertEqual(counts["semantic_train"], 480)
        self.assertEqual(counts["semantic_heldout_clean"], 3200)
        self.assertEqual(counts["semantic_eval_variants"], 19200)
        self.assertEqual(counts["eval_per_representation"], 19200)
        paired = self.manifest["paired_representation_contract"]
        self.assertEqual(paired["semantic_or_label_mismatches"], 0)
        self.assertEqual(paired["budget_mismatches"], 0)
        tokenizer_meta = paired["tokenizer"]
        self.assertEqual(tokenizer_meta["mode"], "exact_model_chat_tokens")
        self.assertEqual(
            hashlib.sha256(self.tokenizer_json.read_bytes()).hexdigest(),
            tokenizer_meta["tokenizer_sha256"],
        )
        self.assertEqual(
            hashlib.sha256(self.chat_template.read_bytes()).hexdigest(),
            tokenizer_meta["chat_template_sha256"],
        )
        self.assertEqual(
            self.manifest["uniqueness"]["construction_signatures_across_train_and_heldout"],
            3680,
        )

        checksum_lines = (ROOT_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        self.assertGreater(len(checksum_lines), 1)
        for line in checksum_lines:
            expected, relative = line.split("  ", 1)
            digest = hashlib.sha256((ROOT_DIR / relative).read_bytes()).hexdigest()
            self.assertEqual(digest, expected, relative)
        for metadata in self.manifest["files"]:
            path = ROOT_DIR / metadata["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), metadata["sha256"])


def main() -> None:
    global DATA_DIR, ROOT_DIR, TOKENIZER_JSON, CHAT_TEMPLATE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--tokenizer-json", type=Path, default=TOKENIZER_JSON)
    parser.add_argument("--chat-template", type=Path, default=CHAT_TEMPLATE)
    args, unittest_args = parser.parse_known_args()
    DATA_DIR = args.data_dir.resolve()
    ROOT_DIR = DATA_DIR.parent
    TOKENIZER_JSON = args.tokenizer_json.resolve() if args.tokenizer_json else None
    CHAT_TEMPLATE = args.chat_template.resolve() if args.chat_template else None
    unittest.main(argv=[__file__] + unittest_args, verbosity=2)


if __name__ == "__main__":
    main()

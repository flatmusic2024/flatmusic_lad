#!/usr/bin/env python3
"""Generate one immutable relation/assumption evaluation set.

Labels in this set are machine-authored rather than verifier-derived, so the
manifest records that provenance explicitly.  The important repair over the old
benchmark is that generation happens once and every evaluated model receives the
same item IDs and prompts.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


RELATIONS = ("supports", "challenges", "refutes", "depends_on")
DOMAINS = (
    "rural hospital staffing", "coastal flood adaptation", "school meal policy",
    "wildfire insurance", "desalination deployment", "battery recycling mandates",
    "antibiotic stewardship", "algorithmic credit scoring", "public transit pricing",
    "urban tree-canopy investment", "clinical trial recruitment", "precision agriculture",
    "digital identity systems", "elder-care robotics", "grid-scale energy storage",
    "fisheries quota management", "community college funding", "industrial heat decarbonization",
    "juvenile justice diversion", "satellite collision regulation",
)
LENSES = (
    "causal evidence and measurement validity",
    "equity and distributional effects",
    "cost-effectiveness and resource allocation",
    "safety, reliability, and failure modes",
    "governance, accountability, and public trust",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_json(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no complete JSON object")


def call_model(endpoint: str, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode()
    request = urllib.request.Request(endpoint, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def quotas(index: int) -> dict[str, int]:
    # Rotating 3/3/2/2 quotas yield exactly 250 examples per class over 100 docs.
    values = (3, 3, 2, 2)
    return {relation: values[(position - index) % 4] for position, relation in enumerate(RELATIONS)}


def prompt_for(topic: str, index: int) -> str:
    quota = quotas(index)
    return f"""Create a rigorous claim graph for the topic below.

TOPIC: {topic}

Return ONLY one compact JSON object with:
- "claims": exactly 10 objects {{"id": unique snake_case id, "text": one precise standalone claim}}.
- "relations": exactly 10 directed objects {{"src": claim id, "type": one of supports|challenges|refutes|depends_on, "tgt": a different claim id}}.
- Relation quota exactly: supports={quota['supports']}, challenges={quota['challenges']}, refutes={quota['refutes']}, depends_on={quota['depends_on']}.
- "assumption_questions": exactly 6 objects {{"claim_id": claim id, "candidates": exactly four distinct one-sentence assumptions}}. Candidate 0 must be the single most logically necessary unstated premise; candidates 1-3 must be plausible but clearly less necessary. Do not encode answer letters.

Avoid tautologies, lexical copies, vague relations, citations, markdown, and commentary. Every relation must be defensible from the two claim texts alone."""


def validate(document: dict[str, Any], index: int) -> dict[str, Any]:
    raw_claims = document.get("claims")
    raw_relations = document.get("relations")
    raw_assumptions = document.get("assumption_questions")
    if not isinstance(raw_claims, list) or len(raw_claims) != 10:
        raise ValueError("claims must contain exactly 10 objects")
    claims: dict[str, str] = {}
    for claim in raw_claims:
        claim_id = claim.get("id") if isinstance(claim, dict) else None
        text = claim.get("text") if isinstance(claim, dict) else None
        if not isinstance(claim_id, str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,80}", claim_id):
            raise ValueError(f"invalid claim id: {claim_id!r}")
        if claim_id in claims or not isinstance(text, str) or len(text.split()) < 6:
            raise ValueError("duplicate/short claim")
        claims[claim_id] = text.strip()

    if not isinstance(raw_relations, list) or len(raw_relations) != 10:
        raise ValueError("relations must contain exactly 10 objects")
    relations = []
    seen_edges = set()
    seen_pairs = set()
    for relation in raw_relations:
        src, kind, tgt = relation.get("src"), relation.get("type"), relation.get("tgt")
        if src not in claims or tgt not in claims or src == tgt or kind not in RELATIONS:
            raise ValueError("invalid relation endpoint/type")
        edge = (src, kind, tgt)
        pair = (src, tgt)
        if edge in seen_edges or pair in seen_pairs:
            raise ValueError("duplicate relation or ambiguous duplicate endpoint pair")
        seen_edges.add(edge)
        seen_pairs.add(pair)
        relations.append({"src": src, "type": kind, "tgt": tgt})
    if Counter(relation["type"] for relation in relations) != Counter(quotas(index)):
        raise ValueError("relation quota mismatch")

    if not isinstance(raw_assumptions, list) or len(raw_assumptions) != 6:
        raise ValueError("assumption_questions must contain exactly 6 objects")
    assumptions = []
    used_claims = set()
    for question in raw_assumptions:
        claim_id = question.get("claim_id")
        candidates = question.get("candidates")
        if claim_id not in claims or claim_id in used_claims:
            raise ValueError("invalid/duplicate assumption claim")
        if not isinstance(candidates, list) or len(candidates) != 4:
            raise ValueError("assumption candidate count")
        clean = [str(candidate).strip() for candidate in candidates]
        if len(set(clean)) != 4 or any(len(candidate.split()) < 5 for candidate in clean):
            raise ValueError("duplicate/short assumption candidate")
        used_claims.add(claim_id)
        assumptions.append({"claim_id": claim_id, "candidates": clean})

    return {"claims": claims, "relations": relations, "assumption_questions": assumptions}


def generate_one(endpoint: str, model: str, index: int, topic: str, retries: int) -> dict[str, Any]:
    prompt = prompt_for(topic, index)
    errors = []
    for attempt in range(retries):
        try:
            raw = call_model(endpoint, model, prompt, temperature=0.35 + 0.1 * attempt, max_tokens=3600)
            parsed = extract_json(raw)
            validated = validate(parsed, index)
            return {
                "doc_index": index,
                "topic": topic,
                "generation_prompt": prompt,
                "raw_response": raw,
                "validated": validated,
                "attempt": attempt + 1,
            }
        except Exception as error:  # keep all failures in the final error message
            errors.append(f"attempt {attempt + 1}: {error}")
            time.sleep(0.2)
    raise RuntimeError(f"failed {topic}: {'; '.join(errors)}")


def make_item_id(task: str, cluster_id: str, prompt: str) -> str:
    return f"{task[:3]}_{sha256_bytes((cluster_id + '\0' + prompt).encode())[:20]}"


def freeze(documents: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    items = []
    for document in documents:
        cluster_id = f"doc-{document['doc_index']:03d}"
        topic = document["topic"]
        graph = document["validated"]
        claims = graph["claims"]
        for relation in graph["relations"]:
            prompt = (
                f"[TOPIC]\n{topic}\n\n[CLAIM A]\n{claims[relation['src']]}\n\n"
                f"[CLAIM B]\n{claims[relation['tgt']]}\n\n"
                "[QUERY]\nWhat is the directed relation from A to B? Answer exactly one of: "
                "supports, challenges, refutes, depends_on."
            )
            items.append(
                {
                    "item_id": make_item_id("relation", cluster_id, prompt),
                    "cluster_id": cluster_id,
                    "topic": topic,
                    "task": "relation",
                    "prompt": prompt,
                    "gold": relation["type"],
                    "label_provenance": {"kind": "llm_authored", "generator_model": model},
                }
            )
        for offset, question in enumerate(graph["assumption_questions"]):
            rng = random.Random(910_000 + 101 * document["doc_index"] + offset)
            candidates = list(enumerate(question["candidates"]))
            rng.shuffle(candidates)
            letters = "ABCD"
            gold = letters[next(position for position, (original, _) in enumerate(candidates) if original == 0)]
            options = "\n".join(f"{letters[position]}. {text}" for position, (_, text) in enumerate(candidates))
            prompt = (
                f"[TOPIC]\n{topic}\n\n[CLAIM]\n{claims[question['claim_id']]}\n\n"
                f"[CANDIDATES]\n{options}\n\n"
                "[QUERY]\nWhich candidate is the single most logically necessary unstated assumption? "
                "Answer exactly one letter: A, B, C, or D."
            )
            items.append(
                {
                    "item_id": make_item_id("assumption", cluster_id, prompt),
                    "cluster_id": cluster_id,
                    "topic": topic,
                    "task": "assumption",
                    "prompt": prompt,
                    "gold": gold,
                    "label_provenance": {"kind": "llm_authored", "generator_model": model, "gold_source_index": 0},
                }
            )
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002/v1/chat/completions")
    parser.add_argument("--model", required=True, help="model identifier exposed by the endpoint")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = args.output_dir / "relassum_frozen_v3.json"
    if frozen_path.exists():
        raise SystemExit(f"refusing to regenerate immutable file: {frozen_path}")

    topics = [f"{domain} — {lens}" for domain in DOMAINS for lens in LENSES]
    with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(generate_one, args.endpoint, args.model, index, topic, args.retries) for index, topic in enumerate(topics)]
        documents = [job.result() for job in jobs]
    documents.sort(key=lambda value: value["doc_index"])
    items = freeze(documents, args.model)

    item_ids = [item["item_id"] for item in items]
    prompts = [item["prompt"] for item in items]
    if len(item_ids) != len(set(item_ids)) or len(prompts) != len(set(prompts)):
        raise RuntimeError("duplicate item id or prompt")
    relation_balance = Counter(item["gold"] for item in items if item["task"] == "relation")
    assumption_balance = Counter(item["gold"] for item in items if item["task"] == "assumption")
    if relation_balance != Counter({relation: 250 for relation in RELATIONS}):
        raise RuntimeError(f"relation imbalance: {relation_balance}")

    raw_path = args.output_dir / "relassum_generation_raw_v3.json"
    raw_path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = {
        "schema_version": "livegraph.relassum_frozen.v3",
        "generation": {
            "endpoint": args.endpoint,
            "model": args.model,
            "temperature": "0.35 plus 0.1 per retry",
            "documents": len(documents),
            "note": "Machine-authored labels; scoring is frozen but labels are not deterministic-verifier labels.",
        },
        "items": items,
    }
    frozen_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": "livegraph.freeze_manifest.v1",
        "frozen_file": frozen_path.name,
        "frozen_sha256": sha256_bytes(frozen_path.read_bytes()),
        "raw_file": raw_path.name,
        "raw_sha256": sha256_bytes(raw_path.read_bytes()),
        "n_items": len(items),
        "n_relation": sum(item["task"] == "relation" for item in items),
        "n_assumption": sum(item["task"] == "assumption" for item in items),
        "relation_balance": dict(sorted(relation_balance.items())),
        "assumption_balance": dict(sorted(assumption_balance.items())),
        "unique_item_ids": len(set(item_ids)),
        "unique_prompts": len(set(prompts)),
    }
    manifest_path = args.output_dir / "relassum_manifest_v3.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

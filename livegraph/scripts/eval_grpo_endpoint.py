#!/usr/bin/env python3
"""Stream a frozen GRPO graph evaluation through an OpenAI-compatible endpoint.

The output is append-only JSONL.  Every successful response is flushed and
fsynced before the next result is considered complete, so rerunning the same
command resumes only missing item IDs.  Input manifest hashes, semantic specs,
prompt hashes, and run identities are checked before requests and again while
loading resume records.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import datetime as dt
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from build_grpo_graph_v1 import canonical_json, prompt_hash, validate_row


RECORD_SCHEMA = "livegraph.grpo.endpoint-record.v1"
RUN_SCHEMA = "livegraph.grpo.endpoint-run.v1"
STRICT_ANSWER_RE = re.compile(r"^\s*(TRUE|FALSE)\s*$")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def strict_prediction(content: Any) -> tuple[str | None, bool]:
    if not isinstance(content, str):
        return None, False
    match = STRICT_ANSWER_RE.fullmatch(content)
    if match is None:
        return None, False
    return match.group(1).upper(), True


def load_frozen_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a complete frozen eval file and enforce its sibling manifest."""

    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"frozen evaluation input not found: {path}")
    manifest_path = path.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"frozen evaluation manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest.get("files", {}).get(path.name)
    if not isinstance(entry, dict):
        raise RuntimeError(f"{path.name} is absent from frozen manifest {manifest_path}")
    input_sha256 = sha256_file(path)
    if entry.get("sha256") != input_sha256:
        raise RuntimeError(
            f"frozen input hash mismatch: file={input_sha256}, manifest={entry.get('sha256')}"
        )

    rows: list[dict[str, Any]] = []
    item_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise RuntimeError(f"blank line in frozen input at {path}:{line_number}")
            row = json.loads(line)
            validate_row(row)
            if row["split"] not in {"eval_id", "eval_ood"}:
                raise RuntimeError(f"non-eval split at {path}:{line_number}: {row['split']!r}")
            if row["view"] not in {"graph", "ordered"}:
                raise RuntimeError(f"invalid eval view at {path}:{line_number}: {row['view']!r}")
            if row["item_id"] in item_ids:
                raise RuntimeError(f"duplicate item ID at {path}:{line_number}: {row['item_id']}")
            if row["prompt_hash"] in prompt_hashes:
                raise RuntimeError(f"duplicate prompt hash at {path}:{line_number}")
            item_ids.add(row["item_id"])
            prompt_hashes.add(row["prompt_hash"])
            rows.append(row)

    if entry.get("rows") != len(rows):
        raise RuntimeError(f"frozen row count mismatch: file={len(rows)}, manifest={entry.get('rows')}")
    splits = {str(row["split"]) for row in rows}
    views = {str(row["view"]) for row in rows}
    if len(splits) != 1 or len(views) != 1:
        raise RuntimeError(f"one frozen file must have one split/view, got split={splits}, view={views}")

    metadata = {
        "input": str(path),
        "input_sha256": input_sha256,
        "input_manifest": str(manifest_path),
        "input_manifest_sha256": sha256_file(manifest_path),
        "rows": len(rows),
        "split": next(iter(splits)),
        "view": next(iter(views)),
        "item_ids_sha256": sha256_bytes(
            canonical_json(sorted(str(row["item_id"]) for row in rows)).encode("utf-8")
        ),
    }
    return rows, metadata


def run_identity(
    input_metadata: Mapping[str, Any],
    endpoint: str,
    model: str,
    label: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    identity = {
        "schema": RUN_SCHEMA,
        "input_sha256": input_metadata["input_sha256"],
        "input_manifest_sha256": input_metadata["input_manifest_sha256"],
        "item_ids_sha256": input_metadata["item_ids_sha256"],
        "expected_rows": input_metadata["rows"],
        "split": input_metadata["split"],
        "view": input_metadata["view"],
        "endpoint": endpoint,
        "model": model,
        "label": label,
        "decoding": {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        },
    }
    result = {**identity, "identity_hash": sha256_bytes(canonical_json(identity).encode("utf-8"))}
    validate_run_identity(result)
    return result


def validate_run_identity(identity: Mapping[str, Any]) -> None:
    expected_fields = {
        "schema",
        "input_sha256",
        "input_manifest_sha256",
        "item_ids_sha256",
        "expected_rows",
        "split",
        "view",
        "endpoint",
        "model",
        "label",
        "decoding",
        "identity_hash",
    }
    if set(identity) != expected_fields:
        raise RuntimeError(
            f"run identity field mismatch: missing={sorted(expected_fields - set(identity))}, "
            f"extra={sorted(set(identity) - expected_fields)}"
        )
    if identity.get("schema") != RUN_SCHEMA:
        raise RuntimeError(f"run identity schema mismatch: {identity.get('schema')!r}")
    unhashed = {key: value for key, value in identity.items() if key != "identity_hash"}
    expected_hash = sha256_bytes(canonical_json(unhashed).encode("utf-8"))
    if identity.get("identity_hash") != expected_hash:
        raise RuntimeError("run identity hash is not self-consistent")
    decoding = identity.get("decoding")
    expected_decoding_fields = {
        "max_tokens",
        "temperature",
        "seed",
        "stream",
        "chat_template_kwargs",
    }
    if not isinstance(decoding, dict) or set(decoding) != expected_decoding_fields:
        raise RuntimeError("run identity decoding fields are invalid")
    if decoding.get("stream") is not False:
        raise RuntimeError("evaluation run identity must use non-streaming endpoint responses")
    if decoding.get("chat_template_kwargs") not in (
        {"enable_thinking": False},
        {"enable_thinking": True},
    ):
        raise RuntimeError("run identity has invalid chat-template settings")


def request_body(row: Mapping[str, Any], identity: Mapping[str, Any]) -> dict[str, Any]:
    decoding = identity["decoding"]
    return {
        "model": identity["model"],
        "messages": row["prompt"],
        "max_tokens": decoding["max_tokens"],
        "temperature": decoding["temperature"],
        "seed": decoding["seed"],
        "stream": False,
        "chat_template_kwargs": decoding["chat_template_kwargs"],
    }


def call_endpoint(
    endpoint: str,
    body: Mapping[str, Any],
    timeout: float,
    retries: int,
    retry_backoff: float,
    api_key: str | None,
) -> tuple[dict[str, Any], str, int, float, int]:
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_error: Exception | None = None

    for attempt in range(1, retries + 2):
        started = time.perf_counter()
        request = urllib.request.Request(endpoint, encoded, headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw_bytes = response.read()
                status = int(response.status)
            latency = time.perf_counter() - started
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            payload = json.loads(raw_text)
            if not isinstance(payload, dict):
                raise RuntimeError("endpoint response JSON is not an object")
            return payload, raw_text, status, latency, attempt
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_error = exc
            if attempt <= retries:
                time.sleep(retry_backoff * (2 ** (attempt - 1)))
                continue
            break
    raise RuntimeError(f"endpoint request failed after {retries + 1} attempts: {last_error}")


def response_content(payload: Mapping[str, Any]) -> Any:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("endpoint response lacks choices[0]")
    message = choices[0].get("message")
    if not isinstance(message, dict) or "content" not in message:
        raise RuntimeError("endpoint response lacks choices[0].message.content")
    return message["content"]


def evaluate_one(
    row_index: int,
    row: Mapping[str, Any],
    identity: Mapping[str, Any],
    timeout: float,
    retries: int,
    retry_backoff: float,
    api_key: str | None,
) -> dict[str, Any]:
    body = request_body(row, identity)
    payload, raw_text, status, latency, attempts = call_endpoint(
        str(identity["endpoint"]), body, timeout, retries, retry_backoff, api_key
    )
    content = response_content(payload)
    prediction, format_valid = strict_prediction(content)
    row_identity = {
        "run_identity_hash": identity["identity_hash"],
        "item_id": row["item_id"],
        "spec_hash": row["spec_hash"],
        "prompt_hash": row["prompt_hash"],
    }
    return {
        "schema": RECORD_SCHEMA,
        "record_identity_hash": sha256_bytes(canonical_json(row_identity).encode("utf-8")),
        **row_identity,
        "row_index": row_index,
        "label": identity["label"],
        "model": identity["model"],
        "endpoint": identity["endpoint"],
        "split": row["split"],
        "view": row["view"],
        "hop": row["hop"],
        "gold": row["gold"],
        "request": body,
        "http_status": status,
        "attempts": attempts,
        "latency_seconds": latency,
        "raw_response_text": raw_text,
        "raw_response": payload,
        "usage": payload.get("usage") if isinstance(payload.get("usage"), dict) else None,
        "content": content,
        "prediction": prediction,
        "format_valid": format_valid,
        "correct": bool(format_valid and prediction == row["gold"]),
        "completed_at_utc": utc_now(),
    }


def validate_record(
    record: Mapping[str, Any],
    row_by_id: Mapping[str, Mapping[str, Any]],
    identity: Mapping[str, Any],
) -> None:
    if record.get("schema") != RECORD_SCHEMA:
        raise RuntimeError(f"resume record schema mismatch: {record.get('schema')!r}")
    if record.get("run_identity_hash") != identity["identity_hash"]:
        raise RuntimeError("resume output was produced by a different run identity")
    item_id = record.get("item_id")
    if not isinstance(item_id, str):
        raise RuntimeError(f"resume record has a non-string item ID: {item_id!r}")
    if item_id not in row_by_id:
        raise RuntimeError(f"resume output contains unknown item ID: {item_id!r}")
    row = row_by_id[item_id]
    for key in ("spec_hash", "prompt_hash", "split", "view", "hop", "gold"):
        if record.get(key) != row.get(key):
            raise RuntimeError(f"resume identity mismatch for {item_id}: field={key}")
    row_identity = {
        "run_identity_hash": identity["identity_hash"],
        "item_id": row["item_id"],
        "spec_hash": row["spec_hash"],
        "prompt_hash": row["prompt_hash"],
    }
    expected_record_hash = sha256_bytes(canonical_json(row_identity).encode("utf-8"))
    if record.get("record_identity_hash") != expected_record_hash:
        raise RuntimeError(f"resume record hash mismatch for {item_id}")

    for key in ("label", "model", "endpoint"):
        if record.get(key) != identity.get(key):
            raise RuntimeError(f"resume run metadata mismatch for {item_id}: field={key}")
    expected_request = request_body(row, identity)
    if record.get("request") != expected_request:
        raise RuntimeError(f"resume request mismatch for {item_id}")
    raw_text = record.get("raw_response_text")
    raw_payload = record.get("raw_response")
    if not isinstance(raw_text, str) or not isinstance(raw_payload, dict):
        raise RuntimeError(f"resume response payload has invalid types for {item_id}")
    try:
        parsed_raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"resume raw response text is invalid JSON for {item_id}") from exc
    if parsed_raw != raw_payload:
        raise RuntimeError(f"resume raw response text/object mismatch for {item_id}")
    try:
        raw_content = response_content(raw_payload)
    except RuntimeError as exc:
        raise RuntimeError(f"resume response shape mismatch for {item_id}: {exc}") from exc
    if raw_content != record.get("content"):
        raise RuntimeError(f"resume response/content mismatch for {item_id}")
    raw_usage = raw_payload.get("usage") if isinstance(raw_payload.get("usage"), dict) else None
    if record.get("usage") != raw_usage:
        raise RuntimeError(f"resume response/usage mismatch for {item_id}")
    status = record.get("http_status")
    attempts = record.get("attempts")
    latency = record.get("latency_seconds")
    if not isinstance(status, int) or isinstance(status, bool) or not 200 <= status < 300:
        raise RuntimeError(f"resume HTTP status is invalid for {item_id}: {status!r}")
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise RuntimeError(f"resume attempt count is invalid for {item_id}: {attempts!r}")
    if (
        not isinstance(latency, (int, float))
        or isinstance(latency, bool)
        or not math.isfinite(float(latency))
        or float(latency) < 0.0
    ):
        raise RuntimeError(f"resume latency is invalid for {item_id}: {latency!r}")
    prediction, format_valid = strict_prediction(record.get("content"))
    if not isinstance(record.get("format_valid"), bool):
        raise RuntimeError(f"resume format-valid flag has invalid type for {item_id}")
    if prediction != record.get("prediction") or format_valid != record.get("format_valid"):
        raise RuntimeError(f"resume strict parser mismatch for {item_id}")
    if not isinstance(record.get("correct"), bool):
        raise RuntimeError(f"resume correctness flag has invalid type for {item_id}")
    if bool(format_valid and prediction == row["gold"]) != record.get("correct"):
        raise RuntimeError(f"resume correctness mismatch for {item_id}")


def load_resume_records(
    output: Path,
    row_by_id: Mapping[str, Mapping[str, Any]],
    identity: Mapping[str, Any],
    repair_partial_tail: bool,
) -> dict[str, dict[str, Any]]:
    """Read, gate, and optionally remove only an incomplete final JSONL line."""

    if not output.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    size = output.stat().st_size
    with output.open("r+b") as handle:
        line_number = 0
        while True:
            start = handle.tell()
            raw_line = handle.readline()
            if not raw_line:
                break
            line_number += 1
            at_eof = handle.tell() == size
            try:
                record = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if at_eof and repair_partial_tail:
                    handle.truncate(start)
                    break
                raise RuntimeError(f"corrupt resume JSONL at {output}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise RuntimeError(f"non-object resume record at {output}:{line_number}")
            validate_record(record, row_by_id, identity)
            item_id = str(record["item_id"])
            if item_id in records:
                raise RuntimeError(f"duplicate resume record for item {item_id}")
            records[item_id] = record
            if at_eof and not raw_line.endswith(b"\n"):
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
    return records


def append_record(handle, record: Mapping[str, Any]) -> None:  # noqa: ANN001
    handle.write((canonical_json(record) + "\n").encode("utf-8"))
    handle.flush()
    os.fsync(handle.fileno())


def aggregate_usage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    records_with_usage = 0
    for record in records:
        usage = record.get("usage")
        if not isinstance(usage, dict):
            continue
        records_with_usage += 1
        for key, value in usage.items():
            if isinstance(value, int) and not isinstance(value, bool):
                totals[str(key)] += value
    return {"records_with_usage": records_with_usage, "totals": dict(sorted(totals.items()))}


def manifest_path_for(output: Path) -> Path:
    return Path(str(output) + ".manifest.json")


def write_run_manifest(
    path: Path,
    status: str,
    identity: Mapping[str, Any],
    input_metadata: Mapping[str, Any],
    output: Path,
    records: Sequence[Mapping[str, Any]],
    failures: Sequence[Mapping[str, Any]],
) -> None:
    value = {
        "schema": RUN_SCHEMA,
        "status": status,
        "updated_at_utc": utc_now(),
        "identity": identity,
        "input": input_metadata,
        "output": str(output),
        "output_sha256": sha256_file(output) if output.is_file() else None,
        "completed_records": len(records),
        "expected_records": input_metadata["rows"],
        "correct_records": sum(bool(record.get("correct")) for record in records),
        "format_valid_records": sum(bool(record.get("format_valid")) for record in records),
        "usage": aggregate_usage(records),
        "failures": list(failures),
    }
    atomic_json(path, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8010/v1/chat/completions")
    parser.add_argument("--model", required=True, help="served base name or LoRA adapter alias")
    parser.add_argument("--label", required=True, help="stable analysis label, e.g. pre or post")
    parser.add_argument("--expected-split", choices=("eval_id", "eval_ood"))
    parser.add_argument("--expected-view", choices=("graph", "ordered"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="set vLLM chat_template_kwargs.enable_thinking (default: false)",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-backoff", type=float, default=1.0)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument(
        "--repair-partial-tail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="truncate only an invalid final JSONL fragment during resume",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.max_tokens < 1 or args.retries < 0:
        raise ValueError("workers/max-tokens must be positive and retries non-negative")
    if not args.endpoint.startswith(("http://", "https://")):
        raise ValueError("endpoint must be an HTTP(S) URL")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.label):
        raise ValueError("label may contain only letters, digits, underscore, dot, and hyphen")

    rows, input_metadata = load_frozen_rows(args.input)
    if args.expected_split and input_metadata["split"] != args.expected_split:
        raise RuntimeError(
            f"expected split {args.expected_split}, frozen input is {input_metadata['split']}"
        )
    if args.expected_view and input_metadata["view"] != args.expected_view:
        raise RuntimeError(f"expected view {args.expected_view}, frozen input is {input_metadata['view']}")

    identity = run_identity(
        input_metadata,
        args.endpoint,
        args.model,
        args.label,
        args.max_tokens,
        args.temperature,
        args.seed,
        args.enable_thinking,
    )
    row_by_id = {str(row["item_id"]): row for row in rows}
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = manifest_path_for(args.output)
    if sidecar.is_file():
        existing_manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        existing_identity = existing_manifest.get("identity", {})
        if not isinstance(existing_identity, dict):
            raise RuntimeError("output sidecar has no valid run identity")
        validate_run_identity(existing_identity)
        if existing_identity != identity:
            raise RuntimeError("output sidecar belongs to a different input/model/decoding identity")

    completed = load_resume_records(args.output, row_by_id, identity, args.repair_partial_tail)
    missing = [(index, row) for index, row in enumerate(rows) if row["item_id"] not in completed]
    initial_records = list(completed.values())
    write_run_manifest(sidecar, "running", identity, input_metadata, args.output, initial_records, [])
    print(
        f"frozen={input_metadata['split']}/{input_metadata['view']} rows={len(rows)} "
        f"resumed={len(completed)} missing={len(missing)} identity={identity['identity_hash'][:16]}"
    )

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    failures: list[dict[str, Any]] = []
    if missing:
        with args.output.open("ab") as output_handle, futures.ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            future_map = {
                executor.submit(
                    evaluate_one,
                    index,
                    row,
                    identity,
                    args.timeout,
                    args.retries,
                    args.retry_backoff,
                    api_key,
                ): (index, row)
                for index, row in missing
            }
            for future in futures.as_completed(future_map):
                index, row = future_map[future]
                try:
                    record = future.result()
                except Exception as exc:  # preserve other successes for resume
                    failures.append(
                        {"row_index": index, "item_id": row["item_id"], "error": f"{type(exc).__name__}: {exc}"}
                    )
                    continue
                validate_record(record, row_by_id, identity)
                append_record(output_handle, record)
                completed[str(row["item_id"])] = record
                if len(completed) % 25 == 0 or len(completed) == len(rows):
                    print(f"completed {len(completed)}/{len(rows)}")

    records = list(completed.values())
    status = "complete" if len(records) == len(rows) and not failures else "partial_failed"
    write_run_manifest(sidecar, status, identity, input_metadata, args.output, records, failures)
    if status != "complete":
        raise RuntimeError(
            f"evaluation incomplete: completed={len(records)}/{len(rows)}, failures={len(failures)}; rerun to resume"
        )
    print(
        canonical_json(
            {
                "status": status,
                "records": len(records),
                "accuracy": sum(bool(record["correct"]) for record in records) / len(records),
                "format_rate": sum(bool(record["format_valid"]) for record in records) / len(records),
                "output": str(args.output),
                "manifest": str(sidecar),
            }
        )
    )


if __name__ == "__main__":
    main()

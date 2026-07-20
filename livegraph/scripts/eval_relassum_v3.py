#!/usr/bin/env python3
"""Concurrent/resumable OpenAI-compatible runner for frozen RelAssum v3."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from eval_benchmark_v3 import repair_partial_final_line
from relassum_eval_common import (
    EVAL_MANIFEST_SCHEMA,
    PREDICTION_SCHEMA,
    RelAssumDataset,
    RelAssumItem,
    atomic_json_write,
    canonical_json,
    file_sha256,
    ingest_results,
    load_dataset,
    seal_evaluation_manifest,
    sha256_json,
    single_run_metadata,
    strict_task_label,
    validate_evaluation_manifest,
)


@dataclass(frozen=True)
class RequestResult:
    status: str
    raw_prediction: Any
    raw_response_choice: Any
    raw_response_message: Any
    reasoning_content: Any
    finish_reason: Any
    stop_reason: Any
    response_id: Any
    response_model: Any
    usage: Any
    attempts: int
    latency_seconds: float
    error_type: str | None = None
    error_message: str | None = None


def _request_once(
    endpoint: str,
    headers: Mapping[str, str],
    body: Mapping[str, Any],
    timeout: float,
) -> Mapping[str, Any]:
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(endpoint, data=encoded, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    if not isinstance(payload, Mapping):
        raise ValueError("endpoint response is not an object")
    return payload


def request_item(
    item: RelAssumItem,
    *,
    endpoint: str,
    headers: Mapping[str, str],
    request_template: Mapping[str, Any],
    timeout: float,
    retries: int,
    retry_backoff: float,
) -> RequestResult:
    # The frozen prompt is sent byte-for-byte as the sole user content.  No
    # system prefix or task-dependent wrapper is introduced here.
    body = dict(request_template)
    body["messages"] = [{"role": "user", "content": item.prompt}]
    started = time.monotonic()
    last_error: BaseException | None = None
    for attempt in range(1, retries + 2):
        try:
            payload = _request_once(endpoint, headers, body, timeout)
            choices = payload.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                raise ValueError("endpoint response has no choices[0]")
            choice = choices[0]
            message = choice.get("message")
            if not isinstance(message, Mapping):
                raise ValueError("endpoint response has no choices[0].message")
            return RequestResult(
                status="ok",
                raw_prediction=message.get("content"),
                raw_response_choice=choice,
                raw_response_message=message,
                reasoning_content=message.get("reasoning_content"),
                finish_reason=choice.get("finish_reason"),
                stop_reason=choice.get("stop_reason"),
                response_id=payload.get("id"),
                response_model=payload.get("model"),
                usage=payload.get("usage"),
                attempts=attempt,
                latency_seconds=time.monotonic() - started,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc
        if attempt <= retries:
            time.sleep(min(30.0, retry_backoff * (2 ** (attempt - 1))))
    assert last_error is not None
    return RequestResult(
        status="error",
        raw_prediction=None,
        raw_response_choice=None,
        raw_response_message=None,
        reasoning_content=None,
        finish_reason=None,
        stop_reason=None,
        response_id=None,
        response_model=None,
        usage=None,
        attempts=retries + 1,
        latency_seconds=time.monotonic() - started,
        error_type=type(last_error).__name__,
        error_message=str(last_error).replace("\x00", "")[:2000],
    )


def _model_identity(args: argparse.Namespace) -> Dict[str, Any]:
    if args.model_hash:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", args.model_hash):
            raise ValueError("--model-hash must be exactly 64 hexadecimal characters")
        return {
            "served_name": args.model,
            "identity_sha256": args.model_hash.lower(),
            "identity_kind": "user_provided_checkpoint_sha256",
            "manifest_path": None,
        }
    if args.model_manifest:
        return {
            "served_name": args.model,
            "identity_sha256": file_sha256(args.model_manifest),
            "identity_kind": "model_manifest_file_sha256",
            "manifest_path": str(args.model_manifest.resolve()),
        }
    return {
        "served_name": args.model,
        "identity_sha256": sha256_json({"served_model_identifier": args.model}),
        "identity_kind": "served_model_identifier_sha256_not_weights",
        "manifest_path": None,
    }


def _freeze_manifest_path(args: argparse.Namespace) -> Path | None:
    if args.skip_freeze_manifest:
        return None
    if args.freeze_manifest is not None:
        return args.freeze_manifest
    candidate = args.input.with_name("relassum_manifest_v3.json")
    return candidate if candidate.exists() else None


def build_launch_manifest(
    dataset: RelAssumDataset,
    args: argparse.Namespace,
    model_identity: Mapping[str, Any],
    generation_settings: Mapping[str, Any],
    settings_sha256: str,
) -> Dict[str, Any]:
    run_id = sha256_json(
        {
            "schema_version": PREDICTION_SCHEMA,
            "run_name": args.run_name,
            "dataset_sha256": dataset.file_sha256,
            "item_identity_set_sha256": dataset.item_identity_set_sha256,
            "model_identity_sha256": model_identity["identity_sha256"],
            "settings_sha256": settings_sha256,
        }
    )
    unsigned = {
        "schema_version": EVAL_MANIFEST_SCHEMA,
        "run_id": run_id,
        "run_name": args.run_name,
        "dataset": {
            "path": str(dataset.path.resolve()),
            "schema_version": dataset.schema_version,
            "file_sha256": dataset.file_sha256,
            "file_bytes": dataset.file_bytes,
            "generation_sha256": dataset.generation_sha256,
            "item_count": len(dataset.items),
            "item_identity_set_sha256": dataset.item_identity_set_sha256,
            "cluster_count": dataset.cluster_count,
            "task_counts": dict(dataset.task_counts),
            "freeze_manifest_path": str(dataset.freeze_manifest_path.resolve())
            if dataset.freeze_manifest_path
            else None,
            "freeze_manifest_sha256": dataset.freeze_manifest_sha256,
        },
        "model": dict(model_identity),
        "generation_settings": dict(generation_settings),
        "settings_sha256": settings_sha256,
    }
    return seal_evaluation_manifest(unsigned)


def ensure_launch_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if not isinstance(existing, Mapping):
            raise ValueError(f"{path}: manifest must be an object")
        validate_evaluation_manifest(existing, str(path))
        if canonical_json(existing) != canonical_json(manifest):
            raise ValueError(f"{path}: existing launch manifest differs from requested run")
        return
    atomic_json_write(path, manifest)


def result_record(
    item: RelAssumItem,
    result: RequestResult,
    *,
    manifest: Mapping[str, Any],
) -> Dict[str, Any]:
    parsed = strict_task_label(item.task, result.raw_prediction) if result.status == "ok" else None
    record: Dict[str, Any] = {
        "schema_version": PREDICTION_SCHEMA,
        "run_id": manifest["run_id"],
        "run_name": manifest["run_name"],
        "model": manifest["model"]["served_name"],
        "dataset_sha256": manifest["dataset"]["file_sha256"],
        "dataset_item_count": manifest["dataset"]["item_count"],
        "item_identity_set_sha256": manifest["dataset"]["item_identity_set_sha256"],
        "model_identity_sha256": manifest["model"]["identity_sha256"],
        "settings_sha256": manifest["settings_sha256"],
        "evaluation_manifest_sha256": manifest["manifest_sha256"],
        **item.identity_fields(),
        "status": result.status,
        "raw_prediction": result.raw_prediction,
        "parsed_prediction": parsed,
        "correct": parsed == item.gold,
        "raw_response_choice": result.raw_response_choice,
        "raw_response_message": result.raw_response_message,
        "reasoning_content": result.reasoning_content,
        "finish_reason": result.finish_reason,
        "stop_reason": result.stop_reason,
        "response_id": result.response_id,
        "response_model": result.response_model,
        "usage": result.usage,
        "attempts": result.attempts,
        "latency_seconds": round(result.latency_seconds, 6),
    }
    if result.status == "error":
        record["error"] = {"type": result.error_type, "message": result.error_message}
    return record


def _request_extra(value: str) -> Dict[str, Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("--request-extra-json must decode to an object")
    reserved = {"model", "messages", "max_tokens", "temperature", "seed", "chat_template_kwargs"}
    conflict = sorted(reserved.intersection(parsed))
    if conflict:
        raise ValueError("--request-extra-json overrides reserved fields: " + ", ".join(conflict))
    return parsed


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.workers <= 0 or args.max_pending < args.workers:
        raise ValueError("workers must be positive and max-pending must be at least workers")
    if args.max_tokens <= 0 or args.retries < 0:
        raise ValueError("max-tokens must be positive and retries cannot be negative")
    freeze_path = _freeze_manifest_path(args)
    dataset = load_dataset(args.input, freeze_path)
    model_identity = _model_identity(args)
    chat_kwargs = json.loads(args.chat_template_kwargs_json)
    if not isinstance(chat_kwargs, dict):
        raise ValueError("--chat-template-kwargs-json must decode to an object")
    chat_kwargs["enable_thinking"] = args.enable_thinking
    extra = _request_extra(args.request_extra_json)
    generation_settings = {
        "endpoint": args.endpoint,
        "request": {
            "model": args.model,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "seed": None if args.omit_seed else args.seed,
            "chat_template_kwargs": chat_kwargs,
            "extra": extra,
            "messages_contract": "one user message whose content is the exact frozen prompt",
        },
    }
    settings_hash = sha256_json(generation_settings)
    manifest = build_launch_manifest(
        dataset, args, model_identity, generation_settings, settings_hash
    )
    manifest_path = args.manifest_output or Path(str(args.output) + ".manifest.json")
    ensure_launch_manifest(manifest_path, manifest)

    request_template: Dict[str, Any] = {
        **extra,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": chat_kwargs,
    }
    if not args.omit_seed:
        request_template["seed"] = args.seed
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(args.api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"{args.output} exists; use --resume or a new output")
    repaired = repair_partial_final_line(args.output) if args.resume else None
    if repaired:
        print(f"resume repair: {repaired}", file=sys.stderr)

    submitted = skipped = succeeded = failed = attempts = 0
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="relassum-resume-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "resume.sqlite3")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        if args.output.exists() and args.output.stat().st_size:
            ingest_results(connection, "prior", [args.output])
            prior_meta = single_run_metadata(connection, "prior")
            expected_meta = {
                "run_id": manifest["run_id"],
                "run_name": manifest["run_name"],
                "model": manifest["model"]["served_name"],
                "dataset_sha256": manifest["dataset"]["file_sha256"],
                "dataset_item_count": manifest["dataset"]["item_count"],
                "item_identity_set_sha256": manifest["dataset"][
                    "item_identity_set_sha256"
                ],
                "model_identity_sha256": manifest["model"]["identity_sha256"],
                "settings_sha256": manifest["settings_sha256"],
                "evaluation_manifest_sha256": manifest["manifest_sha256"],
            }
            mismatches = [
                key for key, value in expected_meta.items() if prior_meta.get(key) != value
            ]
            if mismatches:
                raise ValueError(
                    "resume output metadata differs from the requested launch manifest: "
                    + ", ".join(mismatches)
                )
        else:
            connection.execute(
                """
                CREATE TABLE prior (
                    run_id TEXT NOT NULL, item_id TEXT NOT NULL, item_sha256 TEXT NOT NULL,
                    prompt_sha256 TEXT NOT NULL, status TEXT NOT NULL,
                    PRIMARY KEY(run_id,item_id)
                )
                """
            )

        item_iterator = iter(dataset.items)
        exhausted = False
        pending: Dict[futures.Future[RequestResult], RelAssumItem] = {}
        records_since_sync = 0
        with args.output.open("a", encoding="utf-8", buffering=1) as output_handle:
            with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                while not exhausted or pending:
                    while not exhausted and len(pending) < args.max_pending:
                        if args.max_items is not None and submitted + skipped >= args.max_items:
                            exhausted = True
                            break
                        try:
                            item = next(item_iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        prior = connection.execute(
                            "SELECT item_sha256,prompt_sha256,status FROM prior "
                            "WHERE run_id=? AND item_id=?",
                            (manifest["run_id"], item.item_id),
                        ).fetchone()
                        if prior is not None and (prior[0], prior[1]) != (
                            item.item_sha256,
                            item.prompt_sha256,
                        ):
                            raise ValueError(f"resume item/prompt identity mismatch for {item.item_id}")
                        if prior is not None and prior[2] == "ok":
                            skipped += 1
                            continue
                        future = executor.submit(
                            request_item,
                            item,
                            endpoint=args.endpoint,
                            headers=headers,
                            request_template=request_template,
                            timeout=args.timeout,
                            retries=args.retries,
                            retry_backoff=args.retry_backoff,
                        )
                        pending[future] = item
                        submitted += 1
                    if not pending:
                        continue
                    done, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                    for future in done:
                        item = pending.pop(future)
                        try:
                            response = future.result()
                        except Exception as exc:
                            response = RequestResult(
                                status="error",
                                raw_prediction=None,
                                raw_response_choice=None,
                                raw_response_message=None,
                                reasoning_content=None,
                                finish_reason=None,
                                stop_reason=None,
                                response_id=None,
                                response_model=None,
                                usage=None,
                                attempts=1,
                                latency_seconds=0.0,
                                error_type=type(exc).__name__,
                                error_message=str(exc)[:2000],
                            )
                        output_handle.write(canonical_json(result_record(item, response, manifest=manifest)) + "\n")
                        attempts += response.attempts
                        succeeded += int(response.status == "ok")
                        failed += int(response.status != "ok")
                        records_since_sync += 1
                        if records_since_sync >= args.fsync_every:
                            output_handle.flush()
                            os.fsync(output_handle.fileno())
                            records_since_sync = 0
                        completed = succeeded + failed
                        if args.progress_every and completed % args.progress_every == 0:
                            elapsed = max(time.monotonic() - started, 1e-9)
                            print(
                                f"completed={completed} ok={succeeded} error={failed} "
                                f"skipped={skipped} rate={completed / elapsed:.2f}/s",
                                file=sys.stderr,
                                flush=True,
                            )
            output_handle.flush()
            os.fsync(output_handle.fileno())
        connection.close()
    elapsed = time.monotonic() - started
    return {
        "run_id": manifest["run_id"],
        "run_name": args.run_name,
        "dataset_sha256": dataset.file_sha256,
        "model_identity_sha256": model_identity["identity_sha256"],
        "settings_sha256": settings_hash,
        "evaluation_manifest": str(manifest_path),
        "output": str(args.output),
        "submitted": submitted,
        "skipped_successes": skipped,
        "succeeded": succeeded,
        "failed": failed,
        "http_attempts": attempts,
        "elapsed_seconds": round(elapsed, 3),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--skip-freeze-manifest", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8004/v1/chat/completions")
    parser.add_argument("--model", required=True)
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--model-hash")
    identity.add_argument("--model-manifest", type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-pending", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--omit-seed", action="store_true")
    parser.add_argument(
        "--enable-thinking", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--chat-template-kwargs-json", default="{}")
    parser.add_argument("--request-extra-json", default="{}")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-backoff", type=float, default=1.0)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--fsync-every", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args(argv)
    if args.freeze_manifest and args.skip_freeze_manifest:
        parser.error("--freeze-manifest and --skip-freeze-manifest are mutually exclusive")
    if args.fsync_every <= 0:
        parser.error("--fsync-every must be positive")
    if args.max_items is not None and args.max_items <= 0:
        parser.error("--max-items must be positive")
    return args


def main() -> None:
    report = run(parse_args())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

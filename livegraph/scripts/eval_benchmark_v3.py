#!/usr/bin/env python3
"""Concurrent, resumable OpenAI-compatible evaluator for LiveGraph v3 JSONL.

This runner never loads the benchmark into memory.  It keeps only a bounded
number of HTTP requests in flight and appends one auditable JSON object per
attempt.  On restart, successful item IDs are indexed from the existing output;
errors are retried and later successes supersede them during analysis.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Sequence, Tuple

from livegraph_eval_common import (
    PREDICTION_SCHEMA,
    SourceItem,
    canonical_json,
    ingest_result_files,
    iter_jsonl,
    sha256_json,
    single_run_metadata,
    source_item,
    strict_label,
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


def repair_partial_final_line(path: Path) -> str | None:
    """Repair only a crash-truncated final line before appending on resume."""

    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("rb+") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return None
        end = handle.tell()
        position = end - 1
        start = 0
        block_size = 64 * 1024
        while position > 0:
            read_size = min(block_size, position)
            position -= read_size
            handle.seek(position)
            block = handle.read(read_size)
            newline = block.rfind(b"\n")
            if newline >= 0:
                start = position + newline + 1
                break
        handle.seek(start)
        tail = handle.read()
        try:
            value = json.loads(tail.decode("utf-8"))
            complete = isinstance(value, dict)
        except (UnicodeDecodeError, json.JSONDecodeError):
            complete = False
        if complete:
            handle.seek(0, os.SEEK_END)
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
            return "added a newline after one complete final record"
        handle.truncate(start)
        handle.flush()
        os.fsync(handle.fileno())
        return f"discarded one crash-truncated final record ({len(tail)} bytes)"


def _error_text(error: BaseException) -> str:
    message = str(error).replace("\x00", "")
    return message[:2000]


def _request_once(
    *,
    endpoint: str,
    headers: Mapping[str, str],
    body: Mapping[str, Any],
    timeout_seconds: float,
) -> Mapping[str, Any]:
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(endpoint, data=encoded, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        payload = json.loads(response.read())
    if not isinstance(payload, Mapping):
        raise ValueError("endpoint response is not a JSON object")
    return payload


def _first_choice(payload: Mapping[str, Any]) -> Tuple[Any, Any, Any, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("endpoint response has no choices[0]")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise ValueError("endpoint response has no choices[0].message")
    return choice, message, message.get("content"), choice.get("finish_reason")


def request_item(
    item: SourceItem,
    *,
    endpoint: str,
    headers: Mapping[str, str],
    request_template: Mapping[str, Any],
    timeout_seconds: float,
    retries: int,
    retry_backoff_seconds: float,
) -> RequestResult:
    body = dict(request_template)
    body["messages"] = list(item.messages)
    started = time.monotonic()
    last_error: BaseException | None = None
    for attempt in range(1, retries + 2):
        try:
            payload = _request_once(
                endpoint=endpoint,
                headers=headers,
                body=body,
                timeout_seconds=timeout_seconds,
            )
            choice, message, content, finish_reason = _first_choice(payload)
            return RequestResult(
                status="ok",
                raw_prediction=content,
                raw_response_choice=choice,
                raw_response_message=message,
                reasoning_content=message.get("reasoning_content"),
                finish_reason=finish_reason,
                stop_reason=choice.get("stop_reason"),
                response_id=payload.get("id"),
                response_model=payload.get("model"),
                usage=payload.get("usage"),
                attempts=attempt,
                latency_seconds=time.monotonic() - started,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
        except Exception as exc:  # Preserve an error row for unexpected client failures.
            last_error = exc
        if attempt <= retries:
            time.sleep(min(30.0, retry_backoff_seconds * (2 ** (attempt - 1))))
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
        error_message=_error_text(last_error),
    )


def build_result_record(
    item: SourceItem,
    result: RequestResult,
    *,
    run_id: str,
    run_name: str,
    model: str,
    endpoint: str,
    request_config_sha256: str,
) -> Dict[str, Any]:
    parsed = strict_label(result.raw_prediction) if result.status == "ok" else None
    record: Dict[str, Any] = {
        "schema_version": PREDICTION_SCHEMA,
        "run_id": run_id,
        "run_name": run_name,
        "model": model,
        "endpoint": endpoint,
        "request_config_sha256": request_config_sha256,
        **item.identity_fields(),
        "status": result.status,
        "raw_prediction": result.raw_prediction,
        "parsed_prediction": parsed,
        "correct": parsed == item.label,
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
        record["error"] = {
            "type": result.error_type,
            "message": result.error_message,
        }
    return record


def _iter_source(path: Path) -> Iterator[SourceItem]:
    for line_number, row in iter_jsonl(path):
        yield source_item(row, f"{path}:{line_number}")


def _validate_extra_request(extra: Any) -> Dict[str, Any]:
    if not isinstance(extra, dict):
        raise ValueError("--request-extra-json must decode to a JSON object")
    reserved = {"model", "messages", "max_tokens", "temperature", "seed", "chat_template_kwargs"}
    overlap = sorted(reserved.intersection(extra))
    if overlap:
        raise ValueError(
            "--request-extra-json cannot override deterministic fields: " + ", ".join(overlap)
        )
    return extra


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.workers <= 0 or args.max_pending <= 0:
        raise ValueError("--workers and --max-pending must be positive")
    if args.max_pending < args.workers:
        raise ValueError("--max-pending must be at least --workers")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be positive")
    if args.retries < 0:
        raise ValueError("--retries cannot be negative")
    if not args.input.exists():
        raise FileNotFoundError(args.input)

    chat_template_kwargs = json.loads(args.chat_template_kwargs_json)
    if not isinstance(chat_template_kwargs, dict):
        raise ValueError("--chat-template-kwargs-json must decode to a JSON object")
    chat_template_kwargs["enable_thinking"] = args.enable_thinking
    extra_request = _validate_extra_request(json.loads(args.request_extra_json))
    request_config = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "seed": None if args.omit_seed else args.seed,
        "chat_template_kwargs": chat_template_kwargs,
        "request_extra": extra_request,
    }
    request_config_sha256 = sha256_json(request_config)
    run_id = sha256_json(
        {
            "schema_version": PREDICTION_SCHEMA,
            "run_name": args.run_name,
            "model": args.model,
            "request_config_sha256": request_config_sha256,
        }
    )
    request_template: Dict[str, Any] = {
        **extra_request,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": chat_template_kwargs,
    }
    if not args.omit_seed:
        request_template["seed"] = args.seed

    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(args.api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.resume:
        raise FileExistsError(
            f"{args.output} already exists; use --resume or choose a fresh output path"
        )
    repair_message = repair_partial_final_line(args.output) if args.resume else None
    if repair_message:
        print(f"resume repair: {repair_message}", file=sys.stderr)

    submitted = 0
    skipped = 0
    succeeded = 0
    failed = 0
    total_attempts = 0
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="livegraph-eval-index-") as temp_dir:
        index_path = Path(temp_dir) / "resume.sqlite3"
        connection = sqlite3.connect(index_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE TABLE seen_input (item_id TEXT PRIMARY KEY, item_sha256 TEXT NOT NULL)"
        )
        if args.output.exists() and args.output.stat().st_size:
            ingest_result_files(connection, "prior", [args.output])
            prior_meta = single_run_metadata(connection, "prior")
            if prior_meta["run_id"] != run_id:
                raise ValueError(
                    f"resume output belongs to run {prior_meta['run_name']!r} "
                    f"({prior_meta['run_id'][:12]}), not requested run {args.run_name!r} "
                    f"({run_id[:12]})"
                )
        else:
            connection.execute(
                """
                CREATE TABLE prior (
                    run_id TEXT NOT NULL, item_id TEXT NOT NULL, item_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL, PRIMARY KEY(run_id, item_id)
                )
                """
            )

        source = _iter_source(args.input)
        exhausted = False
        pending: Dict[futures.Future[RequestResult], SourceItem] = {}
        records_since_sync = 0
        with args.output.open("a", encoding="utf-8", buffering=1) as output_handle:
            with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                while not exhausted or pending:
                    while not exhausted and len(pending) < args.max_pending:
                        if args.max_items is not None and submitted + skipped >= args.max_items:
                            exhausted = True
                            break
                        try:
                            item = next(source)
                        except StopIteration:
                            exhausted = True
                            break
                        existing_seen = connection.execute(
                            "SELECT item_sha256 FROM seen_input WHERE item_id=?", (item.item_id,)
                        ).fetchone()
                        if existing_seen is not None:
                            raise ValueError(f"duplicate item_id in input: {item.item_id!r}")
                        connection.execute(
                            "INSERT INTO seen_input(item_id,item_sha256) VALUES (?,?)",
                            (item.item_id, item.item_sha256),
                        )
                        prior = connection.execute(
                            "SELECT item_sha256,status FROM prior WHERE run_id=? AND item_id=?",
                            (run_id, item.item_id),
                        ).fetchone()
                        if prior is not None and prior[0] != item.item_sha256:
                            raise ValueError(
                                f"resume identity mismatch for {item.item_id!r}: "
                                f"output={prior[0]}, input={item.item_sha256}"
                            )
                        if prior is not None and prior[1] == "ok":
                            skipped += 1
                            continue
                        future = executor.submit(
                            request_item,
                            item,
                            endpoint=args.endpoint,
                            headers=headers,
                            request_template=request_template,
                            timeout_seconds=args.timeout,
                            retries=args.retries,
                            retry_backoff_seconds=args.retry_backoff,
                        )
                        pending[future] = item
                        submitted += 1

                    if not pending:
                        continue
                    done, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                    for future in done:
                        item = pending.pop(future)
                        try:
                            result = future.result()
                        except Exception as exc:
                            result = RequestResult(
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
                                error_message=_error_text(exc),
                            )
                        record = build_result_record(
                            item,
                            result,
                            run_id=run_id,
                            run_name=args.run_name,
                            model=args.model,
                            endpoint=args.endpoint,
                            request_config_sha256=request_config_sha256,
                        )
                        output_handle.write(canonical_json(record) + "\n")
                        records_since_sync += 1
                        total_attempts += result.attempts
                        if result.status == "ok":
                            succeeded += 1
                        else:
                            failed += 1
                        if records_since_sync >= args.fsync_every:
                            output_handle.flush()
                            os.fsync(output_handle.fileno())
                            records_since_sync = 0
                        completed_now = succeeded + failed
                        if args.progress_every and completed_now % args.progress_every == 0:
                            elapsed = max(time.monotonic() - started, 1e-9)
                            print(
                                f"completed={completed_now} ok={succeeded} error={failed} "
                                f"skipped={skipped} rate={completed_now / elapsed:.2f}/s",
                                file=sys.stderr,
                                flush=True,
                            )
            output_handle.flush()
            os.fsync(output_handle.fileno())
        connection.close()

    elapsed = time.monotonic() - started
    return {
        "run_id": run_id,
        "run_name": args.run_name,
        "model": args.model,
        "input": str(args.input),
        "output": str(args.output),
        "request_config": request_config,
        "request_config_sha256": request_config_sha256,
        "submitted": submitted,
        "skipped_successes": skipped,
        "succeeded": succeeded,
        "failed": failed,
        "http_attempts": total_attempts,
        "elapsed_seconds": round(elapsed, 3),
        "items_per_second": round((succeeded + failed) / elapsed, 4) if elapsed else None,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8004/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-name", required=True, help="Stable checkpoint/run label shared by shards")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-pending", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--omit-seed", action="store_true", help="For servers that reject the seed field")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Set chat_template_kwargs.enable_thinking (default: false for strict-choice eval)",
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
    if args.fsync_every <= 0:
        parser.error("--fsync-every must be positive")
    if args.max_items is not None and args.max_items <= 0:
        parser.error("--max-items must be positive")
    return args


def main() -> None:
    args = parse_args()
    report = run(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

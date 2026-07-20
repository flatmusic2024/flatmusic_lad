#!/usr/bin/env python3
"""Deterministically summarize the six paired-SFT training logs.

The trainer writes one Python-dict record per optimizer step, followed by a
Python-dict train summary and a ``TRAIN COMPLETE`` JSON manifest.  This module
keeps those three record types separate, reports malformed/non-finite data, and
can summarize a matrix while some runs are still absent or in progress.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "livegraph.sft_training_curve_summary.v1"
RUN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("typed_graph_seed11", "typed_graph", 11),
    ("linear_trace_seed11", "linear_trace", 11),
    ("typed_graph_seed23", "typed_graph", 23),
    ("linear_trace_seed23", "linear_trace", 23),
    ("typed_graph_seed37", "typed_graph", 37),
    ("linear_trace_seed37", "linear_trace", 37),
)
STEP_KEYS = (
    "loss",
    "grad_norm",
    "learning_rate",
    "entropy",
    "num_tokens",
    "mean_token_accuracy",
    "epoch",
)
RESTART_RE = re.compile(
    r"\b(?:restart(?:ed|ing)?|resum(?:e|ed|ing)|rank_failure|"
    r"worker\s+group\s+failed|elastic\s+agent\s+failure)\b",
    re.IGNORECASE,
)
OOM_RE = re.compile(
    r"(?:cuda\s+out\s+of\s+memory|out\s+of\s+memory|cudaerroroutofmemory)",
    re.IGNORECASE,
)
NONFINITE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:nan|[+-]?inf(?:inity)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
STEP_DICT_HINT_RE = re.compile(r"['\"]loss['\"]\s*:")
SUMMARY_DICT_HINT_RE = re.compile(r"['\"]train_runtime['\"]\s*:")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: Sequence[float], quantile: float) -> float:
    """Linearly interpolated percentile, matching the telemetry summarizer."""

    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return float(
        ordered[lower] * (upper - position) + ordered[upper] * (position - lower)
    )


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _line_numbers(lines: Sequence[str], pattern: re.Pattern[str]) -> list[int]:
    return [index for index, line in enumerate(lines, start=1) if pattern.search(line)]


def _parse_dict_fragment(line: str) -> Mapping[str, Any] | None:
    start = line.find("{")
    end = line.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = ast.literal_eval(line[start : end + 1])
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, Mapping) else None


def parse_log_text(text: str) -> dict[str, Any]:
    """Parse log text without assuming ANSI/progress-bar line formatting."""

    # splitlines() treats carriage-return tqdm updates as lines as well as newlines.
    lines = text.splitlines()
    step_records: list[dict[str, Any]] = []
    train_summaries: list[dict[str, Any]] = []
    completion_manifests: list[dict[str, Any]] = []
    dict_candidate_count = 0
    dict_parse_error_lines: list[int] = []
    completion_parse_error_lines: list[int] = []

    for line_number, line in enumerate(lines, start=1):
        marker = "TRAIN COMPLETE "
        if marker in line:
            raw = line.split(marker, 1)[1].strip()
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                completion_parse_error_lines.append(line_number)
            else:
                if isinstance(parsed, dict):
                    completion_manifests.append(parsed)
                else:
                    completion_parse_error_lines.append(line_number)
            continue

        # Only trainer metric dictionaries are candidates.  This avoids treating
        # warning/config braces elsewhere in the log as malformed step records.
        if not STEP_DICT_HINT_RE.search(line) and not SUMMARY_DICT_HINT_RE.search(line):
            continue
        dict_candidate_count += 1
        parsed = _parse_dict_fragment(line)
        if parsed is None:
            dict_parse_error_lines.append(line_number)
            continue
        record = dict(parsed)
        if "loss" in record:
            record["_source_line"] = line_number
            step_records.append(record)
        elif "train_runtime" in record:
            record["_source_line"] = line_number
            train_summaries.append(record)

    return {
        "lines": lines,
        "step_records": step_records,
        "train_summaries": train_summaries,
        "completion_manifests": completion_manifests,
        "dict_candidate_count": dict_candidate_count,
        "dict_parse_error_lines": dict_parse_error_lines,
        "completion_parse_error_lines": completion_parse_error_lines,
    }


def numeric_series(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    finite: list[tuple[int, float]] = []
    nonfinite_steps: list[int] = []
    missing_steps: list[int] = []
    invalid_steps: list[int] = []
    for step, record in enumerate(records, start=1):
        if key not in record:
            missing_steps.append(step)
            continue
        value = as_float(record[key])
        if value is None:
            invalid_steps.append(step)
        elif not math.isfinite(value):
            nonfinite_steps.append(step)
        else:
            finite.append((step, value))

    result: dict[str, Any] = {
        "observed": len(records) - len(missing_steps),
        "finite": len(finite),
        "all_finite": not nonfinite_steps and not invalid_steps,
        "nonfinite_count": len(nonfinite_steps),
        "nonfinite_steps": nonfinite_steps,
        "invalid_count": len(invalid_steps),
        "invalid_steps": invalid_steps,
        "missing_count": len(missing_steps),
        "missing_steps": missing_steps,
        "first": None,
        "final": None,
        "mean": None,
        "median": None,
        "p95": None,
        "min": None,
        "min_step": None,
        "max": None,
        "max_step": None,
    }
    if not finite:
        return result

    values = [value for _, value in finite]
    min_step, min_value = min(finite, key=lambda item: (item[1], item[0]))
    max_step, max_value = max(finite, key=lambda item: (item[1], -item[0]))
    first_value = as_float(records[0].get(key)) if records else None
    final_value = as_float(records[-1].get(key)) if records else None
    result.update(
        {
            # Endpoints refer to the actual first/final optimizer records.  A
            # non-finite endpoint is null rather than silently replaced with the
            # nearest finite observation.
            "first": (
                first_value
                if first_value is not None and math.isfinite(first_value)
                else None
            ),
            "final": (
                final_value
                if final_value is not None and math.isfinite(final_value)
                else None
            ),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "p95": percentile(values, 0.95),
            "min": min_value,
            "min_step": min_step,
            "max": max_value,
            "max_step": max_step,
        }
    )
    return result


def regression_steps(
    records: Sequence[Mapping[str, Any]], key: str, *, tolerance: float = 0.0
) -> list[int]:
    regressions: list[int] = []
    previous: float | None = None
    for step, record in enumerate(records, start=1):
        value = as_float(record.get(key))
        if value is None or not math.isfinite(value):
            continue
        if previous is not None and value < previous - tolerance:
            regressions.append(step)
        previous = value
    return regressions


def _safe_final_float(record: Mapping[str, Any] | None, key: str) -> float | None:
    if record is None:
        return None
    value = as_float(record.get(key))
    return value if value is not None and math.isfinite(value) else None


def summarize_log(
    *,
    run: str,
    representation: str,
    seed: int,
    path: Path,
    expected_steps: int,
) -> dict[str, Any]:
    """Summarize one run.  Missing files are represented, never fabricated."""

    base: dict[str, Any] = {
        "run": run,
        "representation": representation,
        "seed": seed,
        "source_log": str(path.resolve()),
        "source_exists": path.is_file(),
        "source_sha256": None,
        "source_size_bytes": None,
        "expected_steps": expected_steps,
    }
    if not path.is_file():
        base.update(
            {
                "status": "missing",
                "complete": False,
                "completion_reasons": ["source_log_missing"],
                "observed_steps": 0,
                "step_fraction": 0.0,
                "completion_marker_count": 0,
                "final_summary_count": 0,
                "loss": numeric_series([], "loss"),
                "grad_norm": numeric_series([], "grad_norm"),
                "mean_token_accuracy": numeric_series([], "mean_token_accuracy"),
                "num_tokens": numeric_series([], "num_tokens"),
                "epoch": numeric_series([], "epoch"),
                "final_progress": {
                    "num_tokens": None,
                    "train_runtime_seconds": None,
                    "train_runtime_source": None,
                    "tokens_per_second_computed": None,
                    "train_steps_per_second_reported": None,
                    "train_samples_per_second_reported": None,
                    "train_loss_reported": None,
                },
                "health": {
                    "clean": False,
                    "metric_nonfinite_count": 0,
                    "metric_invalid_count": 0,
                    "metric_missing_count": 0,
                    "raw_nonfinite_line_count": 0,
                    "raw_nonfinite_lines": [],
                    "oom": False,
                    "oom_line_count": 0,
                    "oom_lines": [],
                    "restart_suspected": False,
                    "restart_indicator_line_count": 0,
                    "restart_indicator_lines": [],
                    "num_tokens_regression_steps": [],
                    "epoch_regression_steps": [],
                    "dictionary_candidate_count": 0,
                    "dictionary_parse_error_count": 0,
                    "dictionary_parse_error_lines": [],
                    "completion_parse_error_count": 0,
                    "completion_parse_error_lines": [],
                },
            }
        )
        return base

    text = path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_log_text(text)
    records = parsed["step_records"]
    lines = parsed["lines"]
    loss = numeric_series(records, "loss")
    grad_norm = numeric_series(records, "grad_norm")
    accuracy = numeric_series(records, "mean_token_accuracy")
    num_tokens = numeric_series(records, "num_tokens")
    epoch = numeric_series(records, "epoch")

    oom_lines = _line_numbers(lines, OOM_RE)
    restart_lines = _line_numbers(lines, RESTART_RE)
    raw_nonfinite_lines = _line_numbers(lines, NONFINITE_RE)
    token_regressions = regression_steps(records, "num_tokens")
    epoch_regressions = regression_steps(records, "epoch", tolerance=1e-9)
    metric_nonfinite_count = sum(
        numeric_series(records, key)["nonfinite_count"] for key in STEP_KEYS
    )
    metric_invalid_count = sum(
        numeric_series(records, key)["invalid_count"] for key in STEP_KEYS
    )
    metric_missing_count = sum(
        numeric_series(records, key)["missing_count"] for key in STEP_KEYS
    )
    final_summary = parsed["train_summaries"][-1] if parsed["train_summaries"] else None
    completion_manifest = (
        parsed["completion_manifests"][-1] if parsed["completion_manifests"] else None
    )
    manifest_metrics: Mapping[str, Any] | None = None
    if completion_manifest:
        candidate_metrics = completion_manifest.get("train_metrics")
        if isinstance(candidate_metrics, Mapping):
            manifest_metrics = candidate_metrics
    runtime = _safe_final_float(manifest_metrics, "train_runtime")
    runtime_source = "completion_manifest.train_metrics"
    if runtime is None:
        runtime = _safe_final_float(final_summary, "train_runtime")
        runtime_source = "train_summary" if runtime is not None else None

    def final_metric(key: str) -> float | None:
        value = _safe_final_float(manifest_metrics, key)
        return value if value is not None else _safe_final_float(final_summary, key)

    final_tokens = num_tokens["final"]
    tokens_per_second = (
        final_tokens / runtime
        if final_tokens is not None and runtime is not None and runtime > 0
        else None
    )

    completion_reasons: list[str] = []
    if len(records) != expected_steps:
        completion_reasons.append(
            f"observed_steps_{len(records)}_expected_{expected_steps}"
        )
    if len(parsed["train_summaries"]) != 1:
        completion_reasons.append(
            f"final_summary_count_{len(parsed['train_summaries'])}_expected_1"
        )
    if len(parsed["completion_manifests"]) != 1:
        completion_reasons.append(
            f"completion_marker_count_{len(parsed['completion_manifests'])}_expected_1"
        )
    if parsed["dict_parse_error_lines"]:
        completion_reasons.append("dictionary_parse_errors")
    if parsed["completion_parse_error_lines"]:
        completion_reasons.append("completion_marker_parse_errors")
    if metric_nonfinite_count:
        completion_reasons.append("nonfinite_step_metrics")
    if metric_invalid_count:
        completion_reasons.append("invalid_step_metrics")
    if metric_missing_count:
        completion_reasons.append("missing_step_metrics")
    if raw_nonfinite_lines:
        completion_reasons.append("raw_nonfinite_indicator")
    if oom_lines:
        completion_reasons.append("out_of_memory_indicator")
    if restart_lines or token_regressions or epoch_regressions:
        completion_reasons.append("restart_indicator")
    if completion_manifest is not None:
        if completion_manifest.get("representation") != representation:
            completion_reasons.append("completion_representation_mismatch")
        if completion_manifest.get("seed") != seed:
            completion_reasons.append("completion_seed_mismatch")

    complete = not completion_reasons
    status = (
        "complete"
        if complete
        else ("in_progress" if len(records) < expected_steps else "invalid")
    )
    health_clean = not (
        metric_nonfinite_count
        or metric_invalid_count
        or metric_missing_count
        or raw_nonfinite_lines
        or oom_lines
        or restart_lines
        or token_regressions
        or epoch_regressions
        or parsed["dict_parse_error_lines"]
        or parsed["completion_parse_error_lines"]
    )
    base.update(
        {
            "source_sha256": sha256_file(path),
            "source_size_bytes": path.stat().st_size,
            "status": status,
            "complete": complete,
            "completion_reasons": completion_reasons,
            "observed_steps": len(records),
            "step_fraction": len(records) / expected_steps if expected_steps else None,
            "completion_marker_count": len(parsed["completion_manifests"]),
            "final_summary_count": len(parsed["train_summaries"]),
            "loss": loss,
            "grad_norm": grad_norm,
            "mean_token_accuracy": accuracy,
            "num_tokens": num_tokens,
            "epoch": epoch,
            "final_progress": {
                "num_tokens": final_tokens,
                "train_runtime_seconds": runtime,
                "train_runtime_source": runtime_source,
                "tokens_per_second_computed": tokens_per_second,
                "train_steps_per_second_reported": final_metric(
                    "train_steps_per_second"
                ),
                "train_samples_per_second_reported": final_metric(
                    "train_samples_per_second"
                ),
                "train_loss_reported": final_metric("train_loss"),
            },
            "health": {
                "clean": health_clean,
                "metric_nonfinite_count": metric_nonfinite_count,
                "metric_invalid_count": metric_invalid_count,
                "metric_missing_count": metric_missing_count,
                "raw_nonfinite_line_count": len(raw_nonfinite_lines),
                "raw_nonfinite_lines": raw_nonfinite_lines,
                "oom": bool(oom_lines),
                "oom_line_count": len(oom_lines),
                "oom_lines": oom_lines,
                "restart_suspected": bool(
                    restart_lines or token_regressions or epoch_regressions
                ),
                "restart_indicator_line_count": len(restart_lines),
                "restart_indicator_lines": restart_lines,
                "num_tokens_regression_steps": token_regressions,
                "epoch_regression_steps": epoch_regressions,
                "dictionary_candidate_count": parsed["dict_candidate_count"],
                "dictionary_parse_error_count": len(parsed["dict_parse_error_lines"]),
                "dictionary_parse_error_lines": parsed["dict_parse_error_lines"],
                "completion_parse_error_count": len(
                    parsed["completion_parse_error_lines"]
                ),
                "completion_parse_error_lines": parsed["completion_parse_error_lines"],
            },
        }
    )
    return base


def build_summary(
    logs_dir: Path,
    *,
    expected_steps: int = 120,
    specs: Iterable[tuple[str, str, int]] = RUN_SPECS,
) -> dict[str, Any]:
    if expected_steps <= 0:
        raise ValueError("expected_steps must be positive")
    runs = [
        summarize_log(
            run=run,
            representation=representation,
            seed=seed,
            path=logs_dir / f"train_{run}.log",
            expected_steps=expected_steps,
        )
        for run, representation, seed in specs
    ]
    complete_runs = [run["run"] for run in runs if run["complete"]]
    incomplete_runs = [run["run"] for run in runs if not run["complete"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "expected_steps_per_run": expected_steps,
        "expected_run_count": len(runs),
        "complete_run_count": len(complete_runs),
        "all_runs_complete": not incomplete_runs,
        "complete_runs": complete_runs,
        "incomplete_runs": incomplete_runs,
        "runs": runs,
    }


CSV_COLUMNS = (
    "run",
    "representation",
    "seed",
    "status",
    "complete",
    "observed_steps",
    "expected_steps",
    "step_fraction",
    "loss_first",
    "loss_final",
    "loss_mean",
    "loss_median",
    "loss_p95",
    "loss_max",
    "loss_max_step",
    "grad_norm_all_finite",
    "grad_norm_p95",
    "grad_norm_max",
    "grad_norm_max_step",
    "accuracy_first",
    "accuracy_final",
    "accuracy_mean",
    "accuracy_median",
    "accuracy_p95",
    "accuracy_max",
    "final_num_tokens",
    "train_runtime_seconds",
    "train_runtime_source",
    "tokens_per_second_computed",
    "train_steps_per_second_reported",
    "train_samples_per_second_reported",
    "train_loss_reported",
    "metric_nonfinite_count",
    "metric_invalid_count",
    "metric_missing_count",
    "raw_nonfinite_line_count",
    "oom",
    "oom_line_count",
    "restart_suspected",
    "restart_indicator_line_count",
    "num_tokens_regression_count",
    "epoch_regression_count",
    "dictionary_parse_error_count",
    "completion_parse_error_count",
    "completion_marker_count",
    "final_summary_count",
    "completion_reasons",
    "source_log",
    "source_sha256",
    "source_size_bytes",
)


def csv_row(run: Mapping[str, Any]) -> dict[str, Any]:
    loss = run["loss"]
    grad = run["grad_norm"]
    accuracy = run["mean_token_accuracy"]
    progress = run["final_progress"]
    health = run["health"]
    return {
        "run": run["run"],
        "representation": run["representation"],
        "seed": run["seed"],
        "status": run["status"],
        "complete": run["complete"],
        "observed_steps": run["observed_steps"],
        "expected_steps": run["expected_steps"],
        "step_fraction": run["step_fraction"],
        "loss_first": loss["first"],
        "loss_final": loss["final"],
        "loss_mean": loss["mean"],
        "loss_median": loss["median"],
        "loss_p95": loss["p95"],
        "loss_max": loss["max"],
        "loss_max_step": loss["max_step"],
        "grad_norm_all_finite": grad["all_finite"],
        "grad_norm_p95": grad["p95"],
        "grad_norm_max": grad["max"],
        "grad_norm_max_step": grad["max_step"],
        "accuracy_first": accuracy["first"],
        "accuracy_final": accuracy["final"],
        "accuracy_mean": accuracy["mean"],
        "accuracy_median": accuracy["median"],
        "accuracy_p95": accuracy["p95"],
        "accuracy_max": accuracy["max"],
        "final_num_tokens": progress["num_tokens"],
        "train_runtime_seconds": progress["train_runtime_seconds"],
        "train_runtime_source": progress["train_runtime_source"],
        "tokens_per_second_computed": progress["tokens_per_second_computed"],
        "train_steps_per_second_reported": progress["train_steps_per_second_reported"],
        "train_samples_per_second_reported": progress[
            "train_samples_per_second_reported"
        ],
        "train_loss_reported": progress["train_loss_reported"],
        "metric_nonfinite_count": health["metric_nonfinite_count"],
        "metric_invalid_count": health.get("metric_invalid_count", 0),
        "metric_missing_count": health.get("metric_missing_count", 0),
        "raw_nonfinite_line_count": health["raw_nonfinite_line_count"],
        "oom": health["oom"],
        "oom_line_count": health["oom_line_count"],
        "restart_suspected": health["restart_suspected"],
        "restart_indicator_line_count": health["restart_indicator_line_count"],
        "num_tokens_regression_count": len(health["num_tokens_regression_steps"]),
        "epoch_regression_count": len(health["epoch_regression_steps"]),
        "dictionary_parse_error_count": health["dictionary_parse_error_count"],
        "completion_parse_error_count": health["completion_parse_error_count"],
        "completion_marker_count": run["completion_marker_count"],
        "final_summary_count": run["final_summary_count"],
        "completion_reasons": ";".join(run["completion_reasons"]),
        "source_log": run["source_log"],
        "source_sha256": run["source_sha256"],
        "source_size_bytes": run["source_size_bytes"],
    }


def write_outputs(
    payload: Mapping[str, Any], output_json: Path, output_csv: Path
) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for run in payload["runs"]:
            writer.writerow(csv_row(run))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, default=ROOT / "logs")
    parser.add_argument("--expected-steps", type=int, default=120)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "results" / "sft_matrix" / "sft_training_curves.json",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "results" / "sft_matrix" / "sft_training_curves.csv",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="write artifacts and exit successfully even if any run is incomplete",
    )
    args = parser.parse_args()
    payload = build_summary(args.logs_dir, expected_steps=args.expected_steps)
    write_outputs(payload, args.output_json, args.output_csv)
    print(
        json.dumps(
            {
                "schema_version": payload["schema_version"],
                "all_runs_complete": payload["all_runs_complete"],
                "complete_run_count": payload["complete_run_count"],
                "incomplete_runs": payload["incomplete_runs"],
                "output_json": str(args.output_json),
                "output_csv": str(args.output_csv),
            },
            sort_keys=True,
        )
    )
    if not payload["all_runs_complete"] and not args.allow_incomplete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

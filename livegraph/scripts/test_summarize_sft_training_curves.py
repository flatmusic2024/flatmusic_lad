#!/usr/bin/env python3
"""Synthetic fixture tests for the paired-SFT curve summarizer."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from summarize_sft_training_curves import (
    RUN_SPECS,
    build_summary,
    parse_log_text,
    summarize_log,
    write_outputs,
)


SCRIPT = Path(__file__).with_name("summarize_sft_training_curves.py")


def step_line(
    loss: str,
    grad: str,
    tokens: str,
    accuracy: str,
    epoch: str,
) -> str:
    return repr(
        {
            "loss": loss,
            "grad_norm": grad,
            "learning_rate": "1e-5",
            "entropy": "0.2",
            "num_tokens": tokens,
            "mean_token_accuracy": accuracy,
            "epoch": epoch,
        }
    )


def complete_log(representation: str, seed: int) -> str:
    manifest = {
        "schema_version": "livegraph.paired_sft_run.v1",
        "representation": representation,
        "seed": seed,
        "train_metrics": {"train_runtime": 10.0},
    }
    return "\n".join(
        [
            "progress\r" + step_line("4", "1", "100", "0.25", "0.5"),
            step_line("2", "3", "200", "0.5", "1.0"),
            step_line("1", "2", "300", "0.75", "1.5"),
            repr(
                {
                    "train_runtime": "10",
                    "train_samples_per_second": "3",
                    "train_steps_per_second": "0.3",
                    "train_loss": "2.3333333333333335",
                    "epoch": "1.5",
                }
            ),
            "TRAIN COMPLETE " + json.dumps(manifest, sort_keys=True),
            "",
        ]
    )


def test_complete_statistics_and_deterministic_artifacts(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    specs = (("typed_graph_seed11", "typed_graph", 11),)
    log = logs / "train_typed_graph_seed11.log"
    log.write_text(complete_log("typed_graph", 11), encoding="utf-8")

    payload = build_summary(logs, expected_steps=3, specs=specs)
    run = payload["runs"][0]
    assert payload["all_runs_complete"] is True
    assert run["status"] == "complete"
    assert run["loss"]["first"] == 4.0
    assert run["loss"]["final"] == 1.0
    assert run["loss"]["mean"] == pytest.approx(7 / 3)
    assert run["loss"]["median"] == 2.0
    assert run["loss"]["p95"] == pytest.approx(3.8)
    assert run["loss"]["max"] == 4.0
    assert run["loss"]["max_step"] == 1
    assert run["grad_norm"]["all_finite"] is True
    assert run["grad_norm"]["p95"] == pytest.approx(2.9)
    assert run["grad_norm"]["max_step"] == 2
    assert run["mean_token_accuracy"]["mean"] == 0.5
    assert run["final_progress"]["num_tokens"] == 300.0
    assert run["final_progress"]["train_runtime_seconds"] == 10.0
    assert (
        run["final_progress"]["train_runtime_source"]
        == "completion_manifest.train_metrics"
    )
    assert run["final_progress"]["tokens_per_second_computed"] == 30.0
    assert run["health"]["clean"] is True

    output_json = tmp_path / "out" / "curves.json"
    output_csv = tmp_path / "out" / "curves.csv"
    write_outputs(payload, output_json, output_csv)
    first_json = output_json.read_bytes()
    first_csv = output_csv.read_bytes()
    write_outputs(payload, output_json, output_csv)
    assert output_json.read_bytes() == first_json
    assert output_csv.read_bytes() == first_csv
    with output_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["loss_max_step"] == "1"
    assert rows[0]["tokens_per_second_computed"] == "30.0"


def test_incomplete_and_missing_runs_are_flagged(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "train_typed_graph_seed11.log").write_text(
        step_line("1", "2", "100", "0.5", "0.5") + "\n", encoding="utf-8"
    )
    specs = (
        ("typed_graph_seed11", "typed_graph", 11),
        ("linear_trace_seed11", "linear_trace", 11),
    )
    payload = build_summary(logs, expected_steps=3, specs=specs)
    assert payload["all_runs_complete"] is False
    assert payload["complete_run_count"] == 0
    partial, missing = payload["runs"]
    assert partial["status"] == "in_progress"
    assert partial["observed_steps"] == 1
    assert "observed_steps_1_expected_3" in partial["completion_reasons"]
    assert "completion_marker_count_0_expected_1" in partial["completion_reasons"]
    assert missing["status"] == "missing"
    assert missing["completion_reasons"] == ["source_log_missing"]


def test_nonfinite_oom_restart_and_regressions_are_reported(tmp_path: Path) -> None:
    log = tmp_path / "bad.log"
    manifest = {"representation": "typed_graph", "seed": 23}
    text = "\n".join(
        [
            step_line("1", "2", "200", "0.5", "1"),
            step_line("nan", "inf", "100", "0.6", "0.5"),
            "CUDA out of memory. Restarting worker group.",
            repr(
                {
                    "train_runtime": "2",
                    "train_samples_per_second": "1",
                    "train_steps_per_second": "1",
                    "train_loss": "nan",
                }
            ),
            "TRAIN COMPLETE " + json.dumps(manifest),
        ]
    )
    log.write_text(text, encoding="utf-8")
    run = summarize_log(
        run="typed_graph_seed23",
        representation="typed_graph",
        seed=23,
        path=log,
        expected_steps=2,
    )
    assert run["complete"] is False
    assert run["status"] == "invalid"
    assert run["loss"]["nonfinite_steps"] == [2]
    assert run["loss"]["final"] is None
    assert run["grad_norm"]["nonfinite_steps"] == [2]
    assert run["grad_norm"]["all_finite"] is False
    assert run["health"]["metric_nonfinite_count"] == 2
    assert run["health"]["raw_nonfinite_line_count"] >= 2
    assert run["health"]["oom"] is True
    assert run["health"]["restart_suspected"] is True
    assert run["health"]["num_tokens_regression_steps"] == [2]
    assert run["health"]["epoch_regression_steps"] == [2]
    assert run["final_progress"]["train_loss_reported"] is None
    assert "raw_nonfinite_indicator" in run["completion_reasons"]


def test_parser_flags_malformed_metric_and_completion_records() -> None:
    parsed = parse_log_text(
        "{'loss': '1', 'grad_norm':\n"
        "{'train_runtime': '10'}\n"
        "TRAIN COMPLETE {not-json}\n"
    )
    assert parsed["dict_candidate_count"] == 2
    assert parsed["dict_parse_error_lines"] == [1]
    assert len(parsed["train_summaries"]) == 1
    assert parsed["completion_parse_error_lines"] == [3]


def test_cli_allow_incomplete_writes_and_strict_mode_exits_two(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    allowed_json = tmp_path / "allowed.json"
    allowed_csv = tmp_path / "allowed.csv"
    allowed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--logs-dir",
            str(logs),
            "--expected-steps",
            "3",
            "--output-json",
            str(allowed_json),
            "--output-csv",
            str(allowed_csv),
            "--allow-incomplete",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert allowed.returncode == 0, allowed.stderr
    assert allowed_json.is_file() and allowed_csv.is_file()
    assert (
        json.loads(allowed_json.read_text(encoding="utf-8"))["all_runs_complete"]
        is False
    )

    strict = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--logs-dir",
            str(logs),
            "--expected-steps",
            "3",
            "--output-json",
            str(tmp_path / "strict.json"),
            "--output-csv",
            str(tmp_path / "strict.csv"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert strict.returncode == 2


def test_default_matrix_order_is_fixed() -> None:
    assert [name for name, _, _ in RUN_SPECS] == [
        "typed_graph_seed11",
        "linear_trace_seed11",
        "typed_graph_seed23",
        "linear_trace_seed23",
        "typed_graph_seed37",
        "linear_trace_seed37",
    ]

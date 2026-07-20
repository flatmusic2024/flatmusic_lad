#!/usr/bin/env python3
"""CPU-only end-to-end fixtures for frozen GRPO endpoint evaluation tools."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


# Keep this fixture safe even when launched from an allocated GPU container.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from build_grpo_graph_v1 import canonical_json, make_row, prompt_hash, rows_to_bytes  # noqa: E402
from eval_grpo_endpoint import strict_prediction, validate_run_identity  # noqa: E402


SCRIPT_DIR = Path(__file__).resolve().parent
ENDPOINT_SCRIPT = SCRIPT_DIR / "eval_grpo_endpoint.py"
SUMMARY_SCRIPT = SCRIPT_DIR / "summarize_grpo_eval.py"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    """Minimal deterministic /v1/chat/completions fixture."""

    response_map: dict[tuple[str, str], str] = {}
    calls: list[tuple[str, str]] = []
    lock = threading.Lock()

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model = str(body["model"])
            digest = prompt_hash(body["messages"])
            content = self.response_map[(model, digest)]
        except Exception as exc:  # pragma: no cover - only exercised on fixture bugs
            self.send_error(400, explain=f"{type(exc).__name__}: {exc}")
            return

        with self.lock:
            self.calls.append((model, digest))
        payload: dict[str, Any] = {
            "id": f"fixture-{digest[:12]}",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 101, "completion_tokens": 1, "total_tokens": 102},
        }
        raw = canonical_json(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, _format: str, *_args: object) -> None:
        return


class GrpoEvalCpuFixture(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="livegraph-grpo-eval-cpu-")
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "data"
        self.results_dir = self.root / "results"
        self.data_dir.mkdir()
        self.results_dir.mkdir()

        self.rows: dict[str, list[dict[str, Any]]] = {"graph": [], "ordered": []}
        for view in ("graph", "ordered"):
            self.rows[view] = [
                make_row("cpu-eval-fixture", "eval_id", hop, index, view)
                for hop in (4, 5)
                for index in range(4)
            ]
            path = self.data_dir / f"eval_id_{view}.jsonl"
            path.write_bytes(rows_to_bytes(self.rows[view]))

        manifest = {
            "schema": "livegraph.grpo.cpu-fixture.v1",
            "files": {
                f"eval_id_{view}.jsonl": {
                    "rows": len(self.rows[view]),
                    "sha256": file_sha256(self.data_dir / f"eval_id_{view}.jsonl"),
                }
                for view in ("graph", "ordered")
            },
        }
        (self.data_dir / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

        # The post policy fixes three errors in each view.  One pre/ordered
        # failure is malformed to exercise the strict response parser.
        correctness = {
            ("pre", "graph"): (1, 1, 0, 0, 1, 0, 1, 0),
            ("post", "graph"): (1, 1, 1, 0, 1, 1, 1, 1),
            ("pre", "ordered"): (1, 0, 0, 1, 0, 0, 1, 1),
            ("post", "ordered"): (1, 1, 1, 1, 1, 0, 1, 1),
        }
        FakeOpenAIHandler.response_map = {}
        FakeOpenAIHandler.calls = []
        for (model, view), flags in correctness.items():
            for offset, (row, correct) in enumerate(zip(self.rows[view], flags, strict=True)):
                if model == "pre" and view == "ordered" and offset == 1:
                    content = f"{row['gold']} because"
                elif correct:
                    content = str(row["gold"])
                else:
                    content = "FALSE" if row["gold"] == "TRUE" else "TRUE"
                FakeOpenAIHandler.response_map[(model, str(row["prompt_hash"]))] = content

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        host, port = self.server.server_address
        self.endpoint = f"http://{host}:{port}/v1/chat/completions"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=5)
        self.temporary.cleanup()

    def run_command(self, command: list[str], expect_success: bool = True) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run(
            command,
            cwd=SCRIPT_DIR.parent,
            env=environment,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if expect_success and result.returncode != 0:
            self.fail(
                f"command failed ({result.returncode}): {' '.join(command)}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        if not expect_success and result.returncode == 0:
            self.fail(f"command unexpectedly succeeded: {' '.join(command)}")
        return result

    def run_endpoint(self, label: str, view: str) -> Path:
        output = self.results_dir / f"{label}_{view}.jsonl"
        self.run_command(
            [
                sys.executable,
                str(ENDPOINT_SCRIPT),
                "--input",
                str(self.data_dir / f"eval_id_{view}.jsonl"),
                "--output",
                str(output),
                "--endpoint",
                self.endpoint,
                "--model",
                label,
                "--label",
                label,
                "--expected-split",
                "eval_id",
                "--expected-view",
                view,
                "--workers",
                "2",
                "--retries",
                "0",
                "--timeout",
                "5",
            ]
        )
        return output

    def test_strict_parser(self) -> None:
        self.assertEqual(strict_prediction("TRUE"), ("TRUE", True))
        self.assertEqual(strict_prediction("  FALSE\n"), ("FALSE", True))
        self.assertEqual(strict_prediction("true"), (None, False))
        self.assertEqual(strict_prediction("TRUE because"), (None, False))
        self.assertEqual(strict_prediction(None), (None, False))

    def test_endpoint_resume_summary_and_tamper_gate(self) -> None:
        outputs = {
            (label, view): self.run_endpoint(label, view)
            for label in ("pre", "post")
            for view in ("graph", "ordered")
        }
        self.assertEqual(len(FakeOpenAIHandler.calls), 32)

        pre_graph = outputs[("pre", "graph")]
        records = [json.loads(line) for line in pre_graph.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 8)
        self.assertTrue(all(record["usage"]["total_tokens"] == 102 for record in records))
        self.assertTrue(all(isinstance(record["raw_response_text"], str) for record in records))

        # A torn final write is the only corruption repaired automatically.
        with pre_graph.open("ab") as handle:
            handle.write(b'{"partial":')
        calls_before_resume = len(FakeOpenAIHandler.calls)
        resumed = self.run_endpoint("pre", "graph")
        self.assertEqual(resumed, pre_graph)
        self.assertEqual(len(FakeOpenAIHandler.calls), calls_before_resume)
        self.assertTrue(pre_graph.read_bytes().endswith(b"\n"))
        self.assertEqual(len(pre_graph.read_text(encoding="utf-8").splitlines()), 8)

        summary_path = self.root / "summary.json"
        command = [sys.executable, str(SUMMARY_SCRIPT)]
        for label in ("pre", "post"):
            for view in ("graph", "ordered"):
                command.extend(["--input", str(outputs[(label, view)])])
        command.extend(
            [
                "--output",
                str(summary_path),
                "--pre-label",
                "pre",
                "--post-label",
                "post",
                "--bootstrap-replicates",
                "200",
                "--bootstrap-seed",
                "17",
            ]
        )
        self.run_command(command)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["runs"]["pre/graph"]["overall"]["accuracy"]["successes"], 4)
        self.assertEqual(summary["runs"]["post/graph"]["overall"]["accuracy"]["successes"], 7)
        self.assertEqual(summary["runs"]["pre/ordered"]["overall"]["format_rate"]["successes"], 7)
        self.assertEqual(set(summary["runs"]["post/ordered"]["by_hop"]), {"4", "5"})
        graph_test = summary["pre_post_exact_mcnemar"]["graph"]["overall"]
        self.assertEqual(graph_test["pre_correct_post_wrong"], 0)
        self.assertEqual(graph_test["pre_wrong_post_correct"], 3)
        self.assertAlmostEqual(graph_test["exact_two_sided_p"], 0.25)
        bootstrap = summary["pre_post_hop_stratified_cluster_bootstrap"]
        self.assertEqual(bootstrap["clusters_by_hop"], {"4": 4, "5": 4})
        self.assertAlmostEqual(bootstrap["point_estimates"]["delta_combined_views"], 0.375)

        # Rehashing a tampered file must not bypass record-level raw/content checks.
        tampered = self.results_dir / "tampered.jsonl"
        tampered_records = [dict(record) for record in records]
        tampered_records[0]["content"] = "FALSE" if records[0]["content"] == "TRUE" else "TRUE"
        tampered.write_bytes(rows_to_bytes(tampered_records))
        source_sidecar = json.loads(Path(str(pre_graph) + ".manifest.json").read_text(encoding="utf-8"))
        inconsistent_identity = dict(source_sidecar["identity"])
        inconsistent_identity["model"] = "silently-changed-model"
        with self.assertRaisesRegex(RuntimeError, "not self-consistent"):
            validate_run_identity(inconsistent_identity)
        source_sidecar["output"] = str(tampered)
        source_sidecar["output_sha256"] = file_sha256(tampered)
        Path(str(tampered) + ".manifest.json").write_text(
            json.dumps(source_sidecar, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        failed = self.run_command(
            [sys.executable, str(SUMMARY_SCRIPT), "--input", str(tampered), "--output", str(self.root / "bad.json")],
            expect_success=False,
        )
        self.assertIn("response/content mismatch", failed.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)

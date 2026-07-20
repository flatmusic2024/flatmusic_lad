from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_sft_matrix_integrity as validator


class FakeTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        prompt = [7, 8]
        if messages[-1]["role"] != "assistant":
            return {"input_ids": prompt}
        completion = [22369, 106, 107] if messages[-1]["content"] == "TRUE" else [25874, 106, 107]
        return {"input_ids": prompt + completion}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_dataset_pair_semantics_tokens_and_known_discrepancies(tmp_path: Path) -> None:
    semantic = []
    graph = []
    linear = []
    for index, label in enumerate(("TRUE", "FALSE")):
        base = f"item-{index}"
        semantic.append(
            {
                "record_id": base,
                "label": label,
                "semantic_sha256": f"sha-{index}",
                "record_seed": index + 10,
                "depth": index + 1,
            }
        )
        system = {"role": "system", "content": "same"}
        assistant = {"role": "assistant", "content": label}
        for representation, target, user_text in (
            ("typed_graph", graph, "graph PAD PAD"),
            ("linear_trace", linear, "linear"),
        ):
            target.append(
                {
                    "item_id": f"{base}::{representation}",
                    "label": label,
                    "semantic_sha256": f"sha-{index}",
                    "record_seed": index + 10,
                    "representation": representation,
                    "model_token_count": 3,
                    "provenance": {
                        "base_record_id": base,
                        "semantic_record_id": base,
                        "representation": representation,
                        "depth": index + 1,
                    },
                    "messages": [system, {"role": "user", "content": user_text}, assistant],
                }
            )
    write_jsonl(tmp_path / "data" / "semantic_train.jsonl", semantic)
    write_jsonl(tmp_path / "data" / "sft_typed_graph.jsonl", graph)
    write_jsonl(tmp_path / "data" / "sft_linear_trace.jsonl", linear)

    report = validator.validate_dataset_pair(
        tmp_path,
        tmp_path / "model",
        tokenizer=FakeTokenizer(),
        expected_rows=2,
        enforce_frozen_hashes=False,
    )

    assert report["status"] == "pass"
    assert report["semantic_pair_mismatches"] == 0
    assert report["token_audit"]["pair_length_mismatches"] == 0
    assert report["token_audit"]["actual_minus_stored"]["typed_graph"]["unique_values"] == [2]
    assert report["ordinary_pad_intervention"]["typed_graph"]["total"] == 4
    assert report["ordinary_pad_intervention"]["linear_trace"]["total"] == 0


def write_safetensor(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    entries = {}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * ((8 - len(header) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def make_tiny_checkpoint(path: Path, shape: list[int] | None = None) -> None:
    path.mkdir(parents=True)
    shard = "model-00001-of-00001.safetensors"
    write_safetensor(path / shard, {"weight": ("BF16", shape or [3], b"\0" * 6)})
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 6}, "weight_map": {"weight": shard}}),
        encoding="utf-8",
    )
    for name in validator.REQUIRED_OUTPUT_FILES:
        target = path / name
        if not target.exists():
            target.write_text("{}", encoding="utf-8")


def test_checkpoint_header_validation_without_tensor_loading(tmp_path: Path) -> None:
    base = tmp_path / "base"
    output = tmp_path / "output"
    make_tiny_checkpoint(base)
    make_tiny_checkpoint(output)
    base_schema = validator.read_tensor_schema(base)

    report = validator.validate_checkpoint(output, base_schema, enforce_frozen_constants=False)

    assert report["tensor_count"] == 1
    assert report["tensor_elements"] == 3
    assert report["tensor_data_bytes"] == 6
    assert "tensor payload bytes were not loaded" in report["validation_scope"]


def test_checkpoint_schema_change_fails_closed(tmp_path: Path) -> None:
    base = tmp_path / "base"
    output = tmp_path / "output"
    make_tiny_checkpoint(base)
    make_tiny_checkpoint(output, shape=[1, 3])

    with pytest.raises(validator.ValidationError, match="tensor schema differs"):
        validator.validate_checkpoint(
            output,
            validator.read_tensor_schema(base),
            enforce_frozen_constants=False,
        )


def complete_log_text() -> str:
    records = []
    for step in range(1, 121):
        epoch = 8.0 * step / 120
        tokens = 7.65e6 * step / 120
        records.append(
            "{'loss': '0.2', 'grad_norm': '1.0', 'learning_rate': '1e-5', "
            f"'entropy': '0.1', 'num_tokens': '{tokens}', "
            f"'mean_token_accuracy': '0.9', 'epoch': '{epoch}'}}"
        )
    records.append("TRAIN COMPLETE {}")
    return "\n".join(records) + "\n"


def test_complete_log_requires_120_finite_uninterrupted_steps(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(complete_log_text(), encoding="utf-8")

    report = validator.parse_training_log(log, require_complete=True)

    assert report["step_count"] == 120
    assert report["train_complete_count"] == 1
    assert report["all_metrics_finite"] is True


@pytest.mark.parametrize("mutation", ["CUDA out of memory", "Traceback (most recent call last)", "nan"])
def test_log_failure_markers_fail_closed(tmp_path: Path, mutation: str) -> None:
    log = tmp_path / "train.log"
    log.write_text(complete_log_text() + mutation, encoding="utf-8")

    with pytest.raises(validator.ValidationError, match="markers"):
        validator.parse_training_log(log, require_complete=True)


def test_partial_log_is_reportable_but_not_complete(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text("\n".join(complete_log_text().splitlines()[:9]), encoding="utf-8")

    report = validator.parse_training_log(log, require_complete=False)
    assert report["status"] == "partial_pass"
    assert report["step_count"] == 9

    with pytest.raises(validator.ValidationError, match="expected 120"):
        validator.parse_training_log(log, require_complete=True)

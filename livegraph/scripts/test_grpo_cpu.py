#!/usr/bin/env python3
"""CPU-only unit and API regression tests for the frozen GRPO v1 lane."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


# This test program must never reserve a GPU, even on a GPU host.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from datasets import Dataset  # noqa: E402
    from peft import LoraConfig, TaskType  # noqa: E402
    from tokenizers import Tokenizer  # noqa: E402
    from tokenizers.models import WordLevel  # noqa: E402
    from tokenizers.pre_tokenizers import Whitespace  # noqa: E402
    from transformers import (  # noqa: E402
        Gemma4AudioConfig,
        Gemma4Config,
        Gemma4ForConditionalGeneration,
        Gemma4TextConfig,
        Gemma4VisionConfig,
        PreTrainedTokenizerFast,
    )
    from trl import GRPOConfig, GRPOTrainer  # noqa: E402
except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover - optional stack
    raise unittest.SkipTest(f"GRPO training dependencies are unavailable: {exc}") from exc

from build_grpo_graph_v1 import (  # noqa: E402
    EVAL_ID_HOPS,
    EVAL_ID_PER_HOP,
    EVAL_OOD_HOPS,
    EVAL_OOD_PER_HOP,
    TRAIN_HOPS,
    TRAIN_PER_HOP,
    SpecError,
    build_all,
    canonical_json,
    make_row,
    prompt_hash,
    spec_hash_from_json,
    validate_datasets,
    validate_row,
)
from train_grpo import (  # noqa: E402
    GRADIENT_CHECKPOINTING_USE_REENTRANT,
    LORA_TARGET_REGEX,
    exact_graph_reward,
    prepare_tokenizer,
)


_MODEL_VALUE = os.environ.get("LIVEGRAPH_TEST_MODEL") or os.environ.get("LIVEGRAPH_MODEL")
MODEL = Path(_MODEL_VALUE).resolve() if _MODEL_VALUE else None


class FrozenDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.datasets = build_all()

    def test_expected_counts_and_all_invariants(self) -> None:
        validate_datasets(self.datasets)
        self.assertEqual(len(self.datasets["train.jsonl"]), len(TRAIN_HOPS) * TRAIN_PER_HOP)
        self.assertEqual(
            len(self.datasets["eval_id_graph.jsonl"]), len(EVAL_ID_HOPS) * EVAL_ID_PER_HOP
        )
        self.assertEqual(
            len(self.datasets["eval_ood_graph.jsonl"]), len(EVAL_OOD_HOPS) * EVAL_OOD_PER_HOP
        )

    def test_generation_is_byte_deterministic(self) -> None:
        first = make_row("test-namespace", "test", 12, 7, "graph")
        second = make_row("test-namespace", "test", 12, 7, "graph")
        self.assertEqual(canonical_json(first), canonical_json(second))

    def test_paired_views_share_semantics_only(self) -> None:
        graph = make_row("paired-test", "test", 16, 3, "graph")
        ordered = make_row("paired-test", "test", 16, 3, "ordered")
        self.assertEqual(graph["item_id"], ordered["item_id"])
        self.assertEqual(graph["spec_hash"], ordered["spec_hash"])
        self.assertEqual(graph["spec_json"], ordered["spec_json"])
        self.assertEqual(graph["gold"], ordered["gold"])
        self.assertNotEqual(graph["prompt_hash"], ordered["prompt_hash"])

    def test_corrupt_hash_is_rejected(self) -> None:
        row = copy.deepcopy(make_row("corruption-test", "test", 8, 0, "graph"))
        row["spec_hash"] = "0" * 64
        with self.assertRaises(SpecError):
            validate_row(row)


class RewardAndTokenizerTests(unittest.TestCase):
    def test_zero3_peft_checkpointing_uses_reentrant_mode(self) -> None:
        self.assertIs(GRADIENT_CHECKPOINTING_USE_REENTRANT, True)

    def test_exact_reward_reverifies_spec_and_hashes(self) -> None:
        row = make_row("reward-test", "test", 7, 1, "graph")
        correct = row["gold"]
        wrong = "FALSE" if correct == "TRUE" else "TRUE"
        prompts = [copy.deepcopy(row["prompt"]) for _ in range(4)]
        completions = [
            [{"role": "assistant", "content": correct}],
            [{"role": "assistant", "content": wrong}],
            [{"role": "assistant", "content": f"The answer is {correct}"}],
            [{"role": "assistant", "content": f"  {correct}\n"}],
        ]
        metrics: dict[str, float] = {}
        rewards = exact_graph_reward(
            prompts=prompts,
            completions=completions,
            completion_ids=[[1], [2], [3], [4]],
            gold=[row["gold"]] * 4,
            hop=[row["hop"]] * 4,
            item_id=[row["item_id"]] * 4,
            spec_json=[row["spec_json"]] * 4,
            spec_hash=[row["spec_hash"]] * 4,
            prompt_hash=[row["prompt_hash"]] * 4,
            trainer_state=SimpleNamespace(global_step=0),
            log_metric=lambda name, value: metrics.__setitem__(name, value),
        )
        self.assertEqual(rewards, [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(metrics["verifier_format_rate"], 0.75)
        self.assertEqual(metrics["verifier_exact_accuracy"], 0.5)

    def test_reward_rejects_prompt_substitution(self) -> None:
        row = make_row("reward-prompt-test", "test", 6, 0, "graph")
        altered_prompt = copy.deepcopy(row["prompt"])
        altered_prompt[-1]["content"] += " tampered"
        self.assertNotEqual(prompt_hash(altered_prompt), row["prompt_hash"])
        with self.assertRaises(RuntimeError):
            exact_graph_reward(
                prompts=[altered_prompt],
                completions=[[{"role": "assistant", "content": row["gold"]}]],
                completion_ids=[[1]],
                gold=[row["gold"]],
                hop=[row["hop"]],
                item_id=[row["item_id"]],
                spec_json=[row["spec_json"]],
                spec_hash=[spec_hash_from_json(row["spec_json"])],
                prompt_hash=[row["prompt_hash"]],
                trainer_state=SimpleNamespace(global_step=0),
            )

    @unittest.skipUnless(
        MODEL is not None and MODEL.is_dir(), "optional local Gemma checkpoint is unavailable"
    )
    def test_real_tokenizer_uses_turn_end_as_runtime_eos(self) -> None:
        assert MODEL is not None
        tokenizer = prepare_tokenizer(MODEL)
        self.assertEqual(tokenizer.eos_token, "<turn|>")
        self.assertEqual(tokenizer.eos_token_id, 106)
        self.assertEqual(tokenizer.padding_side, "left")


class ForcedTinyGemma4(Gemma4ForConditionalGeneration):
    forced_token_ids: tuple[int, int] = (8, 9)

    def generate(self, input_ids=None, **kwargs):  # noqa: ANN001
        import torch

        generated = torch.tensor(
            [self.forced_token_ids[index % 2] for index in range(input_ids.shape[0])],
            device=input_ids.device,
            dtype=input_ids.dtype,
        ).unsqueeze(1)
        return torch.cat([input_ids, generated], dim=1)


def _tiny_tokenizer() -> tuple[PreTrainedTokenizerFast, dict[str, int]]:
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "system": 4,
        "user": 5,
        "assistant": 6,
        "graph": 7,
        "TRUE": 8,
        "FALSE": 9,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{m['role']}} {{m['content']}} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tokenizer, vocab


def _tiny_gemma4() -> ForcedTinyGemma4:
    text = Gemma4TextConfig(
        vocab_size=10,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=256,
        sliding_window=128,
        layer_types=["full_attention"],
        vocab_size_per_layer_input=10,
        hidden_size_per_layer_input=0,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        use_bidirectional_attention=None,
        num_global_key_value_heads=1,
        global_head_dim=16,
    )
    vision = Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        position_embedding_size=16,
        patch_size=4,
        pooling_kernel_size=1,
    )
    audio = Gemma4AudioConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        subsampling_conv_channels=(8, 4),
        output_proj_dims=32,
    )
    config = Gemma4Config(
        text_config=text,
        vision_config=vision,
        audio_config=audio,
        image_token_id=100,
        video_token_id=101,
        audio_token_id=102,
        boi_token_id=103,
        eoi_token_id=104,
        boa_token_id=105,
        eoa_token_index=106,
    )
    return ForcedTinyGemma4(config)


class TinyGRPOApiRegressionTest(unittest.TestCase):
    def test_gemma4_peft_grpo_cpu_step_has_reward_variance_and_gradient(self) -> None:
        tokenizer, vocab = _tiny_tokenizer()
        row = make_row("tiny-grpo-test", "test", 4, 0, "graph")
        correct_id = vocab[row["gold"]]
        wrong_id = vocab["FALSE" if row["gold"] == "TRUE" else "TRUE"]
        model = _tiny_gemma4()
        model.forced_token_ids = (correct_id, wrong_id)
        dataset = Dataset.from_dict({key: [value] for key, value in row.items()})
        lora = LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=LORA_TARGET_REGEX,
        )

        with tempfile.TemporaryDirectory(prefix="livegraph_grpo_cpu_") as output:
            config = GRPOConfig(
                output_dir=output,
                use_cpu=True,
                bf16=False,
                fp16=False,
                tf32=False,
                gradient_checkpointing=False,
                max_steps=1,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=1,
                num_generations=2,
                max_completion_length=1,
                beta=0.001,
                learning_rate=1e-4,
                optim="adamw_torch",
                logging_steps=1,
                save_strategy="no",
                report_to="none",
                dataloader_pin_memory=False,
                disable_tqdm=True,
                seed=7,
            )
            trainer = GRPOTrainer(
                model=model,
                args=config,
                train_dataset=dataset,
                processing_class=tokenizer,
                reward_funcs=exact_graph_reward,
                peft_config=lora,
            )
            self.assertIsNone(trainer.ref_model)  # beta uses adapter-disabled base, not a second model
            result = trainer.train()
            self.assertEqual(result.global_step, 1)

        reward_std = [
            float(row["reward_std"])
            for row in trainer.state.log_history
            if isinstance(row.get("reward_std"), (int, float))
        ]
        grad_norm = [
            float(row["grad_norm"])
            for row in trainer.state.log_history
            if isinstance(row.get("grad_norm"), (int, float))
        ]
        self.assertTrue(any(value > 0 for value in reward_std), trainer.state.log_history)
        self.assertTrue(any(value > 0 for value in grad_norm), trainer.state.log_history)


if __name__ == "__main__":
    unittest.main(verbosity=2)

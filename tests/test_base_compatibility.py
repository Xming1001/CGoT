"""Small CPU-only compatibility checks. No real weights, API connection or training data."""
import json
import os
from pathlib import Path
from importlib.util import find_spec
import tempfile
import unittest

from bi_layer_agent.prompts import SYSTEM_PROMPT
from bi_layer_agent.rollout import QWEN, chat_ids, configure_tokenizer, turn_end
from bi_layer_agent.train_grpo import group_advantages
from bi_layer_agent.train_sft import masked_turns


def dialogue():
    messages = [{"role": "system", "content": SYSTEM_PROMPT, "loss_mask": 0},
                {"role": "user", "content": "Who?", "loss_mask": 0},
                {"role": "assistant", "content": '<think>Public summary.</think><init_gq>{"edges":'
                 '[{"id":"e1","s":"A","r":"led","o":"?o"}],"target":"?o"}</init_gq>', "loss_mask": 1},
                {"role": "user", "content": '<gq_state step="0">e1 DRAFT</gq_state>', "loss_mask": 0},
                {"role": "assistant", "content": '<think>Named subject A.</think><retrieve>'
                 '{"edge_id":"e1","mode":"probe_entity"}</retrieve>', "loss_mask": 1}]
    return {"messages": messages, "prompt_variant": "standard", "loss_mask": [0, 0, 1, 0, 1]}


def header_tokenizer():
    """A local header/EOT tokenizer fixture. No Llama weights or gated downloads."""
    from tokenizers import Tokenizer, pre_tokenizers, decoders, models
    from transformers import PreTrainedTokenizerFast
    specials = ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>",
                "<|end_header_id|>", "<|eot_id|>"]
    vocab = sorted(pre_tokenizers.ByteLevel.alphabet()) + specials
    encoder = Tokenizer(models.BPE({word: i for i, word in enumerate(vocab)}, []))
    encoder.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    encoder.decoder = decoders.ByteLevel()
    return configure_tokenizer(PreTrainedTokenizerFast(tokenizer_object=encoder, bos_token=specials[0],
                                                       eos_token=specials[1], additional_special_tokens=specials[2:]))


class GroupAdvantageTests(unittest.TestCase):
    def test_all_wrong_small_progress_gap_has_limited_advantage(self):
        adv = group_advantages([0.15] + [0.05] * 7)
        self.assertLessEqual(max(adv), 0.40)
        self.assertAlmostEqual(adv[0], 0.35)
        self.assertAlmostEqual(sum(adv), 0.)

    def test_one_correct_rollout_retains_strong_advantage(self):
        adv = group_advantages([1.15] + [0.15] * 7)
        self.assertGreater(adv[0], 2.)
        self.assertAlmostEqual(adv[0], 7 / 8 ** 0.5)
        self.assertAlmostEqual(sum(adv), 0.)

    def test_group_of_eight(self):
        scores = [0.] * 4 + [1.] * 4
        adv = group_advantages(scores)
        self.assertAlmostEqual(sum(adv), 0.)
        self.assertEqual(len(adv), 8)
        self.assertGreater(adv[-1], adv[0])
        self.assertEqual(group_advantages([1.] * 8), [0.] * 8)


@unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "Requires local CPU PyTorch")
class BaseCompatibility(unittest.TestCase):
    def compare_messages(self, tok):
        sample = dialogue()
        turns = list(masked_turns(sample, tok))
        self.assertEqual(len(turns), 2)
        previous = []
        for i, ex in enumerate(turns):
            offset = 2 * i + 2
            msg = sample["messages"][offset]
            prefix = chat_ids(tok, sample["messages"][:offset])
            self.assertEqual(prefix[:len(previous)], previous)
            self.assertTrue(all(x == -100 for x in ex["labels"][:len(prefix)]))
            ids = [id_ for id_ in ex["labels"] if id_ != -100]
            self.assertEqual(tok.decode(ids, clean_up_tokenization_spaces=False), msg["content"])
            previous = ex["input_ids"] + [turn_end(tok)]
            self.assertNotIn("<tool_call>", tok.decode(prefix))

    def test_llama_header_bos_eot(self):
        tok = header_tokenizer()
        self.compare_messages(tok)
        ids = chat_ids(tok, dialogue()["messages"][:4])
        self.assertEqual(ids.count(tok.bos_token_id), 1)
        self.assertEqual(ids.count(turn_end(tok)), 4)
        self.assertNotEqual(turn_end(tok), tok.eos_token_id)

    def test_available_local_chatml(self):
        from transformers import AutoTokenizer
        locations = [QWEN, QWEN.parent / "Qwen3-8B"]
        if os.environ.get("BILAYER_EXTRA_TOKENIZER"):
            locations.append(Path(os.environ["BILAYER_EXTRA_TOKENIZER"]))
        for path in locations:
            if (path / "tokenizer_config.json").is_file():
                with self.subTest(tokenizer=path.name):
                    tok = configure_tokenizer(AutoTokenizer.from_pretrained(path, local_files_only=True))
                    self.compare_messages(tok)
                    print("Verified tokenizer", path.name, flush=True)

    def test_bf16_architectures_with_synthetic_tensors(self):
        import torch
        from transformers import (AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config)
        from bi_layer_agent.rollout import Turn, load_model
        from bi_layer_agent.train_grpo import _log_probs
        torch.set_num_threads(1)
        for config in (Qwen2Config, Qwen3Config, LlamaConfig):
            with self.subTest(arch=config.__name__), tempfile.TemporaryDirectory() as temp:
                tok = header_tokenizer()
                cfg = config(vocab_size=len(tok), hidden_size=32, head_dim=8, intermediate_size=48,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=256, bos_token_id=tok.bos_token_id,
                             eos_token_id=turn_end(tok))
                model = AutoModelForCausalLM.from_config(cfg)
                model.save_pretrained(temp)
                tok.save_pretrained(temp)
                actor, _ = load_model(temp, "cpu", train=True, full=True, precision="bf16")
                ref, _ = load_model(temp, "cpu", precision="bf16")
                ref.requires_grad_(False).eval()
                self.assertTrue(all(p.requires_grad and p.dtype == torch.bfloat16 for p in actor.parameters()))
                self.assertFalse(any(p.requires_grad for p in ref.parameters()))
                turn = Turn("example", [1, 4, 5, 6], [7, 8, 9])
                actor.train()
                logp = _log_probs(actor, turn, 1.)
                self.assertEqual(tuple(logp.shape), (1, 3))
                self.assertTrue(torch.isfinite(logp).all())
                (-logp.mean()).backward()
                self.assertTrue(all(p.grad is not None for p in actor.parameters()))
                self.assertTrue(all(p.grad is None for p in ref.parameters()))

    def test_sixteen_groups_one_update_and_equal_question_weight(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from bi_layer_agent import train_grpo
        from bi_layer_agent.rollout import Turn

        class Actor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scores = torch.nn.Parameter(torch.zeros(18, 4))
                self.device = torch.device("cpu")

            def forward(self, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(logits=self.scores[input_ids[:, -logits_to_keep:]])

        actor = Actor()
        optimizer = torch.optim.SGD(actor.parameters(), lr=1.)
        groups = []
        for i in range(16):
            # The last two questions have constant rewards. Offsets differ across
            # the other groups, while the within-question reward pattern is identical.
            rewards = [float(10 * i + (j % 2 if i < 14 else 0)) for j in range(8)]
            episodes = [SimpleNamespace(samples=[Turn("test", [1, i + 1], [j % 2])] * (1 + (i+j) % 3))
                        for j in range(8)]
            groups.append((episodes, rewards))
        with patch.object(train_grpo, "group_advantages", wraps=train_grpo.group_advantages) as advantage, \
                patch.object(optimizer, "step", wraps=optimizer.step) as step, \
                patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            result = train_grpo.update_batch(actor, optimizer, groups, beta=0.)
            self.assertEqual([c.args[0] for c in advantage.call_args_list], [r for _, r in groups])
            self.assertEqual(result["active_questions"], 14)
            self.assertTrue(result["updated"])
            step.assert_called_once()
            clip.assert_called_once()
            self.assertEqual(clip.call_args.args[1], 1.0)
            # Uniform logits and balanced binary rewards give +/- A / (2 * active).
            magnitude = train_grpo.group_advantages(groups[0][1])[1] / (2 * 14)
            expected = torch.zeros_like(actor.scores)
            expected[1:15, 0] = -magnitude
            expected[1:15, 1] = magnitude
            torch.testing.assert_close(actor.scores, expected)
            skipped = train_grpo.update_batch(actor, optimizer, [(e, [1.] * 8) for e, _ in groups], beta=0.)
            self.assertEqual(skipped, {"active_questions": 0, "updated": False, "loss": 0.0})
            step.assert_called_once()
            clip.assert_called_once()
            torch.testing.assert_close(actor.scores, expected)

    def test_frozen_reference_has_no_gradients_in_full_grpo(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        from bi_layer_agent.rollout import Turn
        from bi_layer_agent.train_grpo import update_group

        class SyntheticPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scores = torch.nn.Parameter(torch.zeros(8, 8))
                self.device = torch.device("cpu")

            def forward(self, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(logits=self.scores[input_ids[:, -logits_to_keep:]])

        actor = SyntheticPolicy()
        frozen = SyntheticPolicy().requires_grad_(False).eval()
        episodes = [SimpleNamespace(samples=[Turn("test", [1, 2, 3], [4 + i % 2])]) for i in range(8)]
        # The optimizer is a mock. No parameter updates occur in this gradient check.
        optimizer = Mock()
        result = update_group(actor, optimizer, episodes, [float(i % 2) for i in range(8)],
                              reference=frozen, beta=.02)
        optimizer.step.assert_called_once()
        self.assertTrue(result["updated"])
        self.assertTrue(actor.scores.grad.abs().sum() > 0)
        self.assertIsNone(frozen.scores.grad)

    def test_model_generation_stops_on_complete_action(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from bi_layer_agent.rollout import LocalPolicy
        from unittest.mock import patch
        tok = header_tokenizer()
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=300,
                          bos_token_id=tok.bos_token_id, eos_token_id=turn_end(tok))
        policy = LocalPolicy(LlamaForCausalLM(cfg), tok, max_tokens=40)
        target = "<answer>OK</answer>"
        fixed = iter(tok.encode(target + "extra", add_special_tokens=False))
        def fixed_logits(hidden):
            scores = torch.full((*hidden.shape[:-1], len(tok)), -100., dtype=hidden.dtype)
            scores[..., next(fixed)] = 1.
            return scores
        with patch.object(policy.model.lm_head, "forward", side_effect=fixed_logits):
            result = policy([{"role":"system","content":"sys"},{"role":"user","content":"Q"}])
        self.assertEqual(result.text, target)


class ScheduleTests(unittest.TestCase):
    def test_two_physical_stages_no_reused_prompt(self):
        from bi_layer_agent.train_grpo import schedule
        from bi_layer_agent.zero_leakage_audit import fingerprint, save_json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {}
            (root / "strict").mkdir()
            for stage, n in ((1, 8), (2, 20)):
                path = root / "strict" / f"cron.rl_s{stage}.jsonl"
                with path.open("w") as f:
                    for i in range(n):
                        print(json.dumps({"id": i, "question": str(i), "answer": "abc", "split": "train",
                                          "question_level": "complex" if i < 15 else "simple"}), file=f)
                files[str(path.relative_to(root))] = fingerprint(path)
            save_json(root / "zero_leakage_audit.json", {
                "status": "passed", "scope": "final", "strict_only": True, "files": files})
            plan = schedule(root, "cron", 15, 42, batch_size=1)
            self.assertEqual([stage for stage, _ in plan], [1]*6+[2]*9)
            self.assertEqual(len({q.qid for _, q in plan}), 15)
            self.assertTrue(all(q.difficulty == "hard" for _, q in plan[:6]))
            self.assertEqual(sum(q.difficulty == "hard" for _, q in plan[6:]), 6)
            path.write_text("{}\n")
            with self.assertRaises(ValueError):
                schedule(root, "cron", 15, 42, batch_size=1)

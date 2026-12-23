"""Batched generation, per-environment stopping and exact sampled-token history."""
from importlib.util import find_spec
from unittest.mock import patch
import unittest

from bi_layer_agent.hybrid_engine import HybridEngine
from bi_layer_agent.rollout import (LocalPolicy, Turn, chat_ids, configure_tokenizer, encode_action,
                                    rollout, rollout_batch, turn_end)
from tests.test_base_compatibility import header_tokenizer
from tests.test_environment import FACTS, INIT, TRACE, policy


class RepairTurnTests(unittest.TestCase):
    def test_default_budget_fits_ten_actions_and_two_retries(self):
        actions = ["bad", *TRACE[:2], "bad", TRACE[1], *TRACE[2:]]
        engine = HybridEngine(FACTS)
        env = rollout(engine, policy(actions), "Who?")
        self.assertEqual((env.turns, env.max_turns, env.answer), (12, 12, "Churchill"))
        self.assertEqual([i for i, t in enumerate(env.samples) if t.soft_error], [0, 3])
        truncated = rollout(engine, policy(actions), "Who?", max_turns=10)
        self.assertEqual(truncated.turns, 10)
        self.assertIsNone(truncated.answer)

    def test_terminal_error_is_not_a_repair(self):
        env = rollout(None, policy(["bad"] * 3), "Who?")
        self.assertTrue(env.error)
        self.assertEqual([t.soft_error for t in env.samples], [True, True, False])


def chatml_tokenizer():
    tok = header_tokenizer()
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>",
                                                           "<think>", "</think>"]})
    tok._bilayer_configured = False
    return configure_tokenizer(tok)


class Scripted:
    def __init__(self, tokenizer, waves):
        self.tokenizer = tokenizer
        self.waves = iter(waves)
        self.sizes = []

    def generate_batch(self, prompts):
        self.sizes.append(len(prompts))
        return [Turn(text, prompt, self.tokenizer.encode(text, add_special_tokens=False))
                for text, prompt in zip(next(self.waves), prompts, strict=True)]


@unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "Requires CPU PyTorch and transformers")
class BatchRolloutTests(unittest.TestCase):
    def test_repaired_row_stays_in_batch_while_sibling_finishes(self):
        tok = chatml_tokenizer()
        policy = Scripted(tok, [[INIT, "bad"], ["<answer>A</answer>", INIT], ["<answer>B</answer>"]])
        first, second = rollout_batch(None, policy, ["one", "two"], system_prompt="fixture")
        self.assertEqual(policy.sizes, [2, 2, 1])
        self.assertEqual([first.answer, second.answer], ["A", "B"])
        self.assertEqual((first.stats.soft_errors, second.stats.soft_errors, second.stats.recovered), (0, 1, 1))
        self.assertEqual([t.soft_error for t in first.samples], [False, False])
        self.assertEqual([t.soft_error for t in second.samples], [True, False, False])
        self.assertIn("bad", tok.decode(second.samples[1].prompt))
        self.assertNotIn("<error>", tok.decode(first.samples[1].prompt))
        self.assertIn("<error>", tok.decode(second.samples[1].prompt))
        self.assertEqual(second.messages[3]["role"], "user")
        self.assertIsNone(second.error)

    def test_non_roundtripping_unicode_keeps_original_action_ids(self):
        from tokenizers.normalizers import NFC
        tok = chatml_tokenizer()
        tok.backend_tokenizer.normalizer = NFC()
        # Sampling can emit an accent separately. Re-encoding composes it into é.
        def enc(text):
            return tok.encode(text, add_special_tokens=False)

        first = enc("<think>e") + enc("\u0301") + enc(INIT.removeprefix("<think>"))
        text = tok.decode(first, clean_up_tokenization_spaces=False)
        self.assertIn("e\u0301", text)
        self.assertEqual(encode_action(text, tok), enc(text))

        class SampledPolicy:
            tokenizer = tok
            actions = iter([first, enc("<answer>A</answer>")])

            def generate_batch(self, prompts):
                ids = next(self.actions)
                return [Turn(tok.decode(ids, clean_up_tokenization_spaces=False), prompt, ids)
                        for prompt in prompts]

        env = rollout(None, SampledPolicy(), "Who?", system_prompt="fixture")
        self.assertIsNone(env.error)
        self.assertEqual(env.answer, "A")
        prefix = env.samples[0].prompt + first
        self.assertEqual(env.samples[1].prompt[:len(prefix)], prefix)

    def test_active_rows_preserve_order_and_isolate_protocol_errors(self):
        tok = chatml_tokenizer()
        questions = [f"Question {i//8}" for i in range(128)]
        first = ["invalid" if i % 8 == 0 else INIT for i in range(128)]
        second = [f"<answer>{i}</answer>" for i in range(128) if i % 8]
        policy = Scripted(tok, [first, second])
        envs = rollout_batch(None, policy, questions, hints=["test hint"] * 128,
                             system_prompt="fixture", max_retries=0)
        self.assertEqual(policy.sizes, [128, 112])
        self.assertEqual([env.question for env in envs], questions)
        self.assertEqual(len({id(env.graph) for env in envs if env.graph is not None}), 112)
        for i, env in enumerate(envs):
            self.assertIn("AnswerFormatHint: test hint", tok.decode(env.samples[0].prompt))
            self.assertEqual(env.stats.context_tokens, [len(t.prompt) for t in env.samples])
            if not i % 8:
                self.assertTrue(env.error)
                self.assertIsNone(env.answer)
                self.assertEqual(env.turns, 1)
            else:
                self.assertIsNone(env.error)
                self.assertEqual(env.answer, str(i))

    def test_history_keeps_sampled_ids_and_template_across_retrieval_and_evolution(self):
        for tok in (header_tokenizer(), chatml_tokenizer()):
            policy = Scripted(tok, [[action] for action in TRACE])
            # A round trip through encode_action could fail on exploratory text.
            with patch("bi_layer_agent.rollout.encode_action", side_effect=ValueError("Delimiter encoding changed action text")):
                env = rollout(HybridEngine(FACTS), policy, "Who immediately preceded Attlee?", system_prompt="fixture")
            self.assertIsNone(env.error)
            self.assertEqual(env.answer, "Churchill")
            for i, turn in enumerate(env.samples):
                expected = chat_ids(tok, env.messages[:2 + 2*i], spell_tags=False)
                self.assertEqual(turn.prompt, expected)
                prefix = turn.prompt + turn.completion
                sequence = env.samples[-1].prompt + env.samples[-1].completion
                self.assertEqual(sequence[:len(prefix)], prefix)

    def test_text_only_fallback_does_not_weaken_sft_roundtrip_check(self):
        tok = chatml_tokenizer()
        messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": INIT},
                    {"role": "user", "content": "Observation"}]
        policy = LocalPolicy(None, tok)
        expected = chat_ids(tok, messages, spell_tags=False)
        with patch.object(tok, "decode", return_value="changed text"), \
                patch.object(policy, "generate_batch", return_value=[Turn("bad", expected, [1])]) as generate:
            self.assertEqual(encode_action(INIT, tok), tok.encode(INIT, add_special_tokens=False))
            from bi_layer_agent.train_sft import masked_turns
            from bi_layer_agent.prompts import SYSTEM_PROMPT
            sample = {"prompt_variant": "standard", "messages": [
                dict(role="system", content=SYSTEM_PROMPT, loss_mask=0),
                dict(role="user", content="Q", loss_mask=0),
                dict(role="assistant", content=INIT, loss_mask=1)]}
            with self.assertRaisesRegex(ValueError, "supervised SFT action"):
                list(masked_turns(sample, tok))
            self.assertEqual(policy(messages).prompt, expected)
            generate.assert_called_once_with([expected])

    def test_hf_microbatches_restore_input_order(self):
        policy = LocalPolicy(None, header_tokenizer(), batch_size=2)
        prompts = [[1, 2, 3], [4], [5, 6], [7], [8, 9, 10, 11]]
        with patch.object(policy, "_generate", side_effect=lambda batch: [Turn("", p, [0]) for p in batch]) as gen:
            self.assertEqual([t.prompt for t in policy.generate_batch(prompts)], prompts)
            self.assertEqual([len(c.args[0]) for c in gen.call_args_list], [2, 2, 1])

    def test_hf_left_padding_stop_strings_and_real_eos(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        tok = header_tokenizer()
        eos = tok.eos_token_id
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                          bos_token_id=tok.bos_token_id, eos_token_id=[eos, turn_end(tok)])
        model = LlamaForCausalLM(cfg)
        policy = LocalPolicy(model, tok, max_tokens=60, batch_size=3)
        # The first prompt includes a real token identical to the padding ID.
        prompts = [[2, eos, 4], [1], [5, 6]]
        short = tok.encode("<answer>A</answer>", add_special_tokens=False)
        early_eos = tok.encode("bad", add_special_tokens=False) + [eos]
        long = tok.encode("<answer>longer</answer>", add_special_tokens=False)
        scripted = [iter(ids) for ids in (short, early_eos, long)]

        def fixed_logits(hidden):
            scores = torch.full((*hidden.shape[:-1], len(tok)), -100., dtype=hidden.dtype)
            for i, script in enumerate(scripted):
                scores[i, :, next(script, eos)] = 1.
            return scores

        with patch.object(model.lm_head, "forward", side_effect=fixed_logits), \
                patch.object(model, "generate", wraps=model.generate) as generate:
            results = policy.generate_batch(prompts)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(generate.call_args.kwargs["attention_mask"].tolist(), [[0, 0, 1], [0, 1, 1], [1, 1, 1]])
        self.assertEqual([t.prompt for t in results], prompts)
        self.assertEqual([t.completion for t in results], [long, short, early_eos])
        self.assertEqual([t.text for t in results], ["<answer>longer</answer>", "<answer>A</answer>", "bad"])

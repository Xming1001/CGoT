"""Check merged trajectories against the original independent turn objective."""
from copy import deepcopy
from importlib.util import find_spec
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

from bi_layer_agent import train_grpo as grpo
from bi_layer_agent.rollout import Turn
from bi_layer_agent.vllm_policy import VllmPolicy, select_backend


def episode(seed, lengths):
    history = [1, seed + 1, 2]
    samples = []
    for i, n in enumerate(lengths):
        action = [4 + (seed + i + j) % 21 for j in range(n)]
        samples.append(Turn("sample", history, action))
        history = history + action + [31, 32, 33, 34]  # environment and role tokens
    return SimpleNamespace(samples=samples)


def networks(family="qwen3"):
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config
    cls = {"qwen2": Qwen2Config, "qwen3": Qwen3Config, "llama": LlamaConfig}[family]
    config = cls(vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                 num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                 max_position_embeddings=1024, attention_dropout=0.0)
    model = AutoModelForCausalLM.from_config(config)
    reference = AutoModelForCausalLM.from_config(config).requires_grad_(False).eval()
    return model, reference


def per_turn_loss(actor, ref, groups, beta=0.02, temperature=1.0):
    """Independent baseline, including the old-policy forward and per-turn means."""
    import torch
    algo = grpo._verl()
    active = sum(max(r) != min(r) for _, r in groups)
    value = 0.
    for episodes, rewards in groups:
        adv = grpo.group_advantages(rewards)
        if not any(adv):
            continue
        for trace, a in zip(episodes, adv, strict=True):
            valid = [t for t in trace.samples if not t.soft_error]
            for t in valid:
                with torch.no_grad():
                    old = grpo._log_probs(actor.eval(), t, temperature)
                    frozen = grpo._log_probs(ref, t, temperature)
                logp = grpo._log_probs(actor.train(), t, temperature)
                pg = algo.compute_policy_loss(old, logp, torch.full_like(logp, a),
                                              torch.ones_like(logp), 0.2)[0]
                kl = algo.kl_penalty(logp, frozen, "low_var_kl").mean()
                loss = (pg + beta * kl) / (active * len(episodes) * len(valid))
                loss.backward()
                value += loss.item()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
    return value


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "Requires CPU PyTorch")
class MergedLossTests(unittest.TestCase):
    def test_soft_errors_are_context_only_for_both_advantage_signs(self):
        import torch
        traces = [episode(i, [2, 3, 1]) for i in range(2)]
        for trace in traces:
            trace.samples[1].soft_error = True
        groups = [(traces, [1., 0.])]
        rows, active = grpo._sequences(groups, 1)
        self.assertEqual((len(rows), active), (2, 1))
        for row, trace in zip(rows, traces, strict=True):
            self.assertEqual(row.ids, trace.samples[-1].prompt + trace.samples[-1].completion)
            self.assertEqual(row.actions, [(3, 5), (16, 17)])
            self.assertEqual(row.turn_weight, .25)
        _, _, _, pos, _, adv, weights = grpo._action_tensors(rows, "cpu")
        self.assertEqual(pos.tolist(), [2, 3, 15] * 2)
        self.assertTrue((adv[:3] > 0).all() and (adv[3:] < 0).all())
        self.assertAlmostEqual(float(weights.sum()), 1.)

        # Check the policy and reference terms against per-turn gradients
        # with only the first and last actions supervised.
        model, ref = networks()
        baseline = deepcopy(model)
        expected = per_turn_loss(baseline, ref, groups, beta=.05)
        result = grpo.update_batch(model, Mock(), groups, reference=ref, beta=.05)
        self.assertAlmostEqual(result["loss"], expected, places=6)
        for a, b in zip(baseline.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)

    def test_fully_masked_or_empty_actions_skip_update(self):
        trace = episode(1, [2, 0])
        trace.samples[0].soft_error = True
        trace.error = "No remaining generation context"
        groups = [([trace, trace], [1., 0.])]
        self.assertEqual(grpo._sequences(groups, 1), ([], 0))
        optimizer = Mock()
        self.assertFalse(grpo.update_batch(Mock(), optimizer, groups)["updated"])
        optimizer.step.assert_not_called()

    def test_action_ranges_merge_exact_prefixes_and_split_retokenized_history(self):
        trace = episode(2, [2, 3, 1])
        other = deepcopy(trace)
        other.samples[-1].prompt[2] = 7
        groups = [([trace, other], [0., 1.])]
        rows, active = grpo._sequences(groups, 1)
        self.assertEqual((active, len(rows)), (1, 3))
        self.assertIn([(3, 5), (9, 12), (16, 17)], [s.actions for s in rows])
        x, mask, r, pos, targets, _, weights = grpo._action_tensors(rows, "cpu")
        self.assertEqual(targets.numel(), 12)
        self.assertTrue(all(t < 31 for t in targets.tolist()))
        self.assertTrue(mask[r, pos].all())
        self.assertAlmostEqual(float(weights.sum()), 1., places=6)
        self.assertEqual(x.shape[0], 3)

    def test_merged_matches_per_turn_loss_gradients_and_forward_counts(self):
        import torch
        groups = [([episode(j, [1 + j % 3, 3, 2][:1 + j % 3]) for j in range(8)],
                   [float((j + i) % 3) for j in range(8)] if i < 2 else [1.] * 8) for i in range(3)]
        for family in ("qwen3", "qwen2", "llama"):
            with self.subTest(family=family):
                torch.manual_seed(43)
                model, ref = networks(family)
                original = deepcopy(model)
                baseline = per_turn_loss(original, ref, groups, beta=.05, temperature=.8)
                with patch.object(model.model, "forward", wraps=model.model.forward) as actor_calls, \
                        patch.object(ref.model, "forward", wraps=ref.model.forward) as ref_calls:
                    result = grpo.update_batch(model, Mock(), groups, temperature=.8, beta=.05, reference=ref,
                                                micro_batch_size=4, ref_batch_size=8)
                    self.assertEqual((actor_calls.call_count, ref_calls.call_count), (4, 2))
                self.assertEqual(result["active_questions"], 2)
                self.assertAlmostEqual(result["loss"], baseline, places=6)
                for a, b in zip(original.parameters(), model.parameters(), strict=True):
                    torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)
                self.assertTrue(all(p.grad is None for p in ref.parameters()))

    def test_multiple_passes_and_dropout_keep_separate_old_policy(self):
        import torch
        model, _ = networks()
        group = [([episode(1, [2, 1]), episode(2, [3])], [1., 0.])]
        with patch.object(model.model, "forward", wraps=model.model.forward) as calls:
            grpo.update_batch(model, Mock(), group, passes=2, beta=0)
            self.assertEqual(calls.call_count, 3)
            model.dropout = torch.nn.Dropout(.1)
            calls.reset_mock()
            grpo.update_batch(model, Mock(), group, beta=0)
            self.assertEqual(calls.call_count, 2)

    def test_sparse_vocab_projection_and_checkpointed_backward(self):
        import torch
        model, _ = networks()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        seq = episode(3, [270, 256])
        rows, _ = grpo._sequences([([seq, episode(5, [1])], [0., 1.])], 1)
        data = grpo._action_tensors(rows[-1:], model.device)
        with torch.no_grad():
            expected = torch.cat([grpo._log_probs(model.eval(), t, 1.).flatten() for t in seq.samples])
        seen = []
        model.lm_head.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
        logp = grpo._action_log_probs(model.train(), data, 1.)
        self.assertEqual(seen, [512, 14])
        torch.testing.assert_close(logp, expected, rtol=1e-5, atol=1e-6)
        (-logp.mean()).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


class VllmSamplingTests(unittest.TestCase):
    @patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": ""})
    def test_backend_selection(self):
        with patch("bi_layer_agent.vllm_policy.version", return_value="0.11.0"):
            self.assertEqual(select_backend("auto", "cuda:0", True), "vllm")
            self.assertEqual(select_backend("auto", "cuda:0", False), "hf")
            self.assertEqual(select_backend("auto", "cpu", True), "hf")
            with self.assertRaises(ValueError):
                select_backend("vllm", "cpu", True)
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,expandable_segments:True"
            self.assertEqual(select_backend("auto", "cuda:0", True), "hf")
            with self.assertRaisesRegex(ValueError, "expandable_segments"):
                select_backend("vllm", "cuda:0", True)

    def test_weight_sync_sleep_wake_and_ordered_completion_ids(self):
        policy = object.__new__(VllmPolicy)
        policy.tokenizer = Mock()
        policy.tokenizer.decode.side_effect = lambda ids, **k: str(ids)
        policy.limit, policy.ends, policy.params, policy.sleeping = 32, {99}, object(), False
        policy.engine, actor, target = Mock(), Mock(), Mock()
        events = []
        policy.engine.sleep.side_effect = lambda level: events.append(("sleep", level))
        policy.engine.wake_up.side_effect = lambda tags: events.append(tags[0])
        policy.engine.apply_model.side_effect = lambda func: [func(target)]
        target.named_parameters.return_value = [("w", None)]
        def load(items):
            events.append(("sync", dict(items)["w"]))
            return {"w"}
        target.load_weights.side_effect = load
        actor.state_dict.side_effect = [{"w": 1}, {"w": 2}, {"w": 3}]
        policy.engine.generate.return_value = [
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[12, 99])]),
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[17])])]
        with policy.sampling(actor):
            out = policy.generate_batch([[1], list(range(32)), [2]])
            self.assertEqual([t.completion for t in out], [[12, 99], [], [17]])
            self.assertEqual([t.text for t in out], ["[12]", "", "[17]"])
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with policy.sampling(actor):
                raise RuntimeError("fixture")
        self.assertEqual(events, [("sync", 1), ("sleep", 2), "weights", ("sync", 2),
                                  "kv_cache", ("sleep", 2)])
        target.named_parameters.return_value = [("missing", None)]
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            with policy.sampling(actor):
                self.fail("Must not sample stale weights")

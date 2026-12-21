"""Exercise device selection and real CPU FAISS with synthetic E5 activations."""
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bi_layer_agent.hybrid_engine import VocabGrounder


@unittest.skipUnless(all(find_spec(name) for name in ("torch", "transformers", "faiss")),
                     "Requires PyTorch, transformers and FAISS")
class E5DeviceTests(unittest.TestCase):
    def test_device_and_cache_shared_by_both_vocabularies(self):
        import numpy as np
        import torch

        class Batch(dict):
            def to(self, device):
                visits.append(str(device))
                return self

        for requested, available, bf16, target, dtype in (
            ("auto", True, True, "cuda", torch.bfloat16),
            ("cuda:1", True, False, "cuda:1", torch.float32),
            ("auto", False, False, "cpu", torch.float32),
            ("cpu", True, True, "cpu", torch.float32),
        ):
            visits = []
            tokenizer = Mock(return_value=Batch(attention_mask=torch.tensor([[1, 0]])))
            hidden = torch.tensor([[[3, 4], [100, 0]]], dtype=dtype)
            model = Mock(return_value=SimpleNamespace(last_hidden_state=hidden))
            model.config.hidden_size = 2
            model.to.return_value = model.eval.return_value = model
            with self.subTest(requested=requested, available=available), \
                    patch("transformers.AutoModel.from_pretrained", return_value=model), \
                    patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                    patch.object(torch.cuda, "device", return_value=nullcontext()), \
                    patch.object(torch.cuda, "is_available", return_value=available), \
                    patch.object(torch.cuda, "is_bf16_supported", return_value=bf16), \
                    patch.object(torch.cuda, "empty_cache"):
                grounder = VocabGrounder(["A"], ["R"], model_name="fixture", device=requested)
                encoder = grounder.entities.encoder
                self.assertIs(encoder, grounder.relations.encoder)
                self.assertEqual(grounder.ground_entity("X")[0][0], "A")
                self.assertEqual(grounder.rank_relations("X", {"R"})[0][0], "R")
                self.assertEqual(grounder.rank_relations("unused", set()), [])
                model.to.assert_called_once_with(torch.device(target), dtype=dtype)
                model.cpu.assert_not_called()
                self.assertEqual(visits, [target] * 3)  # Two passages and one shared query.
                self.assertEqual(encoder.query.cache_info(), (1, 1, 131072, 1))
                vector = encoder.query("X")
                self.assertEqual(vector.dtype, np.float32)
                self.assertTrue(vector.flags.owndata)
                np.testing.assert_allclose(vector, [[0.6, 0.8]], atol=1e-6)

"""Exercise quantization math, dispatch and cache isolation without CUDA."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from molmo2_efficiency import cuda_graph, fp8


class FP8Tests(unittest.TestCase):
    def test_scaled_mm_layout_padding_and_bias(self):
        weights = torch.linspace(-2, 2, 32).to(torch.bfloat16).reshape(2, 16)
        inputs = torch.linspace(-1, 1, 48).to(torch.bfloat16).reshape(1, 3, 16)
        bias = torch.tensor([.125, -.25], dtype=torch.bfloat16)
        packed, weight_scale = fp8.fp8_pack(weights)

        def fake_scaled_mm(a, b, *, scale_a, scale_b, out_dtype):
            self.assertEqual(a.dtype, torch.float8_e4m3fn)
            self.assertEqual(a.shape, (16, 16))
            self.assertEqual(b.stride(), (1, 16))
            self.assertTrue(torch.count_nonzero(a[3:].float()) == 0)
            self.assertEqual(out_dtype, torch.bfloat16)
            return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

        with patch.object(torch, "_scaled_mm", side_effect=fake_scaled_mm):
            result = fp8.fp8_forward(inputs, packed, weight_scale, bias)
        self.assertEqual(result.shape, (1, 3, 2))
        torch.testing.assert_close(result, torch.nn.functional.linear(inputs, weights, bias),
                                   atol=.08, rtol=.05)
        zero_pack, zero_scale = fp8.fp8_pack(torch.zeros_like(weights))
        self.assertGreater(zero_scale.item(), 0)
        self.assertTrue(torch.equal(zero_pack.float(), torch.zeros_like(weights).float()))

    def test_fp8_is_scoped_to_prefill_and_restores_on_error(self):
        layer = torch.nn.Linear(2, 2, bias=False)
        original = layer.forward
        backend = object.__new__(fp8.FP8Backend)
        backend.m = object()
        backend.active, backend.original, backend.quant = False, [], []
        x = torch.ones(1, 2)
        backend.patch(layer, lambda z: z + 10)
        torch.testing.assert_close(layer(x), original(x))

        def prefill(model, prompt):
            self.assertTrue(backend.active)
            return layer(prompt)

        with patch.object(fp8, "prefill", prefill):
            y, path = backend.run(x)
        self.assertEqual(path, "mlp_fp8")
        torch.testing.assert_close(y, x + 10)
        with patch.object(fp8, "prefill", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                backend.run(x)
        self.assertFalse(backend.active)
        backend.close()
        self.assertEqual(layer.forward, original)

    def test_insufficient_fp8_memory_leaves_weights_untouched(self):
        blocks = [SimpleNamespace(mlp=SimpleNamespace(
            ff_proj=torch.nn.Linear(2560, 19456, bias=False, device="meta", dtype=torch.bfloat16),
            ff_out=torch.nn.Linear(9728, 2560, bias=False, device="meta", dtype=torch.bfloat16)))
                  for _ in range(36)]
        model = SimpleNamespace(device=torch.device("cuda:0"),
                                model=SimpleNamespace(transformer=SimpleNamespace(blocks=blocks)))
        with (patch.object(fp8, "release_cache"),
              patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
              patch.object(fp8, "memory", return_value={"free_gib": 3.6}),
              patch.object(fp8, "fp8_pack") as pack):
            with self.assertRaisesRegex(fp8.MemoryBudget, "separate FP8"):
                fp8.FP8Backend(model, 1.25)
        pack.assert_not_called()


class GraphTests(unittest.TestCase):
    def test_exact_shape_replay_owns_logits_and_kv(self):
        class FakeCache:
            def __init__(self):
                self.layers = []

            def update(self, keys, values, index):
                assert index == len(self.layers)
                self.layers.append(SimpleNamespace(keys=keys, values=values))

        modules = ModuleType("transformers.cache_utils")
        modules.DynamicCache = FakeCache
        backend = object.__new__(cuda_graph.GraphBackend)
        c = dict(x=torch.ones(1, 2, 4), pos=torch.tensor([[0, 3]]),
                 mask=torch.ones(1, 2), types=torch.zeros(1, 2), ids=torch.ones(1, 2))
        static = {k: v.clone() for k, v in c.items()}
        captured = SimpleNamespace(logits=torch.empty(1, 1, 4),
                                   past_key_values=SimpleNamespace(layers=[
                                       SimpleNamespace(keys=torch.empty(1, 1, 2, 4),
                                                       values=torch.empty(1, 1, 2, 4))
                                       for _ in range(36)
                                   ]))

        def replay():
            captured.logits.fill_(static["x"][0, 0, 0])
            for layer in captured.past_key_values.layers:
                layer.keys.fill_(static["pos"][0, -1])
                layer.values.fill_(static["x"][0, 0, 0])

        backend.graphs = {2: (static, SimpleNamespace(replay=replay), captured)}
        with patch.dict(sys.modules, {"transformers.cache_utils": modules}):
            one, path = backend.run(c)
            self.assertEqual(path, "mlp_fp8+graph")
            later = {**c, "x": c["x"] * 3, "pos": torch.tensor([[0, 8]])}
            two, _ = backend.run(later)
            self.assertEqual(one.logits[0, 0, 0].item(), 1)
            self.assertEqual(two.logits[0, 0, 0].item(), 3)
            for left, right in zip(one.past_key_values.layers, two.past_key_values.layers, strict=True):
                self.assertTrue(torch.all(left.keys == 3))
                self.assertTrue(torch.all(right.keys == 8))
                self.assertTrue(torch.all(left.values == 1))
            with self.assertRaisesRegex(ValueError, "layout"):
                backend.run({**c, "types": c["types"].to(torch.long)})
        with patch.object(backend, "raw", return_value="eager FP8") as raw:
            missed, path = backend.run({"x": torch.ones(1, 3, 4)})
            self.assertEqual((missed, path), ("eager FP8", "mlp_fp8:uncaptured"))
            raw.assert_called_once()

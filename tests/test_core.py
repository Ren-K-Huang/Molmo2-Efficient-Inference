"""CPU tests for the BF16 pipeline interfaces. No model download required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from molmo2_efficiency import generation, model_adapter, pipeline, predictor
from molmo2_efficiency.geometry import GeometryCache, fourier64, map_tokens
from molmo2_efficiency.pruning import compact_gpu, k_for, top, unchanged


def example_inputs():
    return {
        "input_ids": torch.tensor([[10, 99, 11, 99, 12]]),
        "attention_mask": torch.ones((1, 5), dtype=torch.long),
        "token_type_ids": torch.tensor([[0, 1, 0, 1, 0]]),
        "image_grids": torch.tensor([[1, 1, 1, 1]]),
        "image_num_crops": torch.tensor([2]),
        "image_token_pooling": torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]),
    }


def processor_geometry():
    return SimpleNamespace(patch_size=2, overlap_margins=(0, 0), pooling_size=(2, 2),
                           size={"height": 4, "width": 4})


def output_with_cache(length, token, cache=None):
    shape = (1, 1, length, 2)
    layer = SimpleNamespace(keys=torch.empty(shape), values=torch.empty(shape))
    if cache is None:
        cache = SimpleNamespace()
    cache.get_seq_length = lambda: length
    cache.layers = [layer] * 36
    logits = torch.zeros((1, 1, 10))
    logits[0, 0, token] = 1
    return SimpleNamespace(logits=logits, past_key_values=cache)


class FakeDecoder:
    def __init__(self, tokens):
        self.tokens = iter(tokens)
        self.calls = []
        self.generation_config = SimpleNamespace(eos_token_id=[8, 9])

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        n = kwargs["cache_position"][-1].item() + 1
        return output_with_cache(n, next(self.tokens), kwargs.get("past_key_values"))


class PruningTests(unittest.TestCase):
    def test_half_up_and_minimum(self):
        self.assertEqual([k_for(725, p) for p in (100, 40, 30, 20, 10)],
                         [725, 290, 218, 145, 73])
        self.assertEqual(k_for(1, 1), 1)

    def test_ties_prefer_earlier_token_and_sequence_order(self):
        scores = torch.tensor([3.0, 0.0, 5.0, 3.0, 3.0])
        self.assertEqual(top(scores, 3).tolist(), [0, 2, 3])

    def test_physical_compaction_preserves_nonvisual_and_original_position(self):
        data = example_inputs()
        x = torch.arange(20).view(1, 5, 4)
        c = compact_gpu(data, x, torch.tensor([1, 3]), torch.tensor([1]), torch.tensor([0, 2, 4]))
        self.assertEqual(c["ids"].tolist(), [[10, 11, 99, 12]])
        self.assertEqual(c["types"].tolist(), [[0, 0, 1, 0]])
        self.assertEqual(c["mask"].tolist(), [[1, 1, 1, 1]])
        self.assertEqual(c["pos"].tolist(), [[0, 2, 3, 4]])
        self.assertEqual(c["p"], 5)
        torch.testing.assert_close(c["x"], x[:, [0, 2, 3, 4]])

    def test_full_path_reuses_embeddings(self):
        data = example_inputs()
        x = torch.zeros((1, 5, 4))
        c = unchanged(data, x)
        self.assertIs(c["x"], x)
        self.assertIs(c["ids"], data["input_ids"])
        self.assertEqual(c["pos"].tolist(), [[0, 1, 2, 3, 4]])


class GeometryTests(unittest.TestCase):
    def test_geometry_and_cache(self):
        data = example_inputs()
        ip = processor_geometry()
        mapping = map_tokens(ip, data)
        self.assertEqual(mapping["crop_ids"].tolist(), [[0] * 4, [1] * 4])
        self.assertEqual(mapping["view"].tolist(), [0, 1])
        self.assertEqual(mapping["xy"].tolist(), [[0.5, 0.5], [0.5, 0.5]])
        cache = GeometryCache()
        one = cache.get(ip, data, torch.device("cpu"))
        self.assertIs(one, cache.get(ip, example_inputs(), torch.device("cpu")))
        torch.testing.assert_close(one[1], fourier64(mapping["xy"][None]))
        self.assertEqual(one[1].shape, (1, 2, 64))

    def test_fourier_order_and_padding(self):
        actual = fourier64(torch.tensor([[[0.25, 0.5]]]))
        torch.testing.assert_close(actual[0, 0, :20], torch.tensor([0., 1.] * 10))
        torch.testing.assert_close(actual[0, 0, 20:22], torch.tensor([1., 0.]), atol=1e-7, rtol=0)
        torch.testing.assert_close(actual[0, 0, 40:42], torch.full((2,), 2 ** -0.5))
        self.assertEqual(actual[0, 0, -4:].tolist(), [0.] * 4)

    def test_invalid_pool_permutation(self):
        data = example_inputs()
        data["image_token_pooling"][1] = torch.tensor([5, 4, 6, 7])
        with self.assertRaisesRegex(ValueError, "permutation"):
            map_tokens(processor_geometry(), data)


class PredictorTests(unittest.TestCase):
    def test_fast_reference_scores_and_state_schema(self):
        torch.manual_seed(7)
        net = predictor.Predictor4B().eval()
        self.assertEqual(net.main[1].weight.shape, (512, 1602))
        self.assertEqual(net.aux[1].weight.shape, (128, 514))
        self.assertEqual(set(dict(net.named_children())), {"main", "aux", "vision", "question"})
        with torch.no_grad():
            for length in (1, 7, 19):
                v, q = torch.randn(15, 2560).bfloat16(), torch.randn(1, length, 2560).bfloat16()
                xy = torch.rand(15, 2)
                fast = predictor.fast_scores(net, v, q, fourier64(xy[None]))
                ref = predictor.ref_scores(net, v, q, xy)
                torch.testing.assert_close(fast, ref, atol=1e-6, rtol=1e-6)
                for rate in (40, 30, 20, 10):
                    self.assertTrue(torch.equal(top(fast, k_for(15, rate)), top(ref, k_for(15, rate))))

    def test_unpinned_checkpoint_is_rejected_before_deserialization(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            path.write_bytes(b"not the original checkpoint")
            with patch.object(torch, "load") as load:
                with self.assertRaisesRegex(ValueError, "original V4J"):
                    predictor.load_v4j(path, "cpu")
                load.assert_not_called()

    def test_checkpoint_schema_strict_loading_and_freeze(self):
        source = predictor.Predictor4B()
        pack = dict(run=predictor.CHECKPOINT_RUN, epoch=1, model=source.state_dict())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            torch.save(pack, path)
            with patch.object(predictor, "CHECKPOINT_SHA256", predictor.hashfile(path)):
                loaded = predictor.load_v4j(path, "cpu")
            self.assertFalse(loaded.training)
            for name, param in loaded.named_parameters():
                self.assertFalse(param.requires_grad)
                self.assertEqual(param.dtype, torch.float32)
                torch.testing.assert_close(param, source.state_dict()[name], rtol=0, atol=0)
            del pack["model"]["aux.1.weight"]
            torch.save(pack, path)
            with patch.object(predictor, "CHECKPOINT_SHA256", predictor.hashfile(path)):
                with self.assertRaisesRegex(RuntimeError, "Missing key"):
                    predictor.load_v4j(path, "cpu")


class GenerationTests(unittest.TestCase):
    def compact(self):
        data = example_inputs()
        return compact_gpu(data, torch.zeros(1, 5, 4), torch.tensor([1, 3]),
                           torch.tensor([1]), torch.tensor([0, 2, 4]))

    def test_prefill_and_decode_use_two_position_sequences(self):
        c = self.compact()
        model = FakeDecoder([1, 3, 8])
        output = generation.prefill(model, c)
        self.assertEqual(model.calls[0]["cache_position"].tolist(), [0, 1, 2, 3])
        self.assertIs(model.calls[0]["token_type_ids"], c["types"])
        self.assertIs(model.calls[0]["attention_mask"], c["mask"])
        self.assertEqual(model.calls[0]["position_ids"].tolist(), [[0, 2, 3, 4]])
        token = output.logits[:, -1].argmax(-1)
        ids, kv = generation.generate_after(model, c, output, token, 1)
        self.assertEqual((ids, kv), ([1, 3, 8], 6))
        self.assertEqual([call["cache_position"].tolist() for call in model.calls[1:]], [[4], [5]])
        self.assertEqual([call["position_ids"].tolist() for call in model.calls[1:]], [[[5]], [[6]]])
        self.assertEqual([call["attention_mask"].shape[-1] for call in model.calls[1:]], [5, 6])

    def test_immediate_eos_skips_decode(self):
        c = self.compact()
        model = FakeDecoder([9])
        out = generation.prefill(model, c)
        self.assertEqual(generation.generate_after(model, c, out, torch.tensor([9]), 9), ([9], 4))
        self.assertEqual(len(model.calls), 1)

    def test_fail_on_per_layer_kv_drift(self):
        out = output_with_cache(4, 0)
        out.past_key_values.layers[0] = SimpleNamespace(keys=torch.empty(1, 3, 2),
                                                        values=torch.empty(1, 4, 2))
        with self.assertRaisesRegex(ValueError, "per-layer"):
            generation.verify_cache(out, 4)


class AdapterPipelineTests(unittest.TestCase):
    def test_exact_prompt_and_rgb(self):
        def chat_template(messages, **kwargs):
            self.assertEqual(kwargs, dict(tokenize=True, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True))
            self.assertEqual(messages[0]["role"], "user")
            text, image = messages[0]["content"]
            self.assertEqual(text["text"], "What?\nAnswer the question using a single word or phrase.")
            self.assertEqual(image["image"].mode, "RGB")
            return example_inputs()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("L", (10, 10)).save(path)
            self.assertIn("input_ids", model_adapter.build_prompt(
                SimpleNamespace(apply_chat_template=chat_template), path, "What?"))

    def test_rejects_padding(self):
        inputs = example_inputs()
        inputs["attention_mask"][0, 4] = 0
        with self.assertRaisesRegex(ValueError, "unpadded"):
            model_adapter.normalize_inputs(inputs, torch.device("cpu"))

    def test_one_vision_pass_across_rates_and_native_bypass(self):
        decoder = FakeDecoder([9] * 3)
        decoder.device = torch.device("cpu")
        decoder.config = SimpleNamespace(image_patch_id=99)
        proc = SimpleNamespace(image_processor=processor_geometry(),
                               tokenizer=SimpleNamespace(decode=lambda ids, **_: str(ids)))
        runner = pipeline.Pipeline(decoder, proc, object())
        x, v = torch.zeros(1, 5, 2560), torch.zeros(2, 2560)
        with (patch.object(pipeline, "build_prompt", return_value=example_inputs()),
              patch.object(pipeline, "visual_embeddings", return_value=(x, v)) as vision,
              patch.object(pipeline, "question_embeddings") as question,
              patch.object(pipeline, "fast_scores", return_value=torch.tensor([0., 1.])) as scores):
            native = runner.run("dummy", "Where?")
            self.assertEqual((native["K"], native["prefill_kv"], native["ids"]), (2, 5, [9]))
            question.assert_not_called()
            scores.assert_not_called()
            vision.reset_mock()
            batch = runner.prepare("dummy", "Where?", [100, 40, 10])
            self.assertEqual(batch[40][1]["keep_ordinals"], [1])
            self.assertEqual(batch[10][0]["pos"].tolist(), [[0, 2, 3, 4]])
            vision.assert_called_once()
            question.assert_called_once()
            scores.assert_called_once()

    def test_invalid_rates_or_missing_weight_fail_before_model(self):
        runner = pipeline.Pipeline(None, None)
        with self.assertRaisesRegex(ValueError, "unique integer"):
            runner.prepare("dummy", "Where?", [100, 100])
        with self.assertRaisesRegex(ValueError, "original V4J"):
            runner.prepare("dummy", "Where?", [40])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

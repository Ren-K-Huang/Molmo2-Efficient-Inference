"""Compose the verified single-image BF16 inference stages."""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import torch

from ._integrity import check, digest
from .generation import MAX_NEW_TOKENS, generate_after, prefill, verify_cache
from .geometry import GeometryCache
from .model_adapter import (
    HIDDEN_SIZE, build_prompt, load_model, normalize_inputs, question_embeddings, visual_embeddings,
)
from .predictor import Predictor4B, fast_scores, load_v4j
from .pruning import CompactPrompt, compact_gpu, k_for, top, unchanged


class Pipeline:
    """One frozen Molmo2 instance, optionally with the original V4J predictor."""

    def __init__(self, model, processor, predictor: Predictor4B | None = None):
        self.model = model
        self.processor = processor
        self.predictor = predictor
        self.geometry = GeometryCache()

    @classmethod
    def from_local(cls, model_dir: str | Path, weight: str | Path | None = None,
                   device_index: int = 0):
        model, processor = load_model(model_dir, device_index)
        predictor = load_v4j(weight, model.device) if weight is not None else None
        return cls(model, processor, predictor)

    @torch.inference_mode()
    def prepare(self, image: str | Path, question: str, rates: Sequence[int], *, timed: bool = False
                ) -> dict[int, tuple[CompactPrompt, dict]]:
        """Share vision across requested budgets for one QA. Return prompt and audit metadata."""
        rates = tuple(rates)
        check(bool(rates) and all(type(rate) is int and 1 <= rate <= 100 for rate in rates)
              and len(set(rates)) == len(rates), "Use unique integer retention rates in 1..100")
        prune = any(rate < 100 for rate in rates)
        check(not prune or self.predictor is not None, "Pass the original V4J weight for pruning")
        model, processor = self.model, self.processor
        device = model.device

        cpu = build_prompt(processor, image, question)
        patch = cpu["input_ids"][0].eq(model.config.image_patch_id)
        visual_cpu = patch.nonzero().flatten()
        n = visual_cpu.numel()
        gh, gw, lh, lw = cpu["image_grids"][0].tolist()
        ng = gh * gw
        check(n == ng + lh * lw and n > ng > 0, "Unexpected visual layout")
        prompt = normalize_inputs(cpu, device)
        x, v = visual_embeddings(model, prompt)
        check(v.shape == (n, HIDDEN_SIZE), "Visual embedding alignment mismatch")

        selector_ms = 0.0
        if timed:
            torch.cuda.synchronize(device)
        if prune:
            if timed:
                selector_start = perf_counter()
            q = question_embeddings(model, processor, question)
            visual = visual_cpu.to(device)
            _, pos = self.geometry.get(processor.image_processor, cpu, device)
            nonvisual = (~patch).nonzero().flatten().to(device)
            scores = fast_scores(self.predictor, v, q, pos)
            if timed:
                torch.cuda.synchronize(device)
                selector_ms = (perf_counter() - selector_start) * 1000
            check(scores.shape == (n,) and torch.isfinite(scores).all().item(),
                  "Invalid V4J scores")

        result = {}
        for rate in rates:
            k = k_for(n, rate)
            if timed:
                torch.cuda.synchronize(device)
                compact_start = perf_counter()
            if rate == 100:
                compact = unchanged(prompt, x)
            else:
                keep = top(scores, k)
                compact = compact_gpu(prompt, x, visual, keep, nonvisual)
            if timed:
                torch.cuda.synchronize(device)
                compact_ms = (perf_counter() - compact_start) * 1000
            chosen = list(range(n)) if rate == 100 else keep.tolist()
            length = compact["x"].shape[1]
            check(len(chosen) == k and chosen == sorted(set(chosen)), "Invalid retention count/order")
            check(length == x.shape[1] - n + k, "Incorrect physical prompt length")
            check(compact["mask"].all().item(), "Unexpected padding")
            g = sum(i < ng for i in chosen)
            result[rate] = (compact, dict(
                pct=rate, N=n, K=k, G=g, L=k - g, P=x.shape[1], compact_P=length,
                keep_sha=digest(chosen), keep_ordinals=chosen,
            ))
            if timed:
                result[rate][1].update(selector_ms=selector_ms if rate < 100 else 0.0,
                                       compact_ms=compact_ms)
        return result

    @torch.inference_mode()
    def generate_prepared(self, prompt: CompactPrompt, info: dict,
                          max_new: int = MAX_NEW_TOKENS) -> dict:
        check(type(max_new) is int and 1 <= max_new <= MAX_NEW_TOKENS,
              "max_new must be an integer in 1..32")
        output = prefill(self.model, prompt)
        token = output.logits[:, -1].argmax(-1)
        first = int(token.item())
        prefill_kv = prompt["x"].size(1)
        verify_cache(output, prefill_kv)
        check(torch.isfinite(output.logits).all().item(), "Nonfinite prefill logits")
        ids, final_kv = generate_after(self.model, prompt, output, token, first, max_new=max_new)
        prediction = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        return dict(
            **info, prediction=prediction, ids=ids, generated_tokens=len(ids),
            prefill_kv=prefill_kv, final_kv=final_kv, actual_path="bf16_eager",
            compact_prompt_sha=digest([prompt[key].tolist() for key in ("ids", "pos", "types", "mask")]),
        )

    def run(self, image: str | Path, question: str, pct: int = 100,
            max_new: int = MAX_NEW_TOKENS) -> dict:
        prompt, info = self.prepare(image, question, [pct])[pct]
        return self.generate_prepared(prompt, info, max_new=max_new)

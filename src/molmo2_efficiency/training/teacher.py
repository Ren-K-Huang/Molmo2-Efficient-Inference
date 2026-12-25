"""Frozen Molmo2 G×A supervision with answer-only teacher forcing."""

import os
from contextlib import ExitStack, contextmanager
from functools import partial
from typing import Any
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .._integrity import check
from ..geometry import map_tokens
from ..model_adapter import PROMPT_TEMPLATE, build_prompt, normalize_inputs
from ..textvqa import ANSWER_PROCESSOR, majority_target
from ._io import now, reset


def find_subsequence(sequence: list[int], query: list[int]) -> list[list[int]]:
    if not query or len(query) > len(sequence):
        return []
    return [
        list(range(index, index + len(query)))
        for index in range(len(sequence) - len(query) + 1)
        if sequence[index : index + len(query)] == query
    ]


def locate_question_span(tokenizer: Any, input_ids: list[int], question: str, prompt: str) -> dict[str, Any]:
    """Exact match first; contextual offsets; slow-tokenizer decoded-prefix fallback."""
    question_ids = tokenizer.encode(question, add_special_tokens=False)
    exact = find_subsequence(input_ids, question_ids)
    if len(exact) == 1:
        return {"method": "question_exact_token_match", "positions": exact[0]}
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    prompt_matches = find_subsequence(input_ids, prompt_ids)
    if len(prompt_matches) != 1:
        raise RuntimeError(
            f"Question and full prompt have no unique span: question={len(exact)}, prompt={len(prompt_matches)}"
        )
    offset_error = None
    try:
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        encoded_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        if encoded_ids and isinstance(encoded_ids[0], list):
            encoded_ids, offsets = encoded_ids[0], offsets[0]
        if [int(value) for value in encoded_ids] != prompt_ids:
            raise RuntimeError("Offset tokenization differs from direct encoding")
        relative = [
            index for index, (start, end) in enumerate(offsets)
            if int(end) > int(start) and int(start) < len(question) and int(end) > 0
        ]
        if not relative:
            raise RuntimeError("Offsets contain no question tokens")
        method = "full_prompt_character_offsets"
    except (NotImplementedError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        offset_error = f"{type(exc).__name__}: {exc}"
        if not prompt.startswith(question):
            raise RuntimeError("The slow-tokenizer path requires a question prefix") from exc
        relative = []
        previous_common = 0
        for count in range(1, len(prompt_ids) + 1):
            decoded = tokenizer.decode(
                prompt_ids[:count],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            common = 0
            for left, right in zip(decoded, prompt):
                if left != right:
                    break
                common += 1
            if common >= len(question):
                if previous_common >= len(question):
                    raise RuntimeError("The slow-tokenizer path did not find the minimum prefix") from exc
                relative = list(range(count))
                break
            previous_common = common
        if not relative:
            raise RuntimeError("Decoded prefixes do not locate the question boundary") from exc
        method = "full_prompt_decoded_prefix"
    full = prompt_matches[0]
    return {
        "method": method,
        "positions": [full[index] for index in relative],
        "offset_mapping_error": offset_error,
    }


def prepare_metadata(model, processor, sample, inputs_cpu):
    ids = inputs_cpu["input_ids"][0].tolist()
    visual = [i for i, token_id in enumerate(ids) if token_id == model.config.image_patch_id]
    check(bool(visual) and visual[-1] < len(ids) - 1, "Visual patch positions are invalid.")
    pooling = inputs_cpu.get("image_token_pooling")
    grids = inputs_cpu.get("image_grids")
    check(pooling is not None and pooling.ndim == 2 and grids is not None and grids.shape == (1, 4),
               "Expected Molmo2's single-image pooling and grid metadata.")
    low_h, low_w, high_h, high_w = grids[0].tolist()
    check(int((pooling >= 0).any(dim=-1).sum()) == len(visual) == low_h * low_w + high_h * high_w,
               "Image grid, pooling and visual patch count disagree.")
    question = sample["question"]
    span = locate_question_span(processor.tokenizer, ids, question, PROMPT_TEMPLATE.format(question=question))
    token_types = inputs_cpu.get("token_type_ids")
    check(token_types is not None and token_types.shape == (1, len(ids)) and bool(span["positions"]) and
               all(int(token_types[0, i]) == 0 for i in span["positions"]), "Question span must be text.")
    return {"input_ids": ids, "visual_positions": visual, "question_positions": span["positions"],
            "question_span_method": span["method"], "global_visual_tokens": low_h * low_w}


def token_check(tok, row, meta):
    text = row["question"]
    qids = tok.encode(text, add_special_tokens=False)
    decode = lambda ids: tok.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    check(
        qids and not set(qids) & set(tok.all_special_ids) and decode(qids) == text,
        "question-only roundtrip failed",
    )
    pos = meta["question_positions"]
    context = decode([meta["input_ids"][p] for p in pos])
    check(
        pos == list(range(pos[0], pos[-1] + 1))
        and pos[0] > max(meta["visual_positions"])
        and context.startswith(text)
        and not context[len(text) :].strip(),
        "template contamination",
    )
    # Check against the entire instruction in the rendered template, not just an isolated ID match.
    inst = tok.encode(
        PROMPT_TEMPLATE.format(question=text), add_special_tokens=False
    )
    check(meta["input_ids"][pos[0] : pos[0] + len(inst)] == inst, "template mismatch")
    return qids, dict(
        decoded=decode(qids),
        template_span=context,
        method=meta["question_span_method"],
        boundary_merged=context != text,
    )


def encode_answer(tokenizer, answer):
    # The processor already tokenized the entire generation prompt including the assistant
    # header. Tokenize only its continuation; never re-tokenize that prefix.
    tokens = tokenizer.encode(answer, add_special_tokens=False)
    if not tokens or tokenizer.decode(tokens, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False) != answer:
        raise ValueError(f"The tokenizer cannot round-trip the manifest answer: {answer!r}")
    return tokens


def teacher_forcing(prompt, answer_ids):
    """Return model inputs, full labels [1,P+A] and next-token prediction rows [A]."""
    ids = prompt["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or answer_ids.ndim != 1 or not answer_ids.numel():
        raise ValueError("Expected one unpadded prompt and a nonempty 1-D answer.")
    if answer_ids.dtype != torch.long or ids.device != answer_ids.device:
        raise ValueError("Expected answer token IDs of dtype long on the prompt device.")
    p, a = ids.size(1), answer_ids.numel()
    batch = {**prompt, "input_ids": torch.cat((ids, answer_ids[None]), dim=1)}
    for key, value in (("attention_mask", 1), ("token_type_ids", 0)):
        if key in prompt:
            base = prompt[key]
            if base.shape != ids.shape:
                raise ValueError(f"Unexpected sequence axis for {key}")
            batch[key] = torch.cat((base, base.new_full((1, a), value)), dim=1)
    for key in ("position_ids", "cache_position"):
        if key in prompt:
            base = prompt[key]
            if base.size(-1) != p:
                raise ValueError(f"Unexpected sequence axis for {key}")
            tail = base[..., -1:] + torch.arange(1, a + 1, device=ids.device)
            batch[key] = torch.cat((base, tail), dim=-1)
    labels = torch.cat((torch.full_like(ids, -100), answer_ids[None]), dim=1)
    predictions = torch.arange(p - 1, p + a - 1, device=ids.device)
    return batch, labels, predictions


@torch.no_grad()
def extract(model, prompt):
    keys = [
        "input_ids",
        "pixel_values",
        "image_token_pooling",
        "image_grids",
        "image_num_crops",
    ]
    m = model.model
    imgs, pool = m.merge_visual_inputs(**{k: prompt[k] for k in keys})
    check(
        torch.equal(pool[0], prompt["image_token_pooling"]),
        "pooling changed during batching",
    )
    capture = []
    hook = m.vision_backbone.image_projector.register_forward_hook(
        lambda _, args, y: capture.append(y)
    )
    try:
        x, v = m.build_input_embeddings(prompt["input_ids"], imgs, pool)
    finally:
        hook.remove()
    idx = torch.where(prompt["input_ids"][0] == model.config.image_patch_id)[0]
    e = m.transformer.wte(prompt["input_ids"])[0, idx]
    check(
        len(capture) == 1 and torch.equal(capture[0][(pool >= 0).any(-1)], v),
        "projector ordering",
    )
    check(
        len(idx) == len(v)
        and torch.equal(x[0, idx], v + e)
        and (prompt["token_type_ids"][0, idx] == 1).all(),
        "fusion",
    )
    check(torch.equal(e, e[:1].expand_as(e)), "nonconstant E, change cache format")
    return v, e, x, idx


@torch.no_grad()
def question(model, prompt, tf, meta, qids):
    w = model.model.transformer.wte
    p = prompt["input_ids"].size(1)
    check(torch.equal(prompt["input_ids"], tf["input_ids"][:, :p]), "prefix drift")
    pos = meta["question_positions"]
    check(max(pos) < p and not prompt["token_type_ids"][0, pos].any(), "question span")
    a = w(prompt["input_ids"])[0, pos]
    b = w(tf["input_ids"])[0, pos]
    check(torch.equal(a, b), "contextual embedding mismatch")
    q = w(qids[None])[0]
    check(torch.equal(q, w(qids.clone()[None])[0]), "standalone embedding drift")
    return q.float().mean(0), dict(
        prompt_positions=pos,
        context_ids=prompt["input_ids"][0, pos].tolist(),
        pure_ids=qids.tolist(),
        context_equal=True,
        token_shape=list(q.shape),
        dtype=str(q.dtype),
        pooled_shape=list(q.shape[1:]),
        mean_dtype="torch.float32",
        cosine_pure_vs_context=float(
            F.cosine_similarity(q.float().mean(0), a.float().mean(0), dim=0)
        ),
    )


def compact(prompt, x, idx, keep):
    p = x.size(1)
    order = plan_positions(p, idx.tolist(), keep.tolist())
    sel = idx.new_tensor(order)
    ids = prompt["input_ids"][:, sel]
    types = prompt["token_type_ids"][:, sel]
    mask = prompt["attention_mask"][:, sel]
    check(
        (ids == prompt["input_ids"][0, idx[0]]).sum() == len(keep)
        and len(sel) == p - len(idx) + len(keep)
        and mask.all(),
        "not compact",
    )
    return dict(ids=ids, x=x[:, sel], types=types, mask=mask, pos=sel[None], p=p)


def call(model, c, extra=None, rows=1, cache=False):
    x, pos, types, mask = c["x"], c["pos"], c["types"], c["mask"]
    if extra is not None and extra.numel():
        x = torch.cat([x, model.model.transformer.wte(extra[None])], 1)
        pos = torch.cat(
            [pos, (c["p"] + torch.arange(extra.numel(), device=x.device))[None]], 1
        )
        types = torch.cat([types, types.new_zeros((1, extra.numel()))], 1)
        mask = torch.cat([mask, mask.new_ones((1, extra.numel()))], 1)
    return model(
        inputs_embeds=x,
        attention_mask=mask,
        position_ids=pos,
        token_type_ids=types,
        cache_position=torch.arange(x.size(1), device=x.device),
        use_cache=cache,
        logits_to_keep=rows,
        return_dict=True,
    )


def objective(model, c, ans, trace=None):
    n = c["x"].size(1)
    rows = torch.arange(n - 1, n - 1 + len(ans), device=ans.device)
    logits = call(model, c, ans, rows).logits[0]
    if trace is not None:
        trace["logits"] = logits.detach()
    check(logits.shape[0] == len(ans), "answer logits")
    return answer_j(logits, ans)


def plan_positions(length, visual, kept_ordinals):
    visual = list(visual)
    selected = list(kept_ordinals)
    check(visual == sorted(set(visual)) and visual and 0 <= visual[0] <= visual[-1] < length - 1,
            "Invalid visual patch positions or visual token at the final prompt position.")
    check(selected == sorted(set(selected)) and selected and 0 <= selected[0] <= selected[-1] < len(visual),
            "Invalid retained visual ordinals.")
    kept_visual = {visual[i] for i in selected}
    removed = set(visual) - kept_visual
    return [i for i in range(length) if i not in removed]


def answer_j(logits, targets):
    return logits.float().log_softmax(-1).gather(1, targets[:, None]).sum()


def wrap(stack, model):
    for block in model.model.transformer.blocks:
        stack.enter_context(
            patch.object(
                block,
                "forward",
                partial(checkpoint, block.forward, use_reentrant=False),
            )
        )


def settings():
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "sdpa": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
    }


@contextmanager
def scope(enabled):
    if not enabled:
        yield
        return
    current = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        yield
    finally:
        torch.use_deterministic_algorithms(current, warn_only=warn)


@contextmanager
def cache_lengths(model, expected):
    """Check lengths on the existing generation calls only, no replay."""
    seen = []

    def hook(_, args, out):
        layers = out.past_key_values.layers
        n = expected + len(seen)
        check(len(layers) == len(model.model.transformer.blocks), "cache layer count")
        check(
            all(z.keys.shape[-2] == z.values.shape[-2] == n for z in layers),
            "physical KV length",
        )
        seen.append(
            dict(
                length=n,
                prefill_bytes=sum(
                    (z.keys.numel() + z.values.numel()) * z.keys.element_size()
                    for z in layers
                )
                if not seen
                else None,
            )
        )

    handle = model.register_forward_hook(hook)
    try:
        yield seen
    finally:
        handle.remove()


@torch.no_grad()
def online(rt, row):
    m, proc = rt.model, rt.processor
    cpu = build_prompt(proc, row["image_path"], row["question"])
    meta = prepare_metadata(m, proc, row, cpu)
    prompt = normalize_inputs(cpu, m.device)
    pure, _ = token_check(proc.tokenizer, row, meta)
    ids = torch.tensor(pure, device=m.device, dtype=torch.long)
    g = map_tokens(proc.image_processor, cpu)
    v, e, x, idx = extract(m, prompt)
    q = m.model.transformer.wte(ids[None])[0].float().mean(0)
    check(
        idx.tolist() == meta["visual_positions"] and len(v) == len(g["xy"]),
        "visual alignment",
    )
    return (
        prompt,
        x,
        idx,
        dict(
            V=v, q=q, xy=g["xy"].to(v.device), view=g["view"], q_ids=ids, seq_index=idx
        ),
    )


def label_one(model, processor, row: dict, gradient_profile: dict | None = None):
    """Produce CPU tensors with the original Stage1 answer and visual alignment."""
    check(not torch.is_inference_mode_enabled(), "Teacher requires autograd outside inference mode")
    check(not model.training and not any(p.requires_grad or p.grad is not None for p in model.parameters()),
          "Teacher backbone must be frozen in eval mode")
    cpu = build_prompt(processor, row["image_path"], row["question"])
    meta = prepare_metadata(model, processor, row, cpu)
    geometry = map_tokens(processor.image_processor, cpu)
    check(torch.equal(geometry["pool"], cpu["image_token_pooling"].cpu().int()), "pool order")
    qid_list, _ = token_check(processor.tokenizer, row, meta)
    prompt = normalize_inputs(cpu, model.device)
    target = row.get("target_answer")
    if target is None:
        target = majority_target(row["answers"], ANSWER_PROCESSOR)["target_answer"]
    answer = encode_answer(processor.tokenizer, target)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos.add(processor.tokenizer.eos_token_id)
    check(not eos.intersection(answer), "Target answer would include EOS")
    qids = prompt["input_ids"].new_tensor(qid_list)
    ans = prompt["input_ids"].new_tensor(answer)
    before = settings()
    with scope(True), torch.enable_grad():
        if gradient_profile is not None:
            check(settings() == gradient_profile, "Frozen Teacher gradient profile changed")
        data, audit = label_prompt(model, prompt, ans, meta, qids)
    check(settings() == before, "Deterministic scope was not restored")
    check(len(data["a"]) == len(geometry["xy"]), "Labels and crop geometry differ")
    data.update(geometry)
    return {k: v.detach().cpu().contiguous().clone() for k, v in data.items()}, audit


def label_prompt(model, prompt, ans, meta, qids):
    """Differentiate the teacher-forced answer log probability at the projector output."""
    v, e, x0, idx = extract(model, prompt)
    check(idx.tolist() == meta["visual_positions"], "wrong ordinals")
    tf, labels, rows = teacher_forcing(prompt, ans)
    p = x0.size(1)
    check(torch.equal(torch.where(labels[0, 1:] != -100)[0], rows)
          and torch.equal(labels[0, rows + 1], ans) and rows[0] == p - 1, "label shift")
    q, qr = question(model, prompt, tf, meta, qids)
    leaf = v.detach().requires_grad_(True)
    x = x0.index_copy(1, idx, (leaf + e)[None])
    check(torch.equal(x.detach(), x0), "differentiable injection changed prompt")
    c = compact(prompt, x0, idx, torch.arange(len(v), device=ans.device))
    c["x"] = x
    with ExitStack() as stack:
        wrap(stack, model)
        j = objective(model, c, ans)
        gv, gx = torch.autograd.grad(j, (leaf, x))
    a = (gv.float() * v.float()).abs().sum(-1)
    check(torch.equal(gv, gx[0, idx]) and torch.isfinite(a).all()
          and float(a.sum()) > 0 and torch.isfinite(j) and len(a) == len(idx), "invalid GxA")
    check(all(z.grad is None for z in model.parameters()), "parameter gradient")
    return dict(V=v, E=e[0], q=q, a=a, q_ids=qids, seq_index=idx), dict(
        J=j.item(), answer_ids=ans.tolist(), logit_rows=rows.tolist(), question=qr, N=len(a), P=p
    )


@torch.no_grad()
def decode_for_eval(model, c, limit=32):
    """Greedy decoder with the original Dev timing boundaries and a KV hook for every call."""
    device = c["x"].device
    p, n = c["p"], c["ids"].size(1)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    ids = []
    with cache_lengths(model, n) as kv:
        t = now(device)
        reset(device)
        out = call(model, c, cache=True)
        pre = now(device)
        for step in range(limit):
            token = out.logits[:, -1].argmax(-1)
            ids.append(token.item())
            if step == 0:
                first = now(device)
            if step + 1 == limit or ids[-1] in eos:
                break
            out = model(
                input_ids=token[:, None], past_key_values=out.past_key_values, use_cache=True,
                attention_mask=c["mask"].new_ones(1, n + step + 1),
                cache_position=torch.tensor([n + step], device=device),
                position_ids=torch.tensor([[p + step]], device=device),
                logits_to_keep=1, return_dict=True,
            )
        finish = now(device)
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    final = int(out.past_key_values.get_seq_length())
    check(final == n + len(ids) - 1, "final cache")
    return dict(ids=ids, original_P=p, actual_P=n, final_kv=final, prefill_ms=(pre - t) * 1000,
                ttft_ms=(first - t) * 1000, decode_total_ms=(finish - first) * 1000,
                decode_steps=len(ids) - 1, peak_MiB=peak), kv

"""Stable visual Top-k and sequence compaction before decoder prefill."""

import math
from typing import TypedDict

import torch


class CompactPrompt(TypedDict):
    """Batch-one tensors; p is the uncompressed prompt length."""

    ids: torch.Tensor
    x: torch.Tensor
    types: torch.Tensor
    mask: torch.Tensor
    pos: torch.Tensor
    p: int


def k_for(n, pct):
    return max(1, math.floor((pct / 100) * n + 0.5))


def top(scores, k):
    return scores.argsort(descending=True, stable=True)[:k].sort().values


def compact_gpu(prompt, x, idx, keep, nonvisual) -> CompactPrompt:
    """Select original sequence positions using visual ordinals and text indices."""
    # Fixed output shape. No GPU->CPU selected-index transfer or GPU nonzero.
    sel = torch.cat((nonvisual, idx.index_select(0, keep))).sort().values
    return dict(
        ids=prompt["input_ids"].index_select(1, sel),
        x=x.index_select(1, sel),
        types=prompt["token_type_ids"].index_select(1, sel),
        mask=prompt["attention_mask"].index_select(1, sel),
        pos=sel[None],
        p=x.size(1),
    )


def unchanged(prompt, x) -> CompactPrompt:
    p = x.size(1)
    return dict(
        ids=prompt["input_ids"],
        x=x,
        types=prompt["token_type_ids"],
        mask=prompt["attention_mask"],
        pos=torch.arange(p, device=x.device)[None],
        p=p,
    )

"""Direct-embedding prefill and greedy BF16 cached decoding."""

import torch

from ._integrity import check
from .model_adapter import LAYERS
from .pruning import CompactPrompt

MAX_NEW_TOKENS = 32


def prefill(model, prompt: CompactPrompt):
    """Populate physical KV slots using the gathered original RoPE positions."""
    x = prompt["x"]
    return model(
        inputs_embeds=x,
        attention_mask=prompt["mask"],
        position_ids=prompt["pos"],
        token_type_ids=prompt["types"],
        cache_position=torch.arange(x.size(1), device=x.device),
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )


def verify_cache(output, expected_length: int) -> None:
    cache = output.past_key_values
    check(cache is not None and int(cache.get_seq_length()) == expected_length,
          "Unexpected physical KV length")
    check(len(cache.layers) == LAYERS and all(
        layer.keys.shape[-2] == layer.values.shape[-2] == expected_length
        for layer in cache.layers
    ), "Unexpected per-layer KV length")


@torch.inference_mode()
def generate_after(model, prompt: CompactPrompt, output, token: torch.Tensor,
                   first_id: int, max_new: int = MAX_NEW_TOKENS) -> tuple[list[int], int]:
    """Generate IDs including EOS and return the final physical KV length."""
    check(max_new >= 1, "max_new must be positive")
    original_length, compact_length = prompt["p"], prompt["x"].size(1)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    ids = [first_id]
    for step in range(max_new - 1):
        if ids[-1] in eos:
            break
        output = model(
            input_ids=token[:, None],
            past_key_values=output.past_key_values,
            use_cache=True,
            attention_mask=prompt["mask"].new_ones(1, compact_length + step + 1),
            cache_position=token.new_tensor([compact_length + step]),
            position_ids=token.new_tensor([[original_length + step]]),
            logits_to_keep=1,
            return_dict=True,
        )
        token = output.logits[:, -1].argmax(-1)
        ids.append(int(token.item()))
    verify_cache(output, compact_length + len(ids) - 1)
    return ids, int(output.past_key_values.get_seq_length())

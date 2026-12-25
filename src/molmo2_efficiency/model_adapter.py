"""Local Molmo2-4B loading, chat prompt, vision and question features."""

from collections.abc import Mapping
from pathlib import Path
import os

import torch
from PIL import Image

from ._integrity import check

PROMPT_TEMPLATE = "{question}\nAnswer the question using a single word or phrase."
LAYERS = 36
HIDDEN_SIZE = 2560
MAX_CROPS = 4
MODEL_SEED = 20260911
VISION_FIELDS = ("input_ids", "pixel_values", "image_token_pooling", "image_grids", "image_num_crops")


def load_model(model_dir: str | Path, device_index: int = 0):
    """Return the frozen local HF model and processor using the verified architecture."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_dir = Path(model_dir).resolve()
    check(model_dir.is_dir(), f"Local model directory missing: {model_dir}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    check(torch.cuda.is_available(), "Molmo2 inference requires CUDA")
    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    check(torch.cuda.is_bf16_supported(), "CUDA BF16 support required")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(MODEL_SEED)

    processor = AutoProcessor.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True
    )
    processor.image_processor.max_crops = MAX_CROPS
    size = list(processor.image_processor.pooling_size)
    check(len(size) == 2 and size[0] == size[1], "Expected square vision pooling")
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": str(device)}, attn_implementation="sdpa",
    ).eval().requires_grad_(False)

    transformer = model.model.transformer
    cfg = transformer.config
    check(type(model).__name__ == "Molmo2ForConditionalGeneration"
          and len(transformer.blocks) == LAYERS
          and cfg.hidden_size == HIDDEN_SIZE and model.dtype == torch.bfloat16,
          "Expected the 36-layer BF16 Molmo2-4B")
    check(cfg._attn_implementation == "sdpa" and not getattr(cfg, "norm_after", False),
          "Expected the Molmo2 pre-norm SDPA configuration")
    check(not getattr(cfg, "rope_scaling_layers", None), "Unexpected layer-specific RoPE scaling")
    check(not model.training and {p.device for p in model.parameters()} == {device},
          "The model must be in eval mode on one CUDA device")
    return model, processor


def build_prompt(processor, image_path: str | Path, question: str):
    """Produce the CPU processor batch for one RGB image and its question."""
    prompt = PROMPT_TEMPLATE.format(question=question)
    with Image.open(image_path) as opened:
        with opened.convert("RGB") as image:
            return processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt},
                                               {"type": "image", "image": image}]}],
                tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
            )


def normalize_inputs(inputs: Mapping, device: torch.device) -> dict:
    """Move processor tensors without changing their dtype or sequence order."""
    ids, mask = inputs["input_ids"], inputs.get("attention_mask")
    check(ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 1
          and ids.ge(0).all().item()
          and (mask is None or (mask.shape == ids.shape and mask.eq(1).all().item())),
          "Expected one unpadded prompt")
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in inputs.items()}


def visual_embeddings(model, prompt: Mapping):
    """Return full decoder embeddings [1,P,2560] and projector output [N,2560]."""
    core = model.model
    images, pooling = core.merge_visual_inputs(**{key: prompt[key] for key in VISION_FIELDS})
    return core.build_input_embeddings(prompt["input_ids"], images, pooling)


def question_embeddings(model, processor, question: str):
    """Embed the pure question [1,Q,2560] using Molmo2's own embedding table."""
    pure = processor.tokenizer.encode(question, add_special_tokens=False)
    check(bool(pure), "Empty tokenized question")
    ids = torch.tensor([pure], dtype=torch.long, device=model.device)
    return model.model.transformer.wte(ids)

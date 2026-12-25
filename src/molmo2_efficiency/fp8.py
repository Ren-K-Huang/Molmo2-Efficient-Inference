"""Original selective Molmo2 MLP FP8 prefill. BF16 weights stay resident."""

import gc
import time

import torch

from ._integrity import check
from .generation import prefill

GIB = 1024**3


def sync(device):
    torch.cuda.synchronize(device)


def fp8_pack(w):
    # W: [out, in], stored row-major. Transpose gives required column-major right operand.
    dt = torch.float8_e4m3fn
    limit = torch.finfo(dt).max
    wf = w.detach().float()
    s = (wf.abs().amax() / limit).clamp_min(1e-12)
    return (wf / s).clamp(-limit, limit).to(dt).contiguous(), s.contiguous()


def fp8_forward(x, w8, sw, bias):
    shape = x.shape
    a = x.reshape(-1, shape[-1])
    # Alignment padding affects GEMM only; no fake tokens passed to LLM or KV cache.
    n = a.shape[0]
    pad = (-n) % 16
    if pad:
        a = torch.nn.functional.pad(a, (0, 0, 0, pad))
    dt = torch.float8_e4m3fn
    limit = torch.finfo(dt).max
    af = a.float()
    sa = (af.abs().amax() / limit).clamp_min(1e-12)
    a8 = (af / sa).clamp(-limit, limit).to(dt).contiguous()
    z = torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sw, out_dtype=x.dtype)
    if isinstance(z, tuple):
        z = z[0]
    z = z[:n]
    if bias is not None:
        z = z + bias
    return z.reshape(*shape[:-1], w8.shape[0])


class MemoryBudget(RuntimeError):
    pass


def memory(dev):
    free,total=torch.cuda.mem_get_info(dev)
    return dict(free_gib=free/GIB,total_gib=total/GIB,
                allocated_gib=torch.cuda.memory_allocated(dev)/GIB,
                reserved_gib=torch.cuda.memory_reserved(dev)/GIB,
                peak_allocated_gib=torch.cuda.max_memory_allocated(dev)/GIB,
                peak_reserved_gib=torch.cuda.max_memory_reserved(dev)/GIB)


def release_cache(dev):
    sync(dev)
    gc.collect()
    torch.cuda.empty_cache()


def is_memory_error(exc):
    text=str(exc).lower()
    return (isinstance(exc,(MemoryBudget,torch.cuda.OutOfMemoryError))
            or "out of memory" in text or "cublas_status_alloc_failed" in text
            or "memory allocation" in text)


class FP8Backend:
    """Reversible FP8 forward dispatch on one model in a single worker."""

    mode = "mlp_fp8"

    def __init__(self, model, free_gib: float = 1.25):
        self.m = model
        self.free_gib = float(free_gib)
        check(self.free_gib > 0, "Positive CUDA memory headroom is required")
        self.active = False
        self.original = []
        self.quant = []
        self.inventory = []
        self.quant_bytes = 0
        device = model.device
        release_cache(device)
        self.memory_log = [{"phase": "before_backend", **memory(device)}]
        start = time.perf_counter()
        try:
            self.install_quant()
            sync(device)
            self.setup_quant_ms = (time.perf_counter() - start) * 1000
            release_cache(device)
            self.memory_log.append({"phase": "after_backend", **memory(device)})
            if memory(device)["free_gib"] < self.free_gib:
                raise MemoryBudget("post-backend memory guard")
        except BaseException:
            self.close()
            raise

    def raw(self, prompt):
        self.active = True
        try:
            return prefill(self.m, prompt)
        finally:
            self.active = False

    def run(self, prompt):
        return self.raw(prompt), self.mode

    def close(self):
        self.active = False
        for module, original in reversed(self.original):
            module.forward = original
        self.original.clear()
        self.quant.clear()

    def patch(self, mod, alt):
        old = mod.forward

        def forward(*args, **kwargs):
            return alt(*args, **kwargs) if self.active else old(*args, **kwargs)
        self.original.append((mod, old))
        mod.forward = forward


    def install_quant(self):
        """Exact audited Molmo2-4B modules. Do not accidentally quantize att_proj."""
        m=self.m
        dev=m.device
        check(hasattr(torch,"_scaled_mm") and torch.cuda.get_device_capability(dev)>=(8,9),
              "native scaled_mm FP8 not supported")
        blocks=m.model.transformer.blocks
        check(len(blocks)==36,"unexpected decoder blocks")
        layers=[]
        for i,b in enumerate(blocks):
            # Names confirmed in user's Stage5 inventory, not heuristic module matching.
            for name in ("ff_proj","ff_out"):
                layer=getattr(b.mlp,name,None)
                check(isinstance(layer,torch.nn.Linear),f"block {i} mlp.{name} missing or wrong type")
                w=layer.weight
                expected=(19456,2560) if name=="ff_proj" else (2560,9728)
                check(tuple(w.shape)==expected and w.dtype==torch.bfloat16,
                      f"unexpected {i}.mlp.{name} shape/dtype: {tuple(w.shape)}")
                layers.append((f"blocks.{i}.mlp.{name}",layer))
        check(len(layers)==72 and len({id(x) for _,x in layers})==72,"MLP module inventory")
        self.quant_bytes=sum(x.weight.numel()+4 for _,x in layers)
        if memory(dev)["free_gib"] < self.quant_bytes/GIB+self.free_gib:
            raise MemoryBudget("not enough free VRAM for separate FP8 MLP weights and headroom")
        # Same working E4M3 dynamic per-tensor implementation from Stage5.
        for name,layer in layers:
            old=layer.forward
            w8,scale=fp8_pack(layer.weight)
            def alt(x,_w=w8,_s=scale,_b=layer.bias):
                return fp8_forward(x,_w,_s,_b)
            self.patch(layer,alt)
            self.quant.append((name,layer,old,alt))
            self.inventory.append(dict(name=name,shape=list(layer.weight.shape),
                                       impl="torch._scaled_mm/e4m3 MLP only",
                                       weight_dtype=str(w8.dtype),weight_bytes=w8.numel()))


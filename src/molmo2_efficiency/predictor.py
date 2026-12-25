"""V4J's original Predictor4B state layout and its single-question inference path."""

import math
from pathlib import Path

import torch
from torch import nn

from ._integrity import check, hashfile
from .geometry import fourier64

CHECKPOINT_SHA256 = "e40e83b08a29d8fce7e100cb9ffe47b2fec6f6ca5c2b407dbf51e5c8617109e6"
CHECKPOINT_RUN = "598461c4d28adf748f8f4b1707ce928d8074f119ceb9ce3c60dbf29733623be4"


class Predictor4B(nn.Module):
    def __init__(self):
        super().__init__()
        def project():
            return nn.Sequential(nn.LayerNorm(2560), nn.Linear(2560,512))
        self.vision = project()
        self.question = project()
        self.main = nn.Sequential(nn.LayerNorm(1602), nn.Linear(1602,512),
                                  nn.GELU(), nn.Linear(512,128), nn.GELU(), nn.Linear(128,1))
        self.aux = nn.Sequential(nn.LayerNorm(514), nn.Linear(514,128), nn.GELU(), nn.Linear(128,1))

    def forward(self, v, q, xy, qm, *, auxiliary=False, probe=False, features=False):
        # qm=True means a real pure question token. Each row has at least one.
        x, y = self.vision(v.float()), self.question(q.float())
        logits = torch.bmm(x, y.transpose(1,2)) / math.sqrt(512.)
        z = logits.masked_fill(~qm[:,None,:], -torch.inf)
        alpha = z.softmax(-1)
        c = torch.bmm(alpha, y)
        rho = z.logsumexp(-1) - qm.sum(1, keepdim=True).float().log()
        mu = z.amax(-1)
        rel = torch.cat([c,rho[...,None],mu[...,None]], -1)
        fused = torch.cat([x,c,x*c,rho[...,None],mu[...,None],fourier64(xy)],-1)
        result = dict(s=self.main(fused).squeeze(-1))
        if features:
            result.update(X=x, Y=y, fused=fused)
        if auxiliary:
            result['aux'] = self.aux(rel).squeeze(-1)
        if probe:
            result.update(rho=rho,mu=mu,C=c,logits=logits)
            for key in ('rho','mu','C','logits'):
                result[key].retain_grad()
        return result


def fast_scores(net, v, q, pos):
    # V4J inference only. Batch 1, pure question sequence, no padding/auxiliary head.
    x = net.vision(v[None].float())
    y = net.question(q.float())
    z = torch.bmm(x, y.transpose(1, 2)) / math.sqrt(512.0)
    c = torch.bmm(z.softmax(-1), y)
    # Same tensor log as original; removing the all-True mask is exact.
    count = z.new_full((1, 1), q.shape[1])
    rho = z.logsumexp(-1) - count.log()
    mu = z.amax(-1)
    fused = torch.cat((x, c, x * c, rho[..., None], mu[..., None], pos), -1)
    return net.main(fused)[0, :, 0]


def ref_scores(net, v, q, xy):
    qm = torch.ones(q.shape[:2], dtype=torch.bool, device=q.device)
    return net(v[None], q, xy[None], qm)["s"][0]


def load_v4j(path: str | Path, device: str | torch.device) -> Predictor4B:
    """Load the exact original epoch-one best.pt in FP32 for inference."""
    path = Path(path).resolve()
    check(path.is_file() and hashfile(path) == CHECKPOINT_SHA256,
          f"Expected original V4J best.pt with SHA-256 {CHECKPOINT_SHA256}: {path}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    check(state["run"] == CHECKPOINT_RUN and state["epoch"] == 1,
          "Original V4J checkpoint metadata mismatch")
    model = Predictor4B().float()
    model.load_state_dict(state["model"], strict=True)
    return model.eval().requires_grad_(False).to(device)

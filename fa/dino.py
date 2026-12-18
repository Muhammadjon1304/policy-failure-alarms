"""DINOv2 feature extraction + patch matching shared by memory building and scoring."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

GRID = 16  # 224 / 14
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Dino:
    def __init__(self, name: str = "dinov2_vits14", device: str = "cuda"):
        self.model = torch.hub.load("facebookresearch/dinov2", name).to(device).eval().half()
        self.device = device

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray, bs: int = 64):
        """imgs: (N,H,W,3) uint8 -> cls (N,D), patches (N,256,D); both L2-normalised, float16."""
        cls_all, pat_all = [], []
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i : i + bs])).to(self.device).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = ((x - MEAN.to(x)) / STD.to(x)).half()
            out = self.model.forward_features(x)
            cls_all.append(F.normalize(out["x_norm_clstoken"].float(), dim=-1).half())
            pat_all.append(F.normalize(out["x_norm_patchtokens"].float(), dim=-1).half())
        return torch.cat(cls_all), torch.cat(pat_all)


def neighbourhood_mask(radius: int = 1, device="cuda") -> torch.Tensor:
    """(256,256) bool: True where patch q lies within `radius` grid cells of patch p."""
    ij = torch.stack(torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij"), -1).reshape(-1, 2)
    d = (ij[:, None, :] - ij[None, :, :]).abs().max(-1).values
    return (d <= radius).to(device)


def retrieve(cls_q, state_q, mem_cls, mem_state, state_std, k=8, beta=0.5):
    """Indices of the k memory frames closest in (appearance, proprio) -> approximately the same task phase."""
    d_app = 1 - (mem_cls.float() @ cls_q.float())
    d_st = (((mem_state - state_q) / state_std) ** 2).sum(-1).sqrt()
    return torch.topk(d_app + beta * d_st, k, largest=False).indices


def patch_scores(pat_q, mem_pat_k, nmask):
    """pat_q (256,D), mem_pat_k (K,256,D) -> score (256,), best frame (256,), best patch (256,).
    score_p = 1 - max_{k, p' in N(p)} cos(f_p, f_{k,p'})   (Eq. 1 in the paper, cosine form)."""
    K = mem_pat_k.shape[0]
    sim = torch.einsum("pd,kqd->pkq", pat_q.float(), mem_pat_k.float())  # (256,K,256)
    sim = sim.masked_fill(~nmask[:, None, :], -2.0)
    flat = sim.reshape(sim.shape[0], -1)
    best, arg = flat.max(-1)
    return 1 - best, arg // 256, arg % 256

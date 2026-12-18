"""Localisation + counterfactual on synthetic features (CPU, no DINOv2 download needed).

A live frame equals a memory frame except for one 16x16 block. The alarm must flag exactly
that patch, and the counterfactual must change only that block, filling it with demo pixels.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fa.dino import GRID, neighbourhood_mask, patch_scores  # noqa: E402
from fa.score import counterfactual  # noqa: E402

PROJ = torch.randn(3 * 16 * 16, 64, generator=torch.Generator().manual_seed(0))


def fake_feats(imgs):
    x = torch.from_numpy(imgs).float() / 255  # N,256,256,3
    N = x.shape[0]
    blocks = x.reshape(N, GRID, 16, GRID, 16, 3).permute(0, 1, 3, 2, 4, 5).reshape(N, GRID * GRID, -1)
    pat = F.normalize(blocks @ PROJ, dim=-1)
    cls = F.normalize(pat.mean(1), dim=-1)
    return cls, pat


def test_localise_and_replace():
    rng = np.random.default_rng(0)
    mem_frames = rng.integers(0, 255, (4, 256, 256, 3), dtype=np.uint8)
    live = mem_frames[1].copy()
    live[5 * 16:6 * 16, 7 * 16:8 * 16] = [255, 0, 0]  # a red square appears
    mc, mp = fake_feats(mem_frames)
    lc, lp = fake_feats(live[None])
    mem = {"agent_cls": mc, "agent_pat": mp, "agent_frames": torch.from_numpy(mem_frames),
           "state": torch.zeros(4, 8), "state_std": torch.ones(8)}
    nmask = neighbourhood_mask(device="cpu")
    s, _, _ = patch_scores(lp[0], mp, nmask)
    assert s.argmax().item() == 5 * GRID + 7
    tau = 0.5 * s.max().item()
    cf, om = counterfactual(live, lp[0], lc[0], torch.zeros(8), mem, "agent", tau, nmask, "targeted",
                            np.random.default_rng(0), k=4)
    assert om.sum() == 1 and om[5, 7]
    diff = (cf != live).any(-1)
    assert diff[5 * 16:6 * 16, 7 * 16:8 * 16].all() and diff.sum() == 256
    assert np.array_equal(cf, mem_frames[1])  # restored exactly from the matching demo frame
    # ablations keep the same patch budget
    cf_r, om_r = counterfactual(live, lp[0], lc[0], torch.zeros(8), mem, "agent", tau, nmask, "random_loc",
                                np.random.default_rng(1), k=4)
    assert om_r.sum() == 1
    cf_n, _ = counterfactual(live, lp[0], lc[0], torch.zeros(8), mem, "agent", tau, nmask, "neutral_fill",
                             np.random.default_rng(0), k=4)
    assert (cf_n != live).any(-1).sum() == 256
    # unchanged frame -> no patch flagged, image untouched
    cf0, om0 = counterfactual(mem_frames[2], mp[2], mc[2], torch.zeros(8), mem, "agent", tau, nmask, "targeted",
                              np.random.default_rng(0), k=4)
    assert om0.sum() == 0 and np.array_equal(cf0, mem_frames[2])


if __name__ == "__main__":
    test_localise_and_replace()
    print("test_localise_and_replace ok")

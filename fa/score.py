"""Score logged episodes OFFLINE with the counterfactual drift alarm, its ablations and simple baselines.

Methods
  cf_drift      proposed: localise changed patches -> replace with matched demo patches -> action drift
  random_loc    ablation: same number of patches, random locations (tests the localisation)
  neutral_fill  ablation: changed patches filled with the demo mean colour (tests demo-patch fill)
  whole_image   ablation: whole frame replaced by the nearest demo frame
  dino_knn      baseline: kNN cosine distance of DINOv2 [CLS] to task memory (image unfamiliarity)
  dino_maha     baseline: Mahalanobis distance of [CLS] to task memory (Ledoit-Wolf)
  export_feats  saves policy embeddings (+ K=8 action samples for DP) for FIPER / FAIL-Detect / STAC

Output: one npz per episode in <out>/<policy_name>/<method>/<ep_id>.npz with
  d (Q,) per-query score, t (Q,) env step of each query, omega (Q,2,16,16) changed-patch masks.
Windowing and thresholding are done later in fa.evaluate, so they can be tuned without re-scoring.

Only the cameras present in the rollout log are used (= the cameras the policy consumes;
dp_nowrist logs the third-person view only). omega keeps 2 camera slots (agent, wrist);
an unused camera's slot stays all-False. Memory frames must have the logged frame size.

  python -m fa.score --method cf_drift --policy dp --ckpt <ckpt> --policy_name dp_wrist --tau_q 0.99
  # defaults: --rollouts $FA_RUNS/rollouts --memory $FA_DATA/memory --out $FA_RUNS/scores
"""
from __future__ import annotations

import argparse
import glob
import zlib
import json
import os

import numpy as np
import torch

from fa.dino import GRID, Dino, neighbourhood_mask, patch_scores, retrieve
from fa.paths import data_dir, runs_dir

CAMS = ("agent", "wrist")
POLICY_METHODS = {"cf_drift", "random_loc", "neutral_fill", "whole_image", "export_feats"}


class Memory:
    def __init__(self, root):
        self.root, self.cache = root, {}

    def get(self, suite, task_idx):
        key = (suite, task_idx)
        if key not in self.cache:
            self.cache = {}
            e = torch.load(os.path.join(self.root, suite, f"task{task_idx}.pt"), weights_only=False)
            for kk, v in e.items():
                if torch.is_tensor(v) and not kk.endswith("_frames"):
                    e[kk] = v.cuda()
            self.cache[key] = e
        return self.cache[key]


def counterfactual(img, pat, cls, state, mem, cam, tau, nmask, mode, rng, k=8):
    """Returns (cf_img uint8 HxWx3, omega (16,16) bool)."""
    idx = retrieve(cls, state, mem[f"{cam}_cls"], mem["state"], mem["state_std"], k=k)
    s, _, _ = patch_scores(pat, mem[f"{cam}_pat"][idx], nmask)
    omega = (s > tau).cpu().numpy()
    if not omega.any() and mode != "whole_image":
        return img, omega.reshape(GRID, GRID)
    H = img.shape[0]
    b = H // GRID
    frames = mem[f"{cam}_frames"]
    nearest = frames[idx[0].item()].numpy()
    cf = img.copy()
    if mode == "whole_image":
        return nearest.copy(), np.ones((GRID, GRID), bool)
    sel = np.where(omega)[0]
    if mode == "random_loc":
        sel = rng.choice(GRID * GRID, size=len(sel), replace=False)
    mean_col = frames[:: max(1, len(frames) // 64)].float().mean((0, 1, 2)).numpy().astype(np.uint8)
    for p in sel:
        i, j = divmod(int(p), GRID)
        blk = (slice(i * b, (i + 1) * b), slice(j * b, (j + 1) * b))
        if mode == "neutral_fill":
            cf[blk] = mean_col
        else:  # targeted / random_loc: what the nearest demo frame shows at that spot
            cf[blk] = nearest[blk]
    if mode == "random_loc":
        om = np.zeros(GRID * GRID, bool); om[sel] = True
        omega = om
    return cf, omega.reshape(GRID, GRID)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True)
    p.add_argument("--policy", choices=["oft", "dp"])
    p.add_argument("--ckpt")
    p.add_argument("--policy_name", required=True)
    p.add_argument("--num_images_in_input", type=int, default=2)
    p.add_argument("--rollouts", default=None)
    p.add_argument("--memory", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--tau_q", type=float, default=0.99)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--tag", default="", help="suffix for the method folder, e.g. _tau995")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    a.rollouts = a.rollouts or runs_dir("rollouts")
    a.memory = a.memory or data_dir("memory")
    a.out = a.out or runs_dir("scores")

    si, sn = map(int, a.shard.split("/"))
    rdir = os.path.join(a.rollouts, a.policy_name)
    recs = {}
    for fp in glob.glob(os.path.join(rdir, "results_shard*.jsonl")):
        for line in open(fp):
            r = json.loads(line)
            if r.get("error") is None:
                recs[r["ep_id"]] = r
    ids = sorted(recs)[si::sn]
    if not ids:
        print(f"no finished episodes for {a.policy_name} in {rdir} (shard {a.shard}); nothing to score")
        return
    odir = os.path.join(a.out, a.policy_name, a.method + a.tag)
    os.makedirs(odir, exist_ok=True)

    dino, nmask, mem = Dino(), neighbourhood_mask(), Memory(a.memory)
    sigma = None
    policy = None
    if a.method in POLICY_METHODS:
        from fa.policies import load_policy
        kw = dict(num_images_in_input=a.num_images_in_input) if a.policy == "oft" else {}
        policy = load_policy(a.policy, a.ckpt, recs[ids[0]]["suite"], **kw)
    maha = {}

    for ep_id in ids:
        outp = os.path.join(odir, f"{ep_id}.npz")
        if os.path.exists(outp):
            continue
        r = recs[ep_id]
        L = np.load(os.path.join(rdir, "episodes", f"{ep_id}.npz"))
        m = mem.get(r["suite"], r["task_idx"])
        if sigma is None:
            sigma = np.load(os.path.join(a.memory, r["suite"], "action_std.npy")).astype(np.float32)
        Q = len(L["t"])
        cams = logged_cams(L)
        check_sizes(L, m, cams)
        rng = np.random.default_rng(zlib.crc32(ep_id.encode()))
        d = np.zeros(Q, np.float32)
        omegas = np.zeros((Q, 2, GRID, GRID), bool)
        extra = {}

        # features for all logged frames of this episode
        feats = {c: dino(L[c]) for c in cams}
        prev_feats = {c: dino(L[f"prev_{c}"]) for c in cams} if "prev_agent" in L.files else None
        states = torch.from_numpy(L["state"]).cuda()

        if a.method in ("dino_knn", "dino_maha"):
            for c in cams:
                cls = feats[c][0].float()
                mc = m[f"{c}_cls"].float()
                if a.method == "dino_knn":
                    dist = 1 - cls @ mc.T
                    d += torch.topk(dist, 5, largest=False).values.mean(1).cpu().numpy() / len(cams)
                else:
                    key = (r["suite"], r["task_idx"], c)
                    if key not in maha:
                        from sklearn.covariance import LedoitWolf
                        lw = LedoitWolf().fit(mc.cpu().numpy())
                        maha[key] = (lw.location_, lw.precision_)
                    mu, prec = maha[key]
                    x = cls.cpu().numpy() - mu
                    d += np.sqrt(np.einsum("nd,de,ne->n", x, prec, x)) / len(cams)
        elif a.method == "export_feats":
            embs, samples = [], []
            for q in range(Q):
                hist = _hist(L, q, policy.history, cams)
                policy.predict(hist, r.get("instruction"), r["task_idx"], seed=q)
                embs.append(policy.last_embedding.reshape(-1))
                if a.policy == "dp":
                    samples.append(policy.predict(hist, None, r["task_idx"], seed=q, n_samples=8))
            extra["emb"] = np.stack(embs)
            if samples:
                extra["samples"] = np.stack(samples)
        else:
            mode = {"cf_drift": "targeted"}.get(a.method, a.method)
            for q in range(Q):
                hist = _hist(L, q, policy.history, cams)
                cf_hist = []
                any_change = False
                for hi, o in enumerate(hist):
                    is_cur = hi == len(hist) - 1
                    cf_o = dict(o)
                    for c in cams:
                        ci = CAMS.index(c)
                        fc, fp = (feats[c] if is_cur else prev_feats[c])
                        st = states[q] if is_cur else torch.from_numpy(L["prev_state"][q]).cuda()
                        tau = m[f"{c}_tau"][a.tau_q]
                        img, om = counterfactual(o[c], fp[q], fc[q], st, m, c, tau, nmask, mode, rng, a.k)
                        cf_o[c] = img
                        if is_cur:
                            omegas[q, ci] = om
                        any_change |= bool(om.any())
                    cf_hist.append(cf_o)
                if not any_change:
                    continue  # d = 0, no extra forward pass
                seed = 7919 * q + 1
                a_live = policy.predict(hist, r.get("instruction"), r["task_idx"], seed=seed)
                a_cf = policy.predict(cf_hist, r.get("instruction"), r["task_idx"], seed=seed)
                n = policy.query_period
                d[q] = np.linalg.norm((a_live[:n] - a_cf[:n]) / sigma, axis=1).mean()   # Eq. 2
        np.savez_compressed(outp, d=d, t=L["t"], omega=omegas, success=r["success"],
                            n_steps=r["n_steps"], **extra)
        print(f"{a.method} {ep_id}: max d={d.max():.3f}", flush=True)


def logged_cams(L):
    files = L.files if hasattr(L, "files") else list(L.keys())
    cams = [c for c in CAMS if c in files]
    if not cams:
        raise KeyError("rollout log contains no camera frames")
    return cams


def check_sizes(L, mem, cams):
    for c in cams:
        h, hm = L[c].shape[1], mem[f"{c}_frames"].shape[1]
        if h != hm:
            raise ValueError(f"logged {c} frames are {h}px but memory frames are {hm}px: rebuild the memory "
                             f"with fa.memory --size {h} (or roll out with --log_size {hm})")


def _hist(L, q, history, cams=CAMS):
    cur = {c: L[c][q] for c in cams}
    cur["state"] = L["state"][q]
    if history == 1:
        return [cur]
    prev = {c: L[f"prev_{c}"][q] for c in cams}
    prev["state"] = L["prev_state"][q]
    return [prev, cur]


if __name__ == "__main__":
    main()

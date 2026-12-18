"""Build the demonstration memory (Fig. 2, 'Demo memory') from the regenerated 256px demos.

Per task and camera we store: L2-normalised DINOv2 [CLS] and patch features,
the raw frames (for pixel replacement), and the proprio state (for retrieval).
The last N_HOLDOUT demos of every task are NOT put in memory; their patch
scores against memory set tau_loc (the 'changed patch' threshold).
Also stores the per-dimension action std (Sigma in Eq. 2).

Frames are stored at --size (default 128 = fa.rollout --log_size), INTER_AREA-resized if the
demos were saved larger, so the counterfactual pastes demo pixels into logged frames of the
same resolution (patch block = size // 16 = 8 px).

  python -m fa.memory --suite libero_spatial     # src $FA_DATA/libero_spatial_128 -> $FA_DATA/memory/libero_spatial
"""
import argparse
import os

import h5py
import numpy as np
import torch

from fa.dino import Dino, neighbourhood_mask, patch_scores, retrieve
from fa.libero_tasks import CLEAN_TASKS
from fa.imgutil import area_resize
from fa.paths import data_dir

N_HOLDOUT = 5
CAMS = {"agent": "agentview_rgb", "wrist": "eye_in_hand_rgb"}
QUANTILES = [0.95, 0.975, 0.99, 0.995, 0.999]


def resize_frames(x: np.ndarray, size: int) -> np.ndarray:
    if not size or x.shape[1] == size:
        return x
    return np.stack([area_resize(f, size) for f in x])


def load_task(path, stride, size=128):
    frames = {c: [] for c in CAMS}
    states, actions, demo_of = [], [], []
    with h5py.File(path, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        for di, d in enumerate(demos):
            g = f["data"][d]
            idx = np.arange(0, g["actions"].shape[0], stride)
            for c, key in CAMS.items():
                frames[c].append(resize_frames(g["obs"][key][()][idx], size))
            st = np.concatenate([g["obs"]["ee_states"][()][:, :6], g["obs"]["gripper_states"][()]], 1)
            states.append(st[idx])
            actions.append(g["actions"][()])
            demo_of.append(np.full(len(idx), di))
    return ({c: np.concatenate(v) for c, v in frames.items()}, np.concatenate(states).astype(np.float32),
            actions, np.concatenate(demo_of), len(demos))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=None, help="default $FA_DATA/<suite>_128")
    p.add_argument("--suite", required=True)
    p.add_argument("--out", default=None, help="default $FA_DATA/memory/<suite>")
    p.add_argument("--size", type=int, default=128, help="must equal fa.rollout --log_size")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--dino", default="dinov2_vits14")
    p.add_argument("--k", type=int, default=8)
    a = p.parse_args()
    a.src = a.src or data_dir(f"{a.suite}_128")
    a.out = a.out or data_dir("memory", a.suite)
    os.makedirs(a.out, exist_ok=True)
    dino = Dino(a.dino)
    nmask = neighbourhood_mask()
    all_actions = []

    for k, name in enumerate(CLEAN_TASKS[a.suite]):
        frames, states, actions, demo_of, n_demos = load_task(os.path.join(a.src, f"{name}_demo.hdf5"), a.stride, a.size)
        keep = demo_of < n_demos - N_HOLDOUT
        all_actions += actions[: n_demos - N_HOLDOUT]
        state_std = states[keep].std(0) + 1e-3
        entry = {"state": torch.from_numpy(states[keep]), "state_std": torch.from_numpy(state_std),
                 "frame_size": int(frames["agent"].shape[1])}
        for c in CAMS:
            cls, pat = dino(frames[c])
            entry[f"{c}_cls"] = cls[torch.from_numpy(keep).cuda()].cpu()
            entry[f"{c}_pat"] = pat[torch.from_numpy(keep).cuda()].cpu()
            entry[f"{c}_frames"] = torch.from_numpy(frames[c][keep])
            # tau_loc from held-out demos
            mc, mp = entry[f"{c}_cls"].cuda(), entry[f"{c}_pat"].cuda()
            ms, sd = entry["state"].cuda(), entry["state_std"].cuda()
            scores = []
            for i in np.where(~keep)[0]:
                idx = retrieve(cls[i], torch.from_numpy(states[i]).cuda(), mc, ms, sd, k=a.k)
                s, _, _ = patch_scores(pat[i], mp[idx], nmask)
                scores.append(s.cpu().numpy())
            scores = np.concatenate(scores)
            entry[f"{c}_tau"] = {q: float(np.quantile(scores, q)) for q in QUANTILES}
            print(f"task {k} {c}: {int(keep.sum())} memory frames, tau(0.99)={entry[f'{c}_tau'][0.99]:.3f}")
        torch.save(entry, os.path.join(a.out, f"task{k}.pt"))

    acts = np.concatenate(all_actions)
    np.save(os.path.join(a.out, "action_std.npy"), acts.std(0) + 1e-6)
    print("action std:", acts.std(0))


if __name__ == "__main__":
    main()

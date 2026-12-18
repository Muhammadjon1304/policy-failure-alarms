"""Merge the 10 regenerated task files of a suite into ONE robomimic-style HDF5 for Diffusion Policy.

Diffusion Policy is not language-conditioned, and LIBERO-Spatial tasks share a
scene, so the task is given as a 10-d one-hot low-dim observation
(obs/task_onehot). Images are resized to --size with INTER_AREA (a no-op when
fa.regen_clean already saved them at 128), the same resize fa.policies.DPPolicy
applies at test time. Orientation is left RAW.

--no_wrist drops eye_in_hand_rgb -> dataset for the third-person-only variant (dp_nowrist).

The last N_HOLDOUT demos of every task are excluded here; fa.memory uses them
to set the patch-novelty threshold, so they are never seen by the policy.

  python -m fa.dp_convert --suite libero_spatial                 # -> $FA_DATA/dp_libero_spatial_wrist.hdf5
  python -m fa.dp_convert --suite libero_spatial --no_wrist      # -> $FA_DATA/dp_libero_spatial_nowrist.hdf5
"""
import argparse
import os

import cv2
import h5py
import numpy as np

from fa.libero_tasks import CLEAN_TASKS
from fa.paths import data_dir

N_HOLDOUT = 5


def image_keys(no_wrist: bool):
    return ("agentview_rgb",) if no_wrist else ("agentview_rgb", "eye_in_hand_rgb")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=None, help="default $FA_DATA/<suite>_128")
    p.add_argument("--suite", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--no_wrist", action="store_true")
    a = p.parse_args()
    src = a.src or data_dir(f"{a.suite}_128")
    out = a.out or data_dir(f"dp_{a.suite}_{'nowrist' if a.no_wrist else 'wrist'}.hdf5")

    names = CLEAN_TASKS[a.suite]
    n_out = 0
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        for k, name in enumerate(names):
            with h5py.File(os.path.join(src, f"{name}_demo.hdf5"), "r") as fi:
                demos = sorted(fi["data"].keys(), key=lambda s: int(s.split("_")[1]))
                for d in demos[:-N_HOLDOUT]:
                    sd = fi["data"][d]
                    T = sd["actions"].shape[0]
                    dst = g.create_group(f"demo_{n_out}")
                    dst.create_dataset("actions", data=sd["actions"][()].astype(np.float32))
                    o = dst.create_group("obs")
                    for key in image_keys(a.no_wrist):
                        imgs = sd["obs"][key][()]
                        if imgs.shape[1] != a.size:
                            imgs = np.stack([cv2.resize(x, (a.size, a.size), interpolation=cv2.INTER_AREA)
                                             for x in imgs])
                        o.create_dataset(key, data=imgs, compression="gzip", compression_opts=4)
                    ee = sd["obs"]["ee_states"][()].astype(np.float32)
                    o.create_dataset("ee_pos", data=ee[:, :3])
                    o.create_dataset("ee_ori", data=ee[:, 3:6])
                    o.create_dataset("gripper_states", data=sd["obs"]["gripper_states"][()].astype(np.float32))
                    oh = np.zeros((T, len(names)), np.float32)
                    oh[:, k] = 1
                    o.create_dataset("task_onehot", data=oh)
                    dst.attrs["num_samples"] = T
                    n_out += 1
        g.attrs["total"] = n_out
    print(f"wrote {n_out} demos ({'no wrist' if a.no_wrist else 'wrist'}) to {out}")


if __name__ == "__main__":
    main()

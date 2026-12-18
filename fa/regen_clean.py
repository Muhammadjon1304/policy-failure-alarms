"""Regenerate the LIBERO demos under LIBERO-Plus (no no-ops, successes only).

Self-contained re-implementation of openvla-oft's regenerate_libero_dataset.py
(same replay logic: settle 10 steps, skip no-op actions, keep successful replays),
without its TensorFlow / OpenVLA imports and its interactive overwrite prompt.

Frames are RENDERED at --render (256, the rollout resolution) and stored after an
INTER_AREA resize to --save_size (128). This is exactly the resize applied to logged
rollout frames (fa.rollout --log_size) and to DP inputs, so demos, memory, policy and
logs all see identical pixels. Orientation stays RAW (as MuJoCo returns it).

Resumable: a task whose output file is complete (has the 'done' attribute) is skipped.

  python -m fa.regen_clean --suite libero_spatial \
      --raw $FA_DATA/libero_raw/libero_spatial --target $FA_DATA/libero_spatial_128
"""
import argparse
import json
import os
import time

import h5py
import numpy as np

from fa.libero_tasks import DUMMY_ACTION, NUM_WAIT_STEPS, CLEAN_TASKS, clean_task, make_env
from fa.imgutil import area_resize as resize
from fa.paths import data_dir


def is_noop(action, prev_action=None, threshold=1e-4):
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold
    return np.linalg.norm(action[:-1]) < threshold and action[-1] == prev_action[-1]


def replay_demo(env, demo, save_size):
    import robosuite.utils.transform_utils as T

    orig_actions = demo["actions"][()]
    orig_states = demo["states"][()]
    env.reset()
    env.set_init_state(orig_states[0])
    for _ in range(NUM_WAIT_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)

    rec = {k: [] for k in ("actions", "states", "ee_states", "gripper_states", "joint_states",
                           "agentview_rgb", "eye_in_hand_rgb")}
    done = False
    for action in orig_actions:
        prev = rec["actions"][-1] if rec["actions"] else None
        if is_noop(action, prev):
            continue
        rec["states"].append(orig_states[0] if not rec["states"] else env.sim.get_state().flatten())
        rec["actions"].append(action)
        rec["gripper_states"].append(obs["robot0_gripper_qpos"])
        rec["joint_states"].append(obs["robot0_joint_pos"])
        rec["ee_states"].append(np.hstack((obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"]))))
        rec["agentview_rgb"].append(resize(obs["agentview_image"], save_size))
        rec["eye_in_hand_rgb"].append(resize(obs["robot0_eye_in_hand_image"], save_size))
        obs, _, done, _ = env.step(action.tolist())
    return done, rec


def write_demo(grp, name, rec):
    g = grp.create_group(name)
    o = g.create_group("obs")
    ee = np.stack(rec["ee_states"]).astype(np.float32)
    o.create_dataset("ee_states", data=ee)
    o.create_dataset("ee_pos", data=ee[:, :3])
    o.create_dataset("ee_ori", data=ee[:, 3:])
    o.create_dataset("gripper_states", data=np.stack(rec["gripper_states"]).astype(np.float32))
    o.create_dataset("joint_states", data=np.stack(rec["joint_states"]).astype(np.float32))
    for k in ("agentview_rgb", "eye_in_hand_rgb"):
        o.create_dataset(k, data=np.stack(rec[k]), compression="gzip", compression_opts=4)
    g.create_dataset("actions", data=np.stack(rec["actions"]).astype(np.float32))
    g.create_dataset("states", data=np.stack(rec["states"]))
    T = len(rec["actions"])
    dones = np.zeros(T, np.uint8)
    dones[-1] = 1
    g.create_dataset("dones", data=dones)
    g.create_dataset("rewards", data=dones.copy())
    g.attrs["num_samples"] = T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--raw", default=None, help="folder with the original <task>_demo.hdf5 files")
    p.add_argument("--target", default=None)
    p.add_argument("--render", type=int, default=256)
    p.add_argument("--save_size", type=int, default=128)
    p.add_argument("--tasks", type=int, nargs="*", default=None, help="subset of task indices (debug)")
    p.add_argument("--max_demos", type=int, default=0, help="debug: replay only the first N demos per task")
    a = p.parse_args()
    raw = a.raw or data_dir("libero_raw", a.suite)
    target = a.target or data_dir(f"{a.suite}_{a.save_size}")
    os.makedirs(target, exist_ok=True)

    meta = {}
    tasks = a.tasks if a.tasks is not None else range(len(CLEAN_TASKS[a.suite]))
    for k in tasks:
        task = clean_task(a.suite, k)
        out = os.path.join(target, f"{task.name}_demo.hdf5")
        if os.path.exists(out):
            try:
                with h5py.File(out, "r") as f:
                    if f.attrs.get("done", False):
                        print(f"task {k}: already done, skipping")
                        continue
            except OSError:
                pass  # truncated file from a killed session -> redo
        env = make_env(task, a.render, seed=0)  # seed 0 as in openvla-oft (affects object placement)
        t0, n_ok, n_all = time.time(), 0, 0
        with h5py.File(os.path.join(raw, f"{task.name}_demo.hdf5"), "r") as fi, h5py.File(out, "w") as fo:
            grp = fo.create_group("data")
            demos = sorted(fi["data"].keys(), key=lambda s: int(s.split("_")[1]))
            if a.max_demos:
                demos = demos[: a.max_demos]
            for d in demos:
                done, rec = replay_demo(env, fi["data"][d], a.save_size)
                n_all += 1
                if done:
                    write_demo(grp, d, rec)
                    n_ok += 1
            grp.attrs["total"] = n_ok
            fo.attrs["done"] = True
        env.close()
        meta[task.name] = dict(replayed=n_all, success=n_ok)
        print(f"task {k}: {n_ok}/{n_all} successful replays kept ({time.time() - t0:.0f}s) -> {out}", flush=True)
    with open(os.path.join(target, "regen_meta.json"), "a") as f:
        f.write(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()

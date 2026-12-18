"""Run a frozen policy on manifest episodes in MuJoCo (LIBERO / LIBERO-Plus) and log them.

The alarm is passive (it never changes the robot's actions), so we roll out
ONCE and score every alarm and baseline OFFLINE from the logs. For this we
save, at every policy query step, the frames the policy saw (both cameras,
plus history frames for Diffusion Policy), the proprio state and the action
chunk the policy produced.

Logged frames are resized to --log_size (default 128, INTER_AREA) to fit Kaggle's ~20 GB output.
This is the same resize Diffusion Policy applies to its 128 px inputs, so for DP the logged frame
IS the policy input. Only the cameras the policy consumes (policy.cams) are logged.

Usage (one process per GPU slice; shards make it resumable and parallel):
  python -m fa.rollout --policy dp --ckpt $FA_DATA/dp_runs/dp_wrist_s0/checkpoints/latest.ckpt \
      --policy_name dp_wrist --manifest $FA_RUNS/manifest.jsonl --shard 0/2
"""
from __future__ import annotations

import argparse
import json
import random
import os
import time
import traceback
from collections import deque

import numpy as np

from fa.libero_tasks import (DUMMY_ACTION, MAX_STEPS, NUM_WAIT_STEPS, get_task_and_init, instruction_for,
                             make_env, state_vec)
from fa.imgutil import area_resize as log_resize
from fa.paths import runs_dir
from fa.policies import load_policy

CAM_KEYS = {"agent": "agentview_image", "wrist": "robot0_eye_in_hand_image"}


def frame(obs):
    return {
        "agent": obs["agentview_image"].copy(),
        "wrist": obs["robot0_eye_in_hand_image"].copy(),
        "state": state_vec(obs),
    }


def run_episode(env, policy, instruction, ep, init_state, seed, log_size=128):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(NUM_WAIT_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)

    hist = deque(maxlen=policy.history)
    for _ in range(policy.history):  # pad history with the first frame (as DP's MultiStepWrapper does)
        hist.append(frame(obs))

    cams = tuple(getattr(policy, "cams", ("agent", "wrist")))
    log = {k: [] for k in (*cams, "state", "chunk", "t")}
    if policy.history > 1:
        log.update({f"prev_{k}": [] for k in (*cams, "state")})

    queue, success, t = deque(), False, 0
    max_steps = MAX_STEPS[ep["suite"]]
    q = 0
    while t < max_steps:
        if not queue:
            chunk = policy.predict(list(hist), instruction, ep["task_idx"], seed=seed * 100003 + q)
            cur = hist[-1]
            for c in cams:
                log[c].append(log_resize(cur[c], log_size))
            log["state"].append(cur["state"]); log["chunk"].append(chunk); log["t"].append(t)
            if policy.history > 1:
                prev = hist[-2]
                for c in cams:
                    log[f"prev_{c}"].append(log_resize(prev[c], log_size))
                log["prev_state"].append(prev["state"])
            queue.extend(chunk[: policy.query_period])
            q += 1
        obs, _, done, _ = env.step(policy.to_env(queue.popleft()))
        hist.append(frame(obs))
        t += 1
        if done:
            success = True
            break
    arrays = {k: np.stack(v) for k, v in log.items()}
    return success, t, arrays


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["oft", "dp", "dummy"], required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--policy_name", required=True, help="label used in results, e.g. dp_wrist, dp_nowrist")
    p.add_argument("--manifest", default=None, help="default $FA_RUNS/manifest.jsonl")
    p.add_argument("--out", default=None, help="default $FA_RUNS/rollouts")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--resolution", type=int, default=256, help="render resolution")
    p.add_argument("--log_size", type=int, default=128, help="logged frame size (0 = render size)")
    p.add_argument("--num_images_in_input", type=int, default=2, help="OFT only: 1 for the no-wrist checkpoint")
    p.add_argument("--unnorm_key", default="")
    p.add_argument("--limit", type=int, default=0, help="debug: stop after N episodes")
    p.add_argument("--shuffle", action="store_true",
                   help="run this shard's episodes in a fixed random order, so a time limit cuts a random "
                        "subset instead of the last tasks/families (resuming keeps the same order)")
    args = p.parse_args()
    args.manifest = args.manifest or runs_dir("manifest.jsonl")
    args.out = args.out or runs_dir("rollouts")

    si, sn = map(int, args.shard.split("/"))
    with open(args.manifest) as f:
        eps = [json.loads(l) for l in f]
    eps = [e for i, e in enumerate(eps) if i % sn == si]
    if args.shuffle:
        random.Random(1234 + si).shuffle(eps)
    out_dir = os.path.join(args.out, args.policy_name)
    os.makedirs(os.path.join(out_dir, "episodes"), exist_ok=True)
    results_path = os.path.join(out_dir, f"results_shard{si}.jsonl")

    suite0 = eps[0]["suite"] if eps else "libero_spatial"
    kw = {}
    if args.policy == "oft":
        kw = dict(num_images_in_input=args.num_images_in_input, unnorm_key=args.unnorm_key)
    policy = load_policy(args.policy, args.ckpt, suite0, **kw)

    env_cache = {}
    n_done = 0
    for ep in eps:
        npz = os.path.join(out_dir, "episodes", f"{ep['ep_id']}.npz")
        if os.path.exists(npz):
            continue
        t0 = time.time()
        try:
            task, init = get_task_and_init(ep)
            key = (task.problem_folder, task.bddl_file)
            if key not in env_cache:
                for e in env_cache.values():
                    e.close()
                env_cache = {key: make_env(task, args.resolution, seed=ep["seed"])}
            env = env_cache[key]
            instruction = instruction_for(ep["suite"], ep["task_idx"])
            env.seed(ep["seed"])
            policy.reset()
            success, n_steps, arrays = run_episode(env, policy, instruction, ep, init, ep["seed"],
                                                 log_size=args.log_size)
            np.savez_compressed(npz, success=success, n_steps=n_steps, **arrays)
            rec = dict(ep, policy=args.policy_name, success=bool(success), n_steps=int(n_steps),
                       instruction=instruction, seconds=round(time.time() - t0, 1), error=None,
                       cams=list(getattr(policy, "cams", ("agent", "wrist"))), log_size=args.log_size,
                       npz_bytes=os.path.getsize(npz))
        except Exception as exc:  # keep going; failed episodes are listed and can be re-run
            traceback.print_exc()
            rec = dict(ep, policy=args.policy_name, success=None, error=repr(exc))
        with open(results_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        n_done += 1
        print(f"[{args.policy_name}] {ep['ep_id']} success={rec.get('success')} ({rec.get('seconds')}s)", flush=True)
        if args.limit and n_done >= args.limit:
            break


if __name__ == "__main__":
    main()

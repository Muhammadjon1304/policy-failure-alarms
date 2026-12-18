"""Build the episode manifest (one JSON line per episode) with leakage-safe splits.

Split rules (proposal Fig. 3):
  * clean CALIBRATION episodes use initial states 0..19   (only their successes set the threshold)
  * clean TEST episodes use initial states 20..49
  * shifted TEST episodes use initial states >= 20 (or the variant's own single init state)
  -> no initial state appears in both calibration and test.
  * demonstrations are a separate dataset and never appear here.
  * the held-out family and the validation-task split are chosen at EVALUATION time
    (fa.evaluate), so one set of rollouts serves every analysis.

Examples:
  # pilot: 1 suite, 2 families, ~20 episodes per condition
  python -m fa.make_manifest --suites libero_spatial --families camera light --pilot --out runs/manifest_pilot.jsonl
  # full
  python -m fa.make_manifest --suites libero_spatial libero_object --rollout_sets 3 --out runs/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

from fa.libero_tasks import CLEAN_TASKS, VISUAL_FAMILIES, plus_tasks
from fa.paths import runs_dir

N_CALIB_INIT = 20
TEST_INIT_START = 20
N_INIT = 50


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object"])
    p.add_argument("--families", nargs="*", default=VISUAL_FAMILIES, help="pass no names for clean-only")
    p.add_argument("--rollout_sets", type=int, default=3, help="independent rollout-seed sets")
    p.add_argument("--clean_calib_per_task", type=int, default=20)
    p.add_argument("--clean_test_per_task", type=int, default=30)
    p.add_argument("--max_per_task_family", type=int, default=0, help="cap shifted variants per (task, family); 0 = all")
    p.add_argument("--levels", nargs="*", type=int, default=None, help="keep only these LIBERO-Plus difficulty levels")
    p.add_argument("--pilot", action="store_true", help="20 episodes per condition, 1 rollout set")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default $FA_RUNS/manifest.jsonl (or manifest_pilot.jsonl)")
    a = p.parse_args()
    a.out = a.out or runs_dir("manifest_pilot.jsonl" if a.pilot else "manifest.jsonl")

    rng = random.Random(a.seed)
    if a.pilot:
        a.rollout_sets, a.clean_calib_per_task, a.clean_test_per_task = 1, 2, 2
    eps = []

    for suite in a.suites:
        n_tasks = len(CLEAN_TASKS[suite])
        for r in range(a.rollout_sets):
            seed = 1000 * r + 7
            for k in range(n_tasks):
                for j in range(a.clean_calib_per_task):
                    eps.append(dict(suite=suite, kind="clean", family="clean", level=0, task_idx=k,
                                    plus_index=None, init_idx=j % N_CALIB_INIT, split="calib", rollout_set=r, seed=seed))
                for j in range(a.clean_test_per_task):
                    eps.append(dict(suite=suite, kind="clean", family="clean", level=0, task_idx=k,
                                    plus_index=None, init_idx=TEST_INIT_START + j % (N_INIT - TEST_INIT_START),
                                    split="test", rollout_set=r, seed=seed))

        variants = plus_tasks(suite, a.families)
        if a.levels:
            variants = [v for v in variants if v["level"] in a.levels]
        groups = defaultdict(list)
        for v in variants:
            groups[(v["task_idx"], v["family"])].append(v)
        cap = 2 if a.pilot else a.max_per_task_family
        for key in sorted(groups):
            vs = groups[key]
            rng.shuffle(vs)
            if cap:
                vs = vs[:cap]
            for v in vs:
                for r in range(a.rollout_sets):
                    eps.append(dict(suite=suite, kind="plus", family=v["family"], level=v["level"],
                                    task_idx=v["task_idx"], plus_index=v["plus_index"], plus_name=v["name"],
                                    init_idx=TEST_INIT_START + r, split="test", rollout_set=r, seed=1000 * r + 7))

    for i, e in enumerate(eps):
        tag = e["family"] if e["kind"] == "plus" else e["split"]
        e["ep_id"] = f"{e['suite'].replace('libero_', '')}_{tag}_{i:06d}"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")

    cnt = defaultdict(int)
    for e in eps:
        cnt[(e["suite"], e["family"], e["split"])] += 1
    for k in sorted(cnt):
        print(k, cnt[k])
    print("total episodes:", len(eps))


if __name__ == "__main__":
    main()

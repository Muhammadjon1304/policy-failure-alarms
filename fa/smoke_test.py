"""MuJoCo / LIBERO-Plus smoke test: builds one clean env and one env per visual family,
steps it, and saves both camera images to PNG so you can SEE that rendering and perturbations work.

  MUJOCO_GL=egl python -m fa.smoke_test --out runs/smoke
"""
import argparse
import os
import time

import imageio
import numpy as np

from fa.libero_tasks import (DUMMY_ACTION, VISUAL_FAMILIES, clean_init_states, clean_task, instruction_for, make_env,
                             plus_init_states, plus_task, plus_tasks)


def snap(env, init, path, n=10):
    env.reset()
    obs = env.set_init_state(init)
    t0 = time.time()
    for _ in range(n):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    dt = (time.time() - t0) / n
    img = np.concatenate([obs["agentview_image"][::-1, ::-1], obs["robot0_eye_in_hand_image"][::-1, ::-1]], 1)
    imageio.imwrite(path, img)
    return dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--out", default="runs/smoke")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"))
    import mujoco
    print("mujoco version", mujoco.__version__)

    env, instr = make_env(clean_task(a.suite, 0)), instruction_for(a.suite, 0)
    dt = snap(env, clean_init_states(a.suite, 0)[0], f"{a.out}/clean.png")
    print(f"clean OK: '{instr}'  {dt * 1000:.0f} ms/step")
    env.close()

    for fam in VISUAL_FAMILIES:
        v = [x for x in plus_tasks(a.suite, [fam]) if x["task_idx"] == 0][0]
        env, instr = make_env(plus_task(a.suite, v["plus_index"])), instruction_for(a.suite, 0)
        inits = np.asarray(plus_init_states(a.suite, v["plus_index"]))
        inits = inits[None] if inits.ndim == 1 else inits
        try:
            dt = snap(env, inits[0], f"{a.out}/{fam}.png")
        except Exception as exc:
            print(f"{fam:10s} FAILED: {exc!r}  (missing LIBERO-Plus assets? see step 3)")
            continue
        print(f"{fam:10s} OK: {v['name'][-40:]}  '{instr}'  {dt * 1000:.0f} ms/step")
        env.close()
    print(f"images in {a.out}/  (left: third-person, right: wrist; rotated upright)")


if __name__ == "__main__":
    main()

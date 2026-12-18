"""Task bookkeeping for clean LIBERO tasks and LIBERO-Plus perturbed tasks.

LIBERO-Plus replaces the `libero` package. Its benchmark classes only list
*perturbed* tasks (e.g. 2402 for libero_spatial), so clean tasks are built
here directly from the original .bddl / .pruned_init files, which LIBERO-Plus
still ships.

Facts this file relies on (checked against the LIBERO-Plus repo):
  * task_classification.json id == benchmark index + 1
  * every perturbed task name starts with its clean task name
  * Sensor-noise variants are applied inside env.step() to agentview only
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict, List

import numpy as np
import torch

from libero.libero import get_libero_path
from libero.libero.benchmark import Task, get_benchmark_dict
from libero.libero.envs import OffScreenRenderEnv

# Visual families used in the project (Language and Robot-Initial-State are out of scope).
FAMILY_SHORT = {
    "Camera Viewpoints": "camera",
    "Light Conditions": "light",
    "Background Textures": "background",
    "Objects Layout": "layout",
    "Sensor Noise": "noise",
}
VISUAL_FAMILIES = list(FAMILY_SHORT.values())

# Max control steps per episode (same values as openvla-oft run_libero_eval.py).
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
NUM_WAIT_STEPS = 10
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]

CLEAN_TASKS: Dict[str, List[str]] = {
    "libero_spatial": [
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
    ],
    "libero_object": [
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "pick_up_the_cream_cheese_and_place_it_in_the_basket",
        "pick_up_the_salad_dressing_and_place_it_in_the_basket",
        "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
        "pick_up_the_ketchup_and_place_it_in_the_basket",
        "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
        "pick_up_the_butter_and_place_it_in_the_basket",
        "pick_up_the_milk_and_place_it_in_the_basket",
        "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
        "pick_up_the_orange_juice_and_place_it_in_the_basket",
    ],
}


# ---------------------------------------------------------------- clean tasks
def clean_task(suite: str, k: int) -> Task:
    name = CLEAN_TASKS[suite][k]
    return Task(
        name=name,
        language=" ".join(name.split("_")),
        problem="Libero",
        problem_folder=suite,
        bddl_file=f"{name}.bddl",
        init_states_file=f"{name}.pruned_init",
    )


def clean_init_states(suite: str, k: int) -> np.ndarray:
    t = clean_task(suite, k)
    path = os.path.join(get_libero_path("init_states"), suite, t.init_states_file)
    return torch.load(path, weights_only=False)  # LIBERO's own init-state files (numpy arrays)


class CleanSuite:
    """Duck-types libero.benchmark.Benchmark for the 10 clean tasks of a suite.
    Used to run openvla-oft's regenerate_libero_dataset.py under LIBERO-Plus."""

    def __init__(self, suite: str):
        self.name = suite
        self.tasks = [clean_task(suite, k) for k in range(len(CLEAN_TASKS[suite]))]
        self.n_tasks = len(self.tasks)

    def get_num_tasks(self):
        return self.n_tasks

    def get_task(self, i):
        return self.tasks[i]

    def get_task_names(self):
        return [t.name for t in self.tasks]

    def get_task_init_states(self, i):
        return clean_init_states(self.name, i)


# -------------------------------------------------------------- plus tasks
@lru_cache(maxsize=None)
def _classification() -> dict:
    path = os.path.join(os.path.dirname(get_benchmark_dict.__code__.co_filename), "task_classification.json")
    with open(path) as f:
        return json.load(f)


@lru_cache(maxsize=None)
def plus_suite(suite: str):
    return get_benchmark_dict()[suite]()


def base_task_index(suite: str, plus_name: str) -> int:
    """Index of the clean task this perturbed task was derived from (longest prefix match)."""
    best, best_len = -1, -1
    for k, n in enumerate(CLEAN_TASKS[suite]):
        if plus_name.startswith(n) and len(n) > best_len:
            best, best_len = k, len(n)
    if best < 0:
        raise ValueError(f"cannot map {plus_name} to a clean task")
    return best


def plus_tasks(suite: str, families=VISUAL_FAMILIES) -> List[dict]:
    out = []
    for rec in _classification()[suite]:
        fam = FAMILY_SHORT.get(rec["category"])
        if fam is None or fam not in families:
            continue
        out.append(
            dict(
                plus_index=rec["id"] - 1,
                name=rec["name"],
                family=fam,
                level=rec["difficulty_level"],
                task_idx=base_task_index(suite, rec["name"]),
            )
        )
    return out


def plus_task(suite: str, plus_index: int) -> Task:
    return plus_suite(suite).get_task(plus_index)


def plus_init_states(suite: str, plus_index: int) -> np.ndarray:
    return plus_suite(suite).get_task_init_states(plus_index)


# ------------------------------------------------------------------- envs
def instruction_for(suite: str, task_idx: int) -> str:
    """The instruction the policies were TRAINED with: the clean task's file name with
    underscores -> spaces (this is how LIBERO / the OpenVLA RLDS data define it).
    NOT the .bddl ':language' text ("Pick the akita black bowl ..."), and NOT LIBERO-Plus's
    file-derived text for perturbed tasks, which carries suffixes like 'table 1' or 'view 0 0 100 ...'.
    Perturbed episodes therefore get exactly the clean instruction (language is out of scope)."""
    return " ".join(CLEAN_TASKS[suite][task_idx].split("_"))


def make_env(task: Task, resolution: int = 256, seed: int = 0):
    """Create an offscreen MuJoCo env (rendering backend from MUJOCO_GL, use 'egl' on GPU servers)."""
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env


def get_task_and_init(ep: dict):
    """Resolve a manifest episode -> (Task, init_state)."""
    if ep["kind"] == "clean":
        task = clean_task(ep["suite"], ep["task_idx"])
        inits = clean_init_states(ep["suite"], ep["task_idx"])
    else:
        task = plus_task(ep["suite"], ep["plus_index"])
        inits = plus_init_states(ep["suite"], ep["plus_index"])
    inits = np.asarray(inits)
    if inits.ndim == 1:
        inits = inits[None]
    init = inits[ep["init_idx"] % len(inits)]
    return task, init


def state_vec(obs) -> np.ndarray:
    """8-d proprio used by both policies: eef pos (3), axis-angle (3), gripper qpos (2)."""
    from robosuite.utils.transform_utils import quat2axisangle

    return np.concatenate(
        [obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]
    ).astype(np.float32)

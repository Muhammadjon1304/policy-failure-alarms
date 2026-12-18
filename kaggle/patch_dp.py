"""Patch the upstream diffusion_policy repo for Kaggle's current Python / library versions (idempotent).

  python kaggle/patch_dp.py <path to diffusion_policy repo>

Each patch is (file, old text, new text). A patch whose old text is gone is skipped (already applied or
upstream changed); a patch whose new text is missing afterwards fails loudly.
"""
import os
import sys

PATCHES = [
    # diffusers >= 0.2x: Union/Optional/Optimizer are no longer importable from diffusers.optimization
    ("diffusion_policy/model/common/lr_scheduler.py",
     """from diffusers.optimization import (
    Union, SchedulerType, Optional,
    Optimizer, TYPE_TO_SCHEDULER_FUNCTION
)""",
     """from typing import Optional, Union
from torch.optim import Optimizer
from diffusers.optimization import SchedulerType, TYPE_TO_SCHEDULER_FUNCTION"""),
]


def main(root):
    for rel, old, new in PATCHES:
        fp = os.path.join(root, rel)
        s = open(fp).read()
        if old in s:
            s = s.replace(old, new)
            open(fp, "w").write(s)
            print("patched", rel)
        elif new in s:
            print("already patched", rel)
        else:
            raise SystemExit(f"patch_dp: neither old nor new text found in {rel}; upstream changed, check it")


if __name__ == "__main__":
    main(sys.argv[1])

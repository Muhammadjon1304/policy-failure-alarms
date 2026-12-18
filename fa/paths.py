"""Default locations, overridable with environment variables.

  FA_DATA  datasets, demos, memory, DP checkpoints   (default ~/data;  Kaggle: /kaggle/working/data)
  FA_RUNS  manifests, rollouts, scores, eval reports  (default ./runs;  Kaggle: /kaggle/working/runs)

Every CLI still accepts explicit paths; these only supply the defaults.
"""
import os


def data_dir(*parts: str) -> str:
    return os.path.join(os.path.expanduser(os.environ.get("FA_DATA", "~/data")), *parts)


def runs_dir(*parts: str) -> str:
    return os.path.join(os.path.expanduser(os.environ.get("FA_RUNS", "runs")), *parts)

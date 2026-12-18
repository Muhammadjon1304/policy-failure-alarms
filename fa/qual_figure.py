"""Qualitative figure for the paper: live frame + changed-patch mask + alarm curves.

One row per (policy, episode). Columns:
  1. third-person frame the policy saw at one query step (rotated 180 deg for display only;
     logged frames are in raw MuJoCo orientation, which is upside down),
  2. the same frame with the localised changed patches (omega, agent camera) shaded,
  3. windowed score / lambda over time for cf_drift and dino_knn (alarm when > 1).

All values come from runs/scores, runs/rollouts episode files and runs/eval/summary.json
(lambda and window chosen by fa.evaluate). Nothing is hand-entered.

  python -m fa.qual_figure --rows dp_wrist:spatial_camera_000516 dp_nowrist:spatial_camera_000516 \
      dp_wrist:spatial_camera_000548 --out results/qualitative.pdf
"""
import argparse
import json
import os

import numpy as np

from fa.evaluate import windowed

NAMES = {"dp_wrist": "DP-wrist", "dp_nowrist": "DP-nowrist"}


def load_row(runs, summary, policy, ep_id, methods=("cf_drift", "dino_knn")):
    ep = np.load(os.path.join(runs, "rollouts", policy, "episodes", f"{ep_id}.npz"))
    curves = {}
    for m in methods:
        z = np.load(os.path.join(runs, "scores", policy, m, f"{ep_id}.npz"))
        s = summary[f"{policy}/{m}"]
        curves[m] = dict(t=z["t"], D=windowed(z["d"], s["window"]) / s["lambda"],
                         omega=z["omega"] if m == "cf_drift" else None)
    return ep, curves


def pick_query(curves):
    """Query shown in the image columns: the one with the highest cf_drift score."""
    return int(np.argmax(curves["cf_drift"]["D"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--eval", default="runs/eval")
    p.add_argument("--rows", nargs="+", required=True, help="policy:ep_id")
    p.add_argument("--out", default="results/qualitative.pdf")
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.load(open(os.path.join(a.eval, "summary.json")))
    n = len(a.rows)
    fig, axes = plt.subplots(n, 3, figsize=(7.0, 1.95 * n), gridspec_kw=dict(width_ratios=[1, 1, 2.2]))
    axes = np.atleast_2d(axes)
    for r, spec in enumerate(a.rows):
        policy, ep_id = spec.split(":")
        ep, curves = load_row(a.runs, summary, policy, ep_id)
        q = pick_query(curves)
        img = ep["agent"][q]
        H = img.shape[0]
        om = curves["cf_drift"]["omega"][q, 0].astype(float)          # agent camera slot
        mask = np.kron(om, np.ones((H // om.shape[0], H // om.shape[1])))
        disp = lambda x: np.rot90(x, 2)                               # display orientation only
        axes[r, 0].imshow(disp(img))
        over = img.astype(float) / 255.0
        over = over * (1 - 0.55 * mask[..., None]) + 0.55 * mask[..., None] * np.array([1.0, 0.15, 0.1])
        axes[r, 1].imshow(disp(over))
        for c in (0, 1):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        outcome = "success" if bool(ep["success"]) else "failure"
        axes[r, 0].set_ylabel(f"{NAMES.get(policy, policy)}\n{outcome}", fontsize=7)
        axes[r, 0].set_title(f"step {int(ep['t'][q])}", fontsize=6, pad=2)
        axes[r, 1].set_title(f"changed patches ({int(om.sum())}/{om.size})", fontsize=6, pad=2)
        ax = axes[r, 2]
        for m, col, lab in (("cf_drift", "C3", "CF drift (ours)"), ("dino_knn", "C0", "DINOv2 $k$-NN")):
            c = curves[m]
            ax.plot(c["t"], c["D"], color=col, lw=1.1, label=lab)
        ax.axhline(1.0, color="0.3", ls="--", lw=0.8, label="threshold $\\lambda$")
        ax.axvline(int(ep["t"][q]), color="0.75", lw=0.6)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=6)
        ax.set_ylabel("score / $\\lambda$", fontsize=6)
        if r == n - 1:
            ax.set_xlabel("control step", fontsize=6)
        if r == 0:
            ax.legend(fontsize=5.5, frameon=False, loc="upper right", ncol=3)
        ax.set_title(f"{ep_id} ({'alarm' if curves['cf_drift']['D'].max() > 1 else 'no alarm'} by CF drift)",
                     fontsize=6, pad=2)
    fig.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

"""Replay demo: step through logged episodes and show when each alarm fires.

This is a REPLAY, not live inference: the robot episodes were simulated and scored on a
Kaggle GPU; here we read the logged frames, the changed-patch masks and the per-query scores,
apply the window and threshold chosen by fa.evaluate, and show what the alarm would say at
every query. It runs on a laptop CPU in seconds.

  python -m fa.demo                                        # text replay of the default episodes
  python -m fa.demo --delay 0.2                            # slower, for showing live
  python -m fa.demo --rows dp_wrist:spatial_camera_000548  # one episode
  python -m fa.demo --video results/demo.mp4               # also render a video (needs ffmpeg)
"""
import argparse
import json
import os
import time

import numpy as np

from fa.qual_figure import NAMES, load_row

# Chosen by hand to show both sides: one shift the alarm judges correctly for both policies, and
# one where it is wrong for both (a missed failure and a false alarm). Not a random sample.
DEFAULT_ROWS = ["dp_wrist:spatial_camera_000516", "dp_nowrist:spatial_camera_000516",
                "dp_wrist:spatial_light_000378", "dp_nowrist:spatial_light_000378"]
METHODS = (("cf_drift", "Action drift (ours)", "#c0392b"), ("dino_knn", "DINOv2 k-NN (baseline)", "#2471a3"))


def first_alarm(curve):
    """Env step of the first query whose windowed score exceeds the threshold, or None."""
    hit = np.where(curve["D"] > 1.0)[0]
    return int(curve["t"][hit[0]]) if len(hit) else None


def verdict(alarm_step, success):
    if alarm_step is None:
        return "no alarm, correct" if success else "MISSED FAILURE"
    return f"FALSE ALARM at step {alarm_step}" if success else f"failure detected at step {alarm_step}"


def load_episode(runs, summary, spec):
    policy, ep_id = spec.split(":")
    ep, curves = load_row(runs, summary, policy, ep_id)
    family = ep_id.split("_")[1]
    return dict(policy=policy, ep_id=ep_id, family=family, ep=ep, curves=curves,
                success=bool(ep["success"]), n_steps=int(ep["n_steps"]))


def print_episode(e, delay=0.0):
    print(f"\n=== {NAMES.get(e['policy'], e['policy'])} | {e['ep_id']} | shift: {e['family']} ===")
    print("scores are divided by their threshold: above 1.00 = alarm")
    print(f"{'step':>5} {'changed':>9} {'ours':>7} {'k-NN':>7}")
    cf, nn = e["curves"]["cf_drift"], e["curves"]["dino_knn"]
    for q, t in enumerate(cf["t"]):
        om = cf["omega"][q, 0]
        mark = lambda v: f"{v:6.2f}{'!' if v > 1 else ' '}"
        print(f"{int(t):>5} {int(om.sum()):>5}/{om.size} {mark(cf['D'][q])} {mark(nn['D'][q])}", flush=True)
        if delay:
            time.sleep(delay)
    print(f"real outcome: {'SUCCESS' if e['success'] else 'FAILURE'} after {e['n_steps']} steps")
    for m, label, _ in METHODS:
        print(f"  {label:<24} {verdict(first_alarm(e['curves'][m]), e['success'])}")


def render_video(episodes, out, fps=10, hold=5, end_hold=45, card=45):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    flip = lambda x: np.rot90(x, 2)          # raw MuJoCo frames are upside down; display only
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with writer.saving(fig, out, dpi=100):
        fig.text(0.5, 0.64, "Can a robot tell harmless from harmful visual change?", ha="center", fontsize=27,
                 weight="bold")
        fig.text(0.5, 0.45, "Replay of logged LIBERO-Plus test episodes, chosen to show two successes and two mistakes.\n"
                 "Each alarm is shown as score / threshold: above 1 it fires.", ha="center", fontsize=17,
                 linespacing=1.6)
        fig.text(0.5, 0.28, "Simulated and scored offline on Kaggle GPUs; not live inference.", ha="center",
                 fontsize=14, color="0.35")
        for _ in range(card):
            writer.grab_frame()
        for k, e in enumerate(episodes):
            cf = e["curves"]["cf_drift"]
            n = len(cf["t"])
            top = max(1.3, 1.1 * max(e["curves"][m]["D"].max() for m, _, _ in METHODS))
            for q in range(n):
                last = q == n - 1
                fig.clf()
                fig.text(0.04, 0.93, f"{k + 1}/{len(episodes)}   {NAMES.get(e['policy'], e['policy'])}",
                         fontsize=23, weight="bold")
                fig.text(0.04, 0.885, f"{e['ep_id']}   shift: {e['family']}   step {int(cf['t'][q])}",
                         fontsize=13, color="0.35")
                img = e["ep"]["agent"][q]
                om = cf["omega"][q, 0].astype(float)
                mask = np.kron(om, np.ones((img.shape[0] // om.shape[0], img.shape[1] // om.shape[1])))[..., None]
                over = img / 255.0 * (1 - 0.5 * mask) + 0.5 * mask * np.array([1.0, 0.15, 0.1])
                for x, im, title in ((0.04, img, "what the robot sees"),
                                     (0.285, over, f"changed patches: {int(om.sum())}/{om.size}")):
                    ax = fig.add_axes([x, 0.40, 0.23, 0.41])
                    ax.imshow(flip(im), interpolation="bicubic")
                    ax.set_title(title, fontsize=13)
                    ax.axis("off")
                ax = fig.add_axes([0.59, 0.43, 0.38, 0.37])
                for m, label, col in METHODS:
                    c = e["curves"][m]
                    ax.plot(c["t"][:q + 1], c["D"][:q + 1], color=col, lw=2.6, label=label)
                    ax.plot(c["t"][q], c["D"][q], "o", color=col)
                ax.axhline(1, color="0.25", ls="--", lw=1.3, label="alarm threshold")
                ax.set_xlim(0, max(int(cf["t"][-1]), 1))
                ax.set_ylim(0, top)
                ax.set_xlabel("control step", fontsize=12)
                ax.set_ylabel("score / threshold", fontsize=12)
                ax.spines[["top", "right"]].set_visible(False)
                fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.555, 0.89), ncol=3,
                           fontsize=10, frameon=False, columnspacing=1.0, handlelength=1.4)
                for y, (m, label, col) in zip((0.25, 0.17), METHODS):
                    a = first_alarm(e["curves"][m])
                    fired = a is not None and a <= cf["t"][q]
                    fig.text(0.04, y, label, fontsize=17, color=col, weight="bold")
                    if last:
                        s = verdict(a, e["success"])
                        bad = s.startswith(("FALSE", "MISSED"))
                        fig.text(0.34, y, s, fontsize=17, weight="bold", color="#b9470e" if bad else "#1e7b3a")
                    else:
                        fig.text(0.34, y, f"ALARM since step {a}" if fired else "quiet", fontsize=17,
                                 color="black" if fired else "0.5")
                if last:
                    fig.text(0.04, 0.065, f"Real outcome: {'SUCCESS' if e['success'] else 'FAILURE'} "
                             f"after {e['n_steps']} steps", fontsize=21, weight="bold")
                for _ in range(end_hold if last else hold):
                    writer.grab_frame()
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--eval", default="runs/eval")
    p.add_argument("--rows", nargs="+", default=DEFAULT_ROWS, help="policy:ep_id")
    p.add_argument("--delay", type=float, default=0.0, help="seconds between printed queries")
    p.add_argument("--video", help="write an mp4 here")
    a = p.parse_args()
    with open(os.path.join(a.eval, "summary.json")) as f:
        summary = json.load(f)
    episodes = [load_episode(a.runs, summary, r) for r in a.rows]
    for e in episodes:
        print_episode(e, a.delay)
    if a.video:
        render_video(episodes, a.video)
        print("\nwrote", a.video)


if __name__ == "__main__":
    main()

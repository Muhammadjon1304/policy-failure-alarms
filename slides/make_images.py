"""Images for the slides and the poster, from logged episodes (run from the repo root)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from fa.demo import load_episode

OUT = "slides/img"
summary = json.load(open("runs/eval/summary.json"))


def frame_and_mask(e, q):
    img = e["ep"]["agent"][q]
    om = e["curves"]["cf_drift"]["omega"][q, 0]
    mask = np.kron(om, np.ones((8, 8)))[..., None]
    return np.rot90(img, 2), np.rot90(mask, 2)


def save(arr, name):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.BICUBIC)
    im.save(f"{OUT}/{name}.png")


def tint(img, mask, rgb, a=0.5):
    return img * (1 - a * mask) + a * mask * np.array(rgb)


cam = load_episode("runs", summary, "dp_wrist:spatial_camera_000516")
light = load_episode("runs", summary, "dp_wrist:spatial_light_000378")
img, _ = frame_and_mask(cam, 8)
save(img, "camera_frame")
img, mask = frame_and_mask(light, 11)
print("light step", int(light["ep"]["t"][11]), "changed patches", int(mask.sum() / 64))
save(img, "light_frame")
save(tint(img, mask, [235, 60, 40]), "light_patches")
save(tint(img, mask, [40, 170, 120], 0.6), "light_replaced_schematic")


def curve(specs, name, methods, size=(6, 4)):
    fig, ax = plt.subplots(figsize=size)
    for spec, m, col, label in specs:
        c = load_episode("runs", summary, spec)["curves"][m]
        ax.plot(c["t"], c["D"], color=col, lw=4, label=label)
    ax.axhline(1, color="0.25", ls="--", lw=2.5)
    ax.text(0, 1.04, "alarm threshold", fontsize=17, color="0.25")
    ax.set_xlabel("control step", fontsize=18)
    ax.set_ylabel("score / threshold", fontsize=18)
    ax.tick_params(labelsize=15)
    ax.set_ylim(0, 2.2)
    ax.spines[["top", "right"]].set_visible(False)
    if methods:
        ax.legend(fontsize=16, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=200)


curve([("dp_wrist:spatial_camera_000548", "cf_drift", "#C0392B", "")], "alarm_curve", False)

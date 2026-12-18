"""Images for the slides and the poster, from logged episodes and smoke-test renders (run from the repo root)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from fa.demo import load_episode
from fa.evaluate import load_method, load_results

OUT = "slides/img"
summary = json.load(open("runs/eval/summary.json"))
OURS, KNN, NAVY, GOLD = "#C0392B", "#3A64B0", "#05164E", "#CC9C32"
plt.rcParams.update({"font.family": "Arial", "axes.edgecolor": "#5B6478", "axes.labelcolor": "#0B1230",
                     "xtick.color": "#0B1230", "ytick.color": "#0B1230"})


def save(arr, name, size=1024):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((size, size), Image.BICUBIC).save(f"{OUT}/{name}.png")


def frame_and_mask(e, q):
    om = e["curves"]["cf_drift"]["omega"][q, 0]
    return np.rot90(e["ep"]["agent"][q], 2), np.rot90(np.kron(om, np.ones((8, 8)))[..., None], 2)


def tint(img, mask, rgb, a=0.5):
    return img * (1 - a * mask) + a * mask * np.array(rgb)


ep = lambda spec: load_episode("runs", summary, spec)
cam, light_w, light_n = ep("dp_wrist:spatial_camera_000516"), ep("dp_wrist:spatial_light_000378"), ep("dp_nowrist:spatial_light_000378")
save(frame_and_mask(cam, 8)[0], "camera_frame")
img, mask = frame_and_mask(light_w, 11)
save(img, "light_frame"); save(tint(img, mask, [235, 60, 40]), "light_patches"); save(tint(img, mask, [40, 170, 120], 0.6), "light_replaced_schematic")
save(frame_and_mask(light_n, 8)[0], "light_frame_nowrist")

# smoke-test renders: left half = third-person camera, right half = wrist camera (already upright)
for f in ["clean", "camera", "light", "background", "layout", "noise"]:
    im = np.asarray(Image.open(f"runs_dl/00/runs/smoke_egl/{f}.png").convert("RGB"))
    save(im[:, :256], f"fam_{f}", 768)
    if f == "clean":
        save(im[:, 256:], "fam_clean_wrist", 768)


def curve(specs, name, size=(6.4, 3.4), legend=True, ylim=None, thr_text=True, fs=16):
    fig, ax = plt.subplots(figsize=size)
    for spec, m, col, name_ in specs:
        c = ep(spec)["curves"][m]
        ax.plot(c["t"], c["D"], color=col, lw=3.5, label=name_)
    ax.axhline(1, color="0.2", ls="--", lw=2, label=None if thr_text else "alarm threshold")
    if thr_text:
        ax.text(ax.get_xlim()[1], 0.95, "alarm threshold ", fontsize=fs - 1, color="0.2", va="top", ha="right")
    ax.set_xlabel("control step", fontsize=fs); ax.set_ylabel("score / threshold", fontsize=fs)
    ax.tick_params(labelsize=fs - 2); ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, ylim or ax.get_ylim()[1] * 1.08)
    if legend:
        ax.legend(fontsize=fs - 1, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=len(specs) + (0 if thr_text else 1), handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=200, transparent=False); plt.close(fig)


curve([("dp_wrist:spatial_camera_000548", "cf_drift", OURS, "")], "alarm_curve", (4.2, 3.4), legend=False, ylim=2.2, fs=18)
both = lambda spec: [(spec, "cf_drift", OURS, "Action drift (ours)"), (spec, "dino_knn", KNN, "DINOv2 k-NN (baseline)")]
curve(both("dp_wrist:spatial_camera_000516"), "curves_camera516_wrist", ylim=1.75)
curve(both("dp_wrist:spatial_light_000378"), "curves_light378_wrist", (6.4, 3.0), ylim=2.3, thr_text=False, fs=13)
curve(both("dp_nowrist:spatial_light_000378"), "curves_light378_nowrist", (6.4, 3.0), ylim=2.3, thr_text=False, fs=13)

# backup: how the threshold is chosen (real calibration scores of the drift alarm, DP-wrist)
s = summary["dp_wrist/cf_drift"]
recs = load_results("runs/rollouts", "dp_wrist")
sc = load_method("runs/scores", "dp_wrist", "cf_drift", recs, s["window"])
cal = np.sort([sc[i]["S"] for i in recs if i in sc and recs[i]["split"] == "calib" and recs[i]["success"]])
n, k = len(cal), int(np.ceil((len(cal) + 1) * 0.95))
assert n == s["n_calib"] and abs(cal[k - 1] - s["lambda"]) < 1e-9
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(np.arange(1, n + 1), cal, color=["#9FB3D9"] * (k - 1) + [GOLD] + ["#9FB3D9"] * (n - k), width=1.0)
ax.axhline(cal[k - 1], color=NAVY, ls="--", lw=2)
ax.annotate(f"#{k} of {n} = threshold", (k, cal[k - 1]), xytext=(k - 95, cal[k - 1] * 1.35), fontsize=15, color=NAVY,
            arrowprops=dict(arrowstyle="->", color=NAVY))
ax.set_xlabel("clean successful calibration episodes, sorted", fontsize=15); ax.set_ylabel("highest alarm score", fontsize=15)
ax.tick_params(labelsize=13); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/threshold_sorted.png", dpi=200); plt.close(fig)
print("calibration", n, "k", k)

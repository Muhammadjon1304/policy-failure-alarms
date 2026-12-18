# Policy-Aware Failure Alarms for Visuomotor Imitation Policies

Computer Vision final project (P20, group CS3-23), Central Asian University, Fall 2026–2027.

Paper: [`main.pdf`](main.pdf) · Poster: [`poster/Failure_Alarms_Poster.pdf`](poster/Failure_Alarms_Poster.pdf)

| Member | Student ID |
|---|---|
| Muhammadjon Parpiyev | 230274 |
| Shohjahon Razzoqov | 230385 |
| Mardonali Fayzullayev | 230423 |

## The question

A robot policy (a neural network that maps camera images to arm actions) fails under some visual
changes and ignores others. Most failure alarms fire on any *unfamiliar* image, so they also fire when
the robot is doing fine. We ask the policy instead:

1. find the image patches that differ from demonstration frames (DINOv2 features);
2. replace them with what the nearest demonstration frame shows at the same place;
3. run the policy on the real and the edited image with the same diffusion noise;
4. raise an alarm if the action changes more than a threshold calibrated on clean, successful episodes.

**At the same 5% target for clean false alarms, does this give fewer false alarms on shifted episodes
that still succeed (sFAR), without detecting fewer failures (TPR)?**

## Main result: mixed

Test tasks 2–9 of LIBERO-Spatial; per policy, 99 successful and 139 failed shifted episodes.
Percentages; 95% bootstrap intervals in brackets.

| Policy | Alarm | sFAR ↓ | TPR ↑ |
|---|---|---|---|
| DP-wrist (front + wrist camera) | **Action drift (ours)** | **14.1** [5.8, 62.3] | 85.6 [62.0, 100.0] |
| | DINOv2 k-NN | 82.8 [74.2, 89.6] | 99.3 [97.7, 100.0] |
| | DINOv2 Mahalanobis | 90.9 [77.9, 95.8] | 100.0 [97.1, 100.0] |
| | Whole-image swap (ablation) | 10.1 [1.1, 18.3] | 65.5 [35.0, 84.7] |
| DP-nowrist (front camera only) | **Action drift (ours)** | 82.8 [33.7, 90.0] | 99.3 [89.6, 100.0] |
| | DINOv2 k-NN | 70.7 [61.2, 81.8] | 90.6 [84.3, 97.0] |
| | DINOv2 Mahalanobis | 88.9 [80.4, 95.0] | 100.0 [98.5, 100.0] |
| | Whole-image swap (ablation) | 26.3 [16.1, 38.6] | 85.6 [79.3, 93.4] |

The hypothesis is supported for DP-wrist and not for DP-nowrist. The simpler whole-image swap has a
lower sFAR than our full method on both policies, so the patch-level step is not shown to matter. All
tables, including per-family and held-out-family results, are in
[`runs/eval/report.md`](runs/eval/report.md).

## Reproduce the results (CPU, a few minutes)

The per-query scores and episode outcomes are in `runs/`, so no GPU or simulator is needed.
Run everything from the repository root with Python 3.10.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Every metric and confidence interval -> runs/eval/report.md (about 40 s)
python -m fa.evaluate --rollouts runs/rollouts --scores runs/scores \
  --policies dp_wrist dp_nowrist \
  --methods cf_drift cf_drift_tau995 dino_knn dino_maha random_loc neutral_fill whole_image \
  --windows 1 3 5 --alpha 0.05 --val_tasks 0 1 --reference dino_knn --out runs/eval

# 2. LaTeX tables, numbers and the same-shift figure used by main.tex -> results/
python -m fa.paper_tables --eval runs/eval --out results

# 3. Tests
python -m pytest tests -q
```

Step 1 is deterministic: it reproduces `runs/eval/report.md` exactly.

## Demo

```bash
python -m fa.demo --delay 0.2                  # step through four logged episodes
python -m fa.demo --video results/demo.mp4     # render the video (needs ffmpeg)
```

The demo **replays** logged episodes; it doesn't run the robot policy live, which needs a GPU. The four
episodes were chosen by hand to show two correct decisions and two mistakes of our alarm.

## Reproduce from scratch (free Kaggle GPUs)

[`KAGGLE.md`](KAGGLE.md) is the full runbook. The notebooks are in `kaggle/nb/`:

| Notebook | Does |
|---|---|
| `fa-01-smoke-and-data` | renders all five shift families, regenerates demos, builds the training sets |
| `fa-02-train-dp` | trains both policies (one ~10.5 h session on two T4 GPUs) |
| `fa-06-run-shard` | rollouts, demonstration memory and all scores (resumable over several sessions) |
| `fa-07-zip-scores` | packs the scores for download |

## Key settings

| Setting | Value |
|---|---|
| Policies | Diffusion Policy, DDIM with 16 inference steps, batch size 64, training seed 0 |
| Training | stopped by the session limit at 43 epochs (DP-wrist) and 59 epochs (DP-nowrist) |
| Episodes | 598 per policy: clean, camera, light, background, layout and sensor noise |
| Frames | 128×128 px, scored every 8 control steps, at most 220 steps per episode |
| Change localisation | DINOv2 ViT-S/14, 16×16 patches, k = 8 neighbours, 0.99 quantile threshold |
| Alarm threshold | split conformal, α = 0.05, on clean successful calibration episodes |
| Window | 1, 3 or 5 queries, chosen on validation tasks 0–1, which are never reported |
| Splits | clean calibration: initial states 0–19; clean test: 20–49; shifted test: ≥ 20 |
| Simulator | `mujoco==3.2.6`, `robosuite==1.4.1` (newer MuJoCo breaks this robosuite) |

## Limitations

One task suite, one training seed, simulation only, and wide confidence intervals. The closest
published alarms (FIPER, FAIL-Detect and STAC) were **not** run. Under camera shift almost every patch
is marked as changed, so the method becomes close to a whole-image swap.

## Layout

| Path | Contents |
|---|---|
| `fa/score.py` | the alarm, its ablations and the DINOv2 baselines |
| `fa/policies.py` | policy wrapper with shared-noise prediction |
| `fa/memory.py`, `fa/dino.py` | demonstration memory and patch features |
| `fa/rollout.py`, `fa/make_manifest.py` | simulation and the episode list with its splits |
| `fa/evaluate.py` | thresholds, metrics, confidence intervals, held-out families |
| `fa/demo.py` | replay demo |
| `runs/`, `results/` | outcomes and scores; generated tables and figures |
| `main.tex`, `main.pdf` | the paper |
| `poster/`, `slides/` | A1 poster and slides (CAU colours), built by `slides/build_poster.js` and `slides/build_deck.js` from `runs/eval/summary.json` |
| `docs/` | study guide, slide script, questions and answers; longer version of the paper |
| `docs/README_paid_gpu.md` | the original plan for a paid GPU with OpenVLA-OFT, which was not run |

## Data, code and assistance

- Simulation tasks and demonstrations: [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
- Visual shifts: [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and its
  [assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus).
- Policy code: [Diffusion Policy](https://github.com/real-stanford/diffusion_policy).
- Image features: [DINOv2](https://github.com/facebookresearch/dinov2).
- Compute: free Kaggle Notebooks.
- AI assistance: Claude (Anthropic) was used to help write and test code, run the evaluation and draft
  text, including this README, the demo, the poster and the slides. Result numbers come from the evaluation output.

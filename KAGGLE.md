# KAGGLE.md — free runbook (Kaggle Notebooks + your Mac)

`docs/README_paid_gpu.md` is the original paid-GPU runbook (kept for reference). This file is the plan we actually run:
**all GPU work on free Kaggle notebooks, everything else on the Mac.**

Kaggle limits (checked Nov 2026, they change, so look at *Settings → Quotas* on kaggle.com): GPU quota ≈ 30 h/week
per account (floating, resets Saturday 00:00 UTC), sessions ≤ 12 h, `/kaggle/working` (the only folder that is
saved) ≈ 20 GB. CPU-only sessions do **not** use GPU quota, so notebook 01 runs on CPU.

## 0. One-time setup

| Who | What |
|---|---|
| each teammate | kaggle.com account → *Settings → Phone verification* (needed for Internet + GPU) |
| you (done) | API token in `~/.kaggle/access_token`; CLI installed with `uv tool install --python 3.12 kaggle --with six` |
| you | `bash kaggle/push_code.sh "first upload"` → private dataset `<user>/fa-code` |
| you | `python kaggle/build_notebooks.py --user <user>` → `kaggle/nb/*` (re-run after editing the builder) |

Every notebook mounts `fa-code` and runs `kaggle/setup_cell.sh` (apt packages, LIBERO-Plus, Diffusion Policy,
`mujoco==3.2.6`, `robosuite==1.4.1`, `~/.libero/config.yaml`, `MUJOCO_GL`, `PYTHONPATH`; Kaggle's torch is
left as it is). **After any code change: `bash kaggle/push_code.sh "msg"` before running a notebook.**

## 1. Run a notebook

```bash
kaggle kernels push   -p kaggle/nb/fa-01-smoke-and-data        # uploads + starts a full run on Kaggle
kaggle kernels status muhammadjonparpiyev/fa-01-smoke-and-data
kaggle kernels output muhammadjonparpiyev/fa-01-smoke-and-data -p runs_dl/01   # outputs -> Mac
```
Or open it on kaggle.com and use *Save Version → Save & Run All*. Settings are in each notebook's
first cell and in `kernel-metadata.json` (GPU T4, Internet ON, private).

## 2. Stages

| # | Notebook | Hardware | Inputs | Produces | Cost |
|---|---|---|---|---|---|
| 01 | `fa-01-smoke-and-data` | CPU | fa-code | `runs/smoke/*.png` (5 families), `data/libero_spatial_128/` (regenerated demos), `data/dp_libero_spatial_{wrist,nowrist}.hdf5` | 0 GPU-h, a few CPU-h |
| 02 | `fa-02-train-dp` | GPU T4 ×2 | 01 output | `data/dp_runs/dp_{wrist,nowrist}_s0/checkpoints/latest.ckpt` | 1–2 sessions (≈10.5 h each) |
| 03 | `fa-03-pilot` | GPU T4 ×2 | 02 output | `runs/rollouts/*`, `runs/pilot_report.txt` (**gate for 7 Dec**) | ~1 h |
| 04 | `fa-04-rollouts` | GPU T4 ×2 | 02 output | full harm-labelled rollouts, sharded (`SHARD="i/n"`) | see pilot projection |
| 05 | `fa-05-memory-and-score` | GPU T4 | 01, 02, 04 outputs | `data/memory/`, `runs/scores/<policy>/<method>/*.npz` | ~ +30–50% of 04 |

**Pilot gate (03)** passes if both DP variants are competent on clean tasks, shifted episodes contain both
successes and failures, and the two variants differ on camera shift. `fa.pilot_report` prints PASS/FAIL per
check and projects the GPU-hours and the log size of the full run.

## 2b. Reduced plan for 7 Dec 2026 (decided 2 Dec): `fa-06-run-shard` replaces 03 + 04 + 05

One notebook per account does **rollouts → pilot-style report → memory → all scores**, so each account waits in
the GPU queue once. Scope: LIBERO-Spatial, 1 training seed, 1 rollout set, 600 episodes per policy
(10 tasks × [20 clean calibration + 10 clean test + 5 families × 6 shifted variants]); built-in baselines
(DINOv2 kNN / Mahalanobis) + ablations; FIPER / FAIL-Detect / STAC only if their score files arrive in time
(they read the `export_feats` files).

| Setting (first cell) | Meaning |
|---|---|
| `SHARD = "a/n"` | account `a` of `n` accounts (`"0/1"` if you run alone; `"0/2"` + `"1/2"` for two accounts) |
| `MANIFEST_ARGS` | **must be identical on every account** (the cell prints the manifest md5: compare them) |
| `ROLLOUT_HOURS`, `SCORE_HOURS` | time budget per phase (6 + 4.5 h); re-run the notebook to continue anything unfinished |

Episodes run in a fixed random order (`fa.rollout --shuffle`), so a time cut drops a random subset, not the
last tasks. Teammate accounts need read access to `fa-code`, `fa-01-smoke-and-data` and `fa-02-train-dp`
(share them on kaggle.com) and a copy of `kaggle/nb/fa-06-run-shard` whose `kernel-metadata.json` `id` uses
their own username (inputs stay `muhammadjonparpiyev/...`).

Back on the Mac (after `fa.evaluate`, section 4): `python -m fa.paper_tables --eval runs/eval --out results`
writes the LaTeX table rows, `numbers.tex` and `sameshift.pdf`; `main.tex` picks up `results/` automatically
(otherwise it shows the TBD rows in `results_placeholder/`).

## 3. When a session is cut (12 h) or a teammate continues

Everything is resumable: regeneration skips finished tasks, DP training continues from `latest.ckpt`
(`training.resume=True`), rollout/score skip finished episodes.

* **Same account:** re-run the same notebook with its own previous output attached as an input
  (*Add Input → Your Work → Notebook outputs*). The RESTORE cell copies files that are not there yet.
* **Another account / share with teammates:** publish a dataset (needs the API token as a Kaggle Secret
  named `KAGGLE_API_TOKEN`, *Add-ons → Secrets*), share it with the teammate, who attaches it as an input:
  ```python
  sh("python -m fa.kaggle_sync publish --slug fa-dp-ckpt --title 'FA DP checkpoints' --include 'data/dp_runs/**'")
  ```
  Then rebuild the notebooks with `--extra_datasets <user>/fa-dp-ckpt`.
* **Sharding rollouts across 4 accounts:** each teammate runs `fa-04-rollouts` with `SHARD = "k/4"` (k = 0..3).
  Shards write `results_shard{k}.jsonl` + their own episode files, so outputs merge by copying folders.

## 4. Back on the Mac

```bash
kaggle kernels output muhammadjonparpiyev/fa-05-memory-and-score -p runs_dl/05
# merge runs_dl/*/runs into runs/ , then:
.venv/bin/python -m fa.evaluate --rollouts runs/rollouts --scores runs/scores \
   --policies dp_wrist dp_nowrist --methods cf_drift dino_knn dino_maha --windows 1 3 5 --val_tasks 0 1 --out runs/eval
```
```bash
.venv/bin/python -m fa.paper_tables --eval runs/eval --out results      # tables + figure for main.tex
```
`runs/eval/report.md` / `summary.json` are the only source for numbers in `main.tex`.

## 5. Design decisions made for the free setup (and why)

* **Frames at 128 px everywhere.** Rendered at 256, area-resized once (`fa/imgutil.py`) for demos, memory,
  DP inputs and logs. At 256 px the regenerated demos alone would be ~20 GB. For DP, the logged frame
  *is* the policy input, so offline scoring sees exactly what the robot saw. Counterfactual patch block = 8 px.
* **Only the cameras the policy uses are logged and scored.** dp_nowrist logs and scores the third-person view only;
  the DINOv2 baselines watch the same inputs as the policy.
* **`fa/dp_dataset.py`:** upstream DP refuses low-dim keys not ending in pos/quat/qpos (`ee_ori`,
  `gripper_states`, `task_onehot` would crash training); our subclass range-normalises them.
* **`fa/regen_clean.py` is self-contained** (the openvla-oft script pulls in TensorFlow/OpenVLA and blocks on
  an interactive prompt).
* **DDIM (16 steps, eta = 0):** deterministic given the initial noise → "same noise" on live vs counterfactual is exact.
* **Two T4s:** DP variants train/roll out in parallel, one per GPU (`CUDA_VISIBLE_DEVICES`, `MUJOCO_EGL_DEVICE_ID`).

## 6. Known risks to check on the first run

* Kaggle's Python/numpy versions vs robosuite 1.4.1 / robomimic 0.2.0 (installed `--no-deps`). If an import
  fails in the SETUP cell, fix the pin in `kaggle/setup_cell.sh`, push code, re-run.
* EGL on Kaggle GPUs; CPU sessions use OSMesa automatically.
* DP training speed on T4 is unmeasured: read it/s in the 02 log during session 1 and set `NUM_EPOCHS`
  **before** resuming (the cosine LR schedule depends on it).

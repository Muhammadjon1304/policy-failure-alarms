# failalarm — step-by-step runbook

Code and commands to run the whole project *"Telling Harmless from Harmful Visual Change:
Policy-Aware Failure Alarms for Visuomotor Imitation Policies"*, from an empty GPU server to the
numbers in the paper's tables.

**Where MuJoCo fits.** LIBERO and LIBERO-Plus are built on robosuite, and robosuite runs on the
**MuJoCo** physics engine. Every rollout below is a MuJoCo simulation, rendered off-screen on the GPU
(`MUJOCO_GL=egl`). You never call MuJoCo directly; `fa.libero_tasks.make_env` creates the MuJoCo env.

```
demos (HDF5) ──► regen 256px ──► DP training ─┐
                       └──────► DINOv2 demo memory ───────────────┐
manifest (episodes + splits) ──► ROLLOUTS in MuJoCo (log frames, actions, success)
                                     │                             │
                                     └──► SCORE offline: cf_drift, ablations, baselines
                                                                   │
                                              EVALUATE: conformal threshold, sFAR/TPR, CIs,
                                              per family, leave-one-family-out, same-shift test
```

The alarm never changes what the robot does, so you **roll out once** and score every alarm offline
from the logs. If you later change a hyperparameter, you re-score; you never re-simulate.

| What | Where |
|---|---|
| `setup/` | server setup scripts (steps 1–3) |
| `fa/libero_tasks.py` | clean + LIBERO-Plus tasks, MuJoCo env creation, training-style instructions |
| `fa/policies.py` | OpenVLA-OFT and Diffusion Policy wrappers (shared-noise `predict`) |
| `fa/make_manifest.py` | list of episodes with leakage-safe splits |
| `fa/rollout.py` | runs episodes in MuJoCo and logs them |
| `fa/memory.py`, `fa/dino.py` | DINOv2 demonstration memory, patch scores, τ_loc |
| `fa/score.py` | counterfactual drift alarm, ablations, DINOv2 baselines, feature export |
| `fa/evaluate.py` | all metrics and tables |
| `tests/` | CPU tests for the evaluation maths and the counterfactual |

---

## 0. Read first: 4 decisions for the team

1. **Use OFT_m (with wrist) vs OFT_w (no wrist) for "same shift, different harm", not OFT+.**
   OFT+ was fine-tuned *on LIBERO-Plus perturbations* (camera success 92.8%), so most shifts are no
   longer out of distribution for it. That confounds the study. The two checkpoints in step 3 are
   both trained on clean LIBERO only and react very differently to camera shifts (56.4% vs 10.4%).
2. **FIPER and STAC need a stochastic policy.** OpenVLA-OFT (L1 head) is deterministic, so action
   entropy and sample consistency don't exist for it. Run FIPER and STAC on Diffusion Policy only.
   FAIL-Detect and the DINOv2 baselines run on both.
3. **Instructions.** OFT was trained on instructions taken from task *file names* ("pick up the black
   bowl between…"), not the `.bddl` text ("Pick the akita black bowl…"). LIBERO-Plus's own task text
   adds junk such as "table 1". `fa.libero_tasks.instruction_for` always passes the training-style
   clean instruction, so your success rates may differ slightly from the LIBERO-Plus leaderboard.
   Language is out of scope, so this is the right control.
4. **Paper §IV-B is updated** (`paper_main.tex`). Changed patches are filled with *what the nearest
   retrieved demo frame shows at the same location*, not "its best-matching patch": a genuinely new
   patch has no meaningful best match (the unit test caught this).

---

## 1. Rent the GPU (owner: Muhammadjon)

vast.ai → template **PyTorch (CUDA 12.1, Ubuntu 22.04)** → 1× **RTX 4090 24 GB** (or A5000/A6000),
**≥ 16 CPU cores** (MuJoCo runs on the CPU), **≥ 250 GB disk**. SSH in, then always work inside tmux:

```bash
tmux new -s fa                     # reattach later with: tmux attach -t fa
git clone <your-team-repo-with-this-folder> ~/failalarm   # or: scp -r failalarm root@<ip>:~/
cd ~/failalarm
```

## 2. Install everything (≈ 30 min)

```bash
bash setup/00_system.sh            # apt packages (EGL/OSMesa for MuJoCo) + Miniconda
source ~/.bashrc
bash setup/01_env.sh               # conda env "fa": torch 2.2, OpenVLA-OFT, robosuite 1.4.1, mujoco 3.2.6,
                                   # LIBERO-Plus, Diffusion Policy, this repo
source ~/.bashrc                   # activates env + sets MUJOCO_GL=egl, PYTHONPATH, HF_HOME
python -c "import mujoco, robosuite, libero.libero; print('mujoco', mujoco.__version__)"
```

> Keep `mujoco==3.2.6`. MuJoCo 3.17 (the newest) breaks robosuite 1.4.1 with
> `AssertionError` in `get_joint_qpos_addr`; we hit this while testing.

## 3. Download assets, demos, checkpoints (≈ 1 h, ~45 GB)

```bash
bash setup/02_download.sh
```

## 4. MuJoCo smoke test (gate: all 6 images look right)

```bash
python -m fa.smoke_test --suite libero_spatial --out runs/smoke
```

Expected: `clean OK`, then `camera / light / background / layout / noise OK`, each with ms/step.
Open `runs/smoke/*.png`: the camera image should show a moved viewpoint, light a different
lighting, and so on. On a 4090 server expect roughly 10–40 ms/step. (Tested here on CPU-only
rendering: clean and camera scenes work, at ~250 ms/step.)
LIBERO-Plus prints a long `[info] using task orders [...]` line on import. That's harmless.

## 5. Regenerate demos at 256 px (≈ 1–2 h; used for DP training and the demo memory)

```bash
python -m fa.regen_clean --suite libero_spatial \
   --raw ~/work/LIBERO-plus/libero/datasets/libero_spatial --target ~/data/libero_spatial_256
python -m fa.regen_clean --suite libero_object \
   --raw ~/work/LIBERO-plus/libero/datasets/libero_object  --target ~/data/libero_object_256
```

## 6. Sanity check: OFT on clean tasks (gate: ≈ 95%+ success)

```bash
python -m fa.make_manifest --suites libero_spatial --families --rollout_sets 1 \
   --clean_calib_per_task 0 --clean_test_per_task 5 --out runs/manifest_sanity.jsonl
python -m fa.rollout --policy oft --ckpt moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 \
   --policy_name oft_wrist_sanity --manifest runs/manifest_sanity.jsonl --out runs/rollouts
python -m fa.pilot_report --rollouts runs/rollouts --policy oft_wrist_sanity
```

If success is far below 90%, stop and fix this first. Check `--unnorm_key` (the error lists the
valid keys), and check that the images look upright after the 180° flip in `fa/policies.py`.

## 7. PILOT — milestone "Reproduce", due 7 Dec 2026 (≈ 2–3 h)

1 suite, 2 shift families, 1 policy, 20 episodes per condition:

```bash
python -m fa.make_manifest --suites libero_spatial --families camera light --pilot --out runs/manifest_pilot.jsonl
python -m fa.rollout --policy oft --ckpt moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 \
   --policy_name oft_wrist --manifest runs/manifest_pilot.jsonl --out runs/pilot
python -m fa.make_manifest --suites libero_spatial libero_object --max_per_task_family 10 --rollout_sets 2 \
   --out runs/manifest.jsonl          # the full-run manifest, only to project its cost
python -m fa.pilot_report --rollouts runs/pilot --policy oft_wrist --full_manifest runs/manifest.jsonl --usd_per_hour 0.50
```

The gate passes if both **success and failure occur under shift** (the report warns when a family has
only one outcome), and the projected cost fits the budget. Otherwise lower `--max_per_task_family`,
or drop one suite.
Paste the report into your progress update.

## 8. Diffusion Policy: convert, train 3 seeds, check (≈ 5 h per seed on a 4090)

```bash
python -m fa.dp_convert --src ~/data/libero_spatial_256 --suite libero_spatial --out ~/data/dp_libero_spatial.hdf5
cp configs/dp_libero.yaml ~/work/diffusion_policy/diffusion_policy/config/task/
cd ~/work/diffusion_policy
for S in 0 1 2; do
python train.py --config-name=train_diffusion_unet_hybrid_workspace task=dp_libero \
  task.dataset_path=$HOME/data/dp_libero_spatial.hdf5 task.task_name=libero_spatial \
  training.seed=$S checkpoint.topk.k=0 training.rollout_every=100000 training.num_epochs=150 \
  logging.mode=offline policy.crop_shape=[116,116] dataloader.batch_size=64 \
  hydra.run.dir=$HOME/data/dp_runs/libero_spatial_s$S
done
cd ~/failalarm
# clean check for seed 0 (gate: >= ~70% clean success; if lower, train longer)
python -m fa.rollout --policy dp --ckpt ~/data/dp_runs/libero_spatial_s0/checkpoints/latest.ckpt \
   --policy_name dp_s0_sanity --manifest runs/manifest_sanity.jsonl --out runs/rollouts
python -m fa.pilot_report --rollouts runs/rollouts --policy dp_s0_sanity
```

Budget tip: train Diffusion Policy on LIBERO-Spatial only. OFT covers both suites.

## 9. Full rollouts (≈ 40–60 GPU-h total; run in tmux windows, all resumable)

```bash
# OFT with wrist camera (1 process per 24 GB GPU)
python -m fa.rollout --policy oft --ckpt moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 \
   --policy_name oft_wrist --manifest runs/manifest.jsonl --out runs/rollouts
# OFT without wrist camera
python -m fa.rollout --policy oft --ckpt Sylvest/openvla-7b-oft-finetuned-libero-without-wrist \
   --num_images_in_input 1 --policy_name oft_nowrist --manifest runs/manifest.jsonl --out runs/rollouts
# Diffusion Policy, 3 seeds, spatial episodes only; DP is small, so run 3 shards in parallel per seed
grep libero_spatial runs/manifest.jsonl > runs/manifest_spatial.jsonl
for S in 0 1 2; do for SH in 0 1 2; do
  python -m fa.rollout --policy dp --ckpt ~/data/dp_runs/libero_spatial_s$S/checkpoints/latest.ckpt \
     --policy_name dp_s$S --manifest runs/manifest_spatial.jsonl --out runs/rollouts --shard $SH/3 &
done; wait; done
```

If a run stops (vast.ai interruption), run the same command again: finished episodes are skipped.
Episodes that crashed are listed with `"error"` in `results_shard*.jsonl` and get retried.

## 10. Demonstration memory (≈ 20 min per suite)

```bash
python -m fa.memory --src ~/data/libero_spatial_256 --suite libero_spatial --out ~/data/memory/libero_spatial
python -m fa.memory --src ~/data/libero_object_256  --suite libero_object  --out ~/data/memory/libero_object
```

This prints τ_loc per task and camera, so you can sanity-check it. The last 5 demos per task are
held out from the memory and from DP training; they set τ_loc.

## 11. Score every method offline

```bash
P="--policy oft --ckpt moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10 --policy_name oft_wrist"
C="--rollouts runs/rollouts --memory $HOME/data/memory --out runs/scores"
python -m fa.score --method cf_drift     $P $C                        # proposed alarm
python -m fa.score --method cf_drift     $P $C --tau_q 0.995 --tag _tau995   # tuning variant
python -m fa.score --method random_loc   $P $C                        # ablation: no localisation
python -m fa.score --method neutral_fill $P $C                        # ablation: neutral fill
python -m fa.score --method whole_image  $P $C                        # ablation: whole-image swap
python -m fa.score --method dino_knn     --policy_name oft_wrist $C   # baseline
python -m fa.score --method dino_maha    --policy_name oft_wrist $C   # baseline
python -m fa.score --method export_feats $P $C                        # features for FAIL-Detect / FIPER
# repeat with --policy_name oft_nowrist (add --num_images_in_input 1) and dp_s0/1/2 (--policy dp --ckpt ...)
```

Windowing (`w`) is not chosen here. `fa.evaluate` picks it on the validation tasks.

**FIPER / FAIL-Detect / STAC (Shohjahon):** run the official code on
`runs/scores/<policy>/export_feats/*.npz`. Each file has `emb` (policy embedding per query) and, for
Diffusion Policy, `samples` (8 sampled action chunks per query). Write each method's per-query score
as `runs/scores/<policy>/<method>/<ep_id>.npz` with arrays `d` (score) and `t` (copy `t` from the
export file). `fa.evaluate` then treats it exactly like every other method. Calibrate nothing yourself:
the conformal threshold is set inside `fa.evaluate`, identically for all methods.

## 12. Evaluate → paper tables (Mardonali)

```bash
python -m fa.evaluate --rollouts runs/rollouts --scores runs/scores \
   --policies oft_wrist oft_nowrist dp_s0 dp_s1 dp_s2 \
   --methods cf_drift cf_drift_tau995 dino_knn dino_maha random_loc neutral_fill whole_image fiper faildetect stac \
   --windows 1 3 5 --alpha 0.05 --val_tasks 0 1 --reference fiper --out runs/eval
```

`runs/eval/report.md` contains, per policy:

- **success per family** → paper Table II (outcomes)
- **main results**: sFAR, TPR, AUROC, clean FAR and lead time, with bootstrap 95% CIs → Table III
- **paired difference vs the reference baseline** on identical episodes → the support/refute criterion
- **per family** and **leave-one-family-out** tables → Table IV
- across policies, **same shift, different harm** (Pearson r of alarm rate vs failure rate;
  points saved in `same_shift_points.json` for the scatter plot)

Ablation rows come from the same table (`random_loc`, `neutral_fill`, `whole_image`, and
`--windows 1` for "no windowing").
Tasks 0–1 are used only for choosing hyperparameters and are never reported. Clean
calibration and clean test use disjoint initial states (0–19 vs 20–49).

**Decision rule (from the proposal).** The hypothesis is supported if cf_drift's sFAR is lower than
the best baseline, with the paired ΔsFAR CI entirely below 0; ΔTPR's CI includes 0 or is above it;
and this holds on most leave-one-family-out columns. Otherwise it's refuted, and you report it either way.

## 13. Write up

Fill the red TBD cells in `main.tex` from `report.md`. Use `omega` masks in the score files
(`(Q, 2, 16, 16)`, changed patches per camera) together with the logged frames for the qualitative
figure. Release `runs/rollouts/*/results_shard*.jsonl` (the harm labels) with the code.

---

## Cost estimate (check against the pilot)

With `--max_per_task_family 10 --rollout_sets 2` you get 4,000 episodes per OFT policy (2 suites)
and 2,000 per DP seed (spatial). At ~10–15 s per episode on a 4090, rollouts take ~50 GPU-h.
Scoring takes ~40 GPU-h and DP training ~15 GPU-h. That's about 105 GPU-h, roughly **$50–60** at
$0.50/h. `fa.pilot_report` prints the real projection.

## Tests (run anywhere, no GPU)

```bash
python -m pytest tests -q      # evaluation maths, conformal coverage, counterfactual localisation
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `AssertionError ... get_joint_qpos_addr` | `pip install mujoco==3.2.6` |
| `No module named 'libero'` | `source ~/.bashrc` (LIBERO-Plus is on PYTHONPATH, not pip-installed) |
| `No such file ... assets/scenes/lights/...` | LIBERO-Plus `assets.zip` not unzipped into `LIBERO-plus/libero/libero/` (step 3) |
| asks "custom path for the dataset folder?" | `~/.libero/config.yaml` missing; rerun the config block in `setup/01_env.sh` |
| `EGLError ... eglDestroyContext` at exit | harmless teardown message |
| black / empty images | `echo $MUJOCO_GL` must print `egl`; on a CPU-only box use `MUJOCO_GL=osmesa` |
| `Action un-norm key ... not found` | pass `--unnorm_key <one of the printed keys>` |
| CUDA OOM with OFT | one OFT process per 24 GB GPU; don't run DP shards on the same GPU at the same time |

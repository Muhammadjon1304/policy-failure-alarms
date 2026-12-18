"""Generate the Kaggle notebooks (kaggle/nb/<name>/<name>.ipynb + kernel-metadata.json).

  python kaggle/build_notebooks.py --user <kaggle username>
  kaggle kernels push -p kaggle/nb/fa-01-smoke-and-data          # runs it on Kaggle (uses your quota)
  kaggle kernels status <user>/fa-01-smoke-and-data
  kaggle kernels output <user>/fa-01-smoke-and-data -p runs_dl/01  # download outputs to the Mac

Every notebook = SETUP cell (finds the fa-code dataset, runs kaggle/setup_cell.sh, loads env vars)
+ RESTORE cell (copies what it needs from attached inputs) + its stage + a summary of saved outputs.
Stages are resumable, so re-running a notebook after a 12 h cut continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = '''
# ---- SETUP: find the code dataset, install the simulator stack, load env vars ----
import glob, json, os, subprocess, sys, time
pats = ["/kaggle/input/*/kaggle/setup_cell.sh", "/kaggle/input/*/*/kaggle/setup_cell.sh",
        "/kaggle/input/*/*/*/kaggle/setup_cell.sh", "/kaggle/input/*/*/*/*/kaggle/setup_cell.sh"]
found = sorted(f for p in pats for f in glob.glob(p))
assert found, "Attach the fa-code dataset (Add Input -> Your Datasets -> fa-code)"
SETUP_SH = found[0]

def sh(cmd, check=True, env=None):
    """Run a bash command, stream its output, raise on failure."""
    t0 = time.time()
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env or os.environ.copy())
    lines = []
    for line in p.stdout:
        if "using task orders" in line or "eglDestroyContext" in line:
            continue  # harmless LIBERO / EGL noise
        print(line, end="", flush=True)
        lines.append(line)
    p.wait()
    print(f"[{time.time() - t0:.0f}s, exit {p.returncode}]")
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed: {cmd[:200]}")
    return "".join(lines)

out = sh(f"bash {SETUP_SH} {SETUP_FLAGS}")
env = json.loads([l for l in out.splitlines() if l.startswith("FA_ENV_JSON=")][-1][len("FA_ENV_JSON="):])
os.environ.update(env)
for p in env["PYTHONPATH"].split(":"):
    if p and p not in sys.path:
        sys.path.insert(0, p)
FA_DATA, FA_RUNS, FA_ROOT = env["FA_DATA"], env["FA_RUNS"], env["FA_ROOT"]
sh("nvidia-smi --query-gpu=name,memory.total --format=csv || echo 'no GPU'; df -h /kaggle/working | tail -1; free -g | head -2")
'''

SUMMARY = '''
# ---- what this session saves (only /kaggle/working is kept) ----
sh("du -sh /kaggle/working/* 2>/dev/null; df -h /kaggle/working | tail -1")
'''


def restore_cell(include):
    inc = " ".join(f"'{p}'" for p in include)
    return f'''
# ---- RESTORE: copy needed files from attached inputs (previous notebooks' outputs / datasets) ----
sh(f"cd {{FA_ROOT}} && python -m fa.kaggle_sync restore --include {inc}")
'''


NOTEBOOKS = {
    "fa-00-diag": dict(
        title="FA 00 diag", gpu=True, machine="NvidiaTeslaT4", inputs=[],
        params='''
SETUP_FLAGS = "--no-dp"
''',
        cells=['''
# ---- rendering diagnostics: each test in its own process, crash tracebacks on ----
RT = f"{FA_ROOT}/kaggle/render_test.py"
sh("pip list 2>/dev/null | grep -i -E 'opengl|mujoco|robosuite|numpy'; python --version", check=False)
for gl in ["egl", "osmesa"]:
    print(f"\\n===== bare mujoco.Renderer with MUJOCO_GL={gl}")
    sh(f"MUJOCO_GL={gl} PYOPENGL_PLATFORM={gl} python -X faulthandler {RT}", check=False)
    print(f"\\n===== LIBERO smoke test with MUJOCO_GL={gl}")
    sh(f"cd {FA_ROOT} && MUJOCO_GL={gl} PYOPENGL_PLATFORM={gl} timeout 600 python -X faulthandler -m fa.smoke_test "
       f"--out {FA_RUNS}/smoke_{gl}", check=False)
sh(f"ls -la {FA_RUNS}/smoke_*", check=False)
from IPython.display import Image, display
for f in sorted(glob.glob(f"{FA_RUNS}/smoke_egl/*.png")):
    print(os.path.basename(f)); display(Image(f, width=512))
'''],
    ),
    # ------------------------------------------------------------------------------------------
    "fa-01-smoke-and-data": dict(
        title="FA 01 smoke and data", gpu=False, machine=None, inputs=[],
        params='''
SUITE = "libero_spatial"
N_PROC = 4          # parallel demo-regeneration processes (Kaggle CPU sessions have 4 cores)
MAX_DEMOS = 0       # 0 = all 50 demos per task; e.g. 3 for a quick dry run
SETUP_FLAGS = "--no-dp"
''',
        cells=['''
# ---- 1. MuJoCo / LIBERO-Plus smoke test: clean env + one env per visual family -> PNGs ----
sh(f"cd {FA_ROOT} && python -m fa.smoke_test --suite {SUITE} --out {FA_RUNS}/smoke")
from IPython.display import Image, display
for f in sorted(glob.glob(f"{FA_RUNS}/smoke/*.png")):
    print(os.path.basename(f)); display(Image(f, width=512))
''', '''
# ---- 2. original LIBERO demonstrations (HDF5, Hugging Face mirror) -> /root/work (temporary) ----
sh(f"cd /root/work/LIBERO-plus && python benchmark_scripts/download_libero_datasets.py "
   f"--datasets {SUITE} --use-huggingface --download-dir /root/work/libero_raw")
sh("du -sh /root/work/libero_raw/*; ls /root/work/libero_raw/* | head")
''', '''
# ---- 3. regenerate demos under LIBERO-Plus (render 256, save 128; resumable per task) ----
tasks = list(range(10))
groups = [tasks[i::N_PROC] for i in range(N_PROC)]
procs = []
for i, g in enumerate(groups):
    cmd = (f"cd {FA_ROOT} && python -m fa.regen_clean --suite {SUITE} --raw /root/work/libero_raw/{SUITE} "
           f"--target {FA_DATA}/{SUITE}_128 --max_demos {MAX_DEMOS} --tasks {' '.join(map(str, g))} "
           f"> {FA_RUNS}/regen_{i}.log 2>&1")
    procs.append(subprocess.Popen(["bash", "-c", cmd], env=os.environ.copy()))
while any(p.poll() is None for p in procs):
    time.sleep(120)
    sh(f"grep -h 'successful replays' {FA_RUNS}/regen_*.log | tail -20", check=False)
print("exit codes", [p.returncode for p in procs])
sh(f"tail -n 5 {FA_RUNS}/regen_*.log")
assert all(p.returncode == 0 for p in procs), "a regeneration process failed (see logs above); re-run to resume"
''', '''
# ---- 4. Diffusion Policy datasets: dp_wrist (agent + wrist) and dp_nowrist (agent only) ----
sh(f"cd {FA_ROOT} && python -m fa.dp_convert --suite {SUITE}")
sh(f"cd {FA_ROOT} && python -m fa.dp_convert --suite {SUITE} --no_wrist")
sh(f"ls -la {FA_DATA}")
'''],
    ),
    # ------------------------------------------------------------------------------------------
    "fa-02-train-dp": dict(
        title="FA 02 train DP", gpu=True, machine="NvidiaTeslaT4",
        inputs=["kernel:fa-01-smoke-and-data", "kernel:fa-02c-cpu-check"],
        params='''
SUITE = "libero_spatial"
SEED = 0
NUM_EPOCHS = 200        # fixed total (cosine LR schedule); measure it/s in session 1, then adjust BEFORE resuming
HOURS = 10.5            # stop training this long after start, leave time to save outputs
VARIANTS = {"dp_wrist": "dp_libero", "dp_nowrist": "dp_libero_nowrist"}   # policy name -> task config
SETUP_FLAGS = "--no-assets"
''',
        cells=[restore_cell(["data/dp_*.hdf5", "data/dp_*.zarr.zip", "data/dp_runs/**"]), '''
# ---- train both variants at once, one per T4 (Accelerator: "GPU T4 x2"); resumes from latest.ckpt ----
import torch
n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu)
procs = {}
for i, (name, task_cfg) in enumerate(VARIANTS.items()):
    run_dir = f"{FA_DATA}/dp_runs/{name}_s{SEED}"
    variant = name.split("_")[1]
    cmd = (f"cd {env['DP_ROOT']} && timeout --signal=INT {HOURS}h python train.py "
           f"--config-name=train_diffusion_unet_ddim_hybrid_workspace task={task_cfg} "
           f"task.dataset_path={FA_DATA}/dp_{SUITE}_{variant}.hdf5 task.task_name={SUITE} "
           f"policy.num_inference_steps=16 policy.crop_shape=[116,116] "
           f"training.seed={SEED} training.num_epochs={NUM_EPOCHS} training.checkpoint_every=5 "
           f"training.rollout_every=100000 training.sample_every=100000 training.device=cuda:0 "
           f"checkpoint.topk.k=0 logging.mode=disabled dataloader.batch_size=64 "
           f"dataloader.num_workers={2 if n_gpu > 1 else 4} val_dataloader.num_workers=1 "
           f"hydra.run.dir={run_dir} > {run_dir}.log 2>&1")
    os.makedirs(os.path.dirname(run_dir), exist_ok=True)
    e = os.environ.copy()
    e["CUDA_VISIBLE_DEVICES"] = str(i % max(n_gpu, 1))
    if n_gpu < 2 and procs:  # single GPU: train sequentially
        list(procs.values())[-1].wait()
    procs[name] = subprocess.Popen(["bash", "-c", cmd], env=e)
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    for name in procs:
        sh(f"tail -c 400 {FA_DATA}/dp_runs/{name}_s{SEED}.log | tr '\\\\r' '\\\\n' | tail -2", check=False)
print({k: p.returncode for k, p in procs.items()})   # 124 = stopped by the time limit (expected)
''', '''
# ---- training state ----
for name in VARIANTS:
    sh(f"ls -la {FA_DATA}/dp_runs/{name}_s{SEED}/checkpoints/ || true; "
       f"grep -o 'epoch [0-9]*' {FA_DATA}/dp_runs/{name}_s{SEED}/logs.json.txt 2>/dev/null | tail -1; "
       f"tail -n 1 {FA_DATA}/dp_runs/{name}_s{SEED}/logs.json.txt 2>/dev/null", check=False)
'''],
    ),
    # ------------------------------------------------------------------------------------------
    # CPU-only check of the whole DP chain (no GPU quota, no GPU queue): debug training -> checkpoint ->
    # DPPolicy.predict -> one MuJoCo rollout. Also builds the dataset caches (*.zarr.zip) that 02 reuses.
    "fa-02c-cpu-check": dict(
        title="FA 02c CPU check", gpu=False, machine=None, inputs=["kernel:fa-01-smoke-and-data"],
        params="""
SUITE = "libero_spatial"
VARIANTS = {"dp_nowrist": "dp_libero_nowrist", "dp_wrist": "dp_libero"}   # policy name -> task config
SETUP_FLAGS = ""        # with LIBERO-Plus assets: the rollout step needs the scene files
""",
        cells=[restore_cell(["data/dp_*.hdf5", "data/dp_*.zarr.zip"]), """
# ---- 0. import probe: every module the DP chain needs, each in its own process, full traceback ----
mods = ["diffusers.optimization", "robomimic.algo", "pytorch3d.transforms", "numba", "zarr", "numcodecs",
        "imagecodecs", "diffusion_policy.codecs.imagecodecs_numcodecs",
        "diffusion_policy.model.common.rotation_transformer", "diffusion_policy.common.replay_buffer",
        "diffusion_policy.dataset.robomimic_replay_image_dataset", "fa.dp_dataset", "fa.dp_null_runner",
        "diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace", "fa.policies"]
bad = []
for m in mods:
    r = subprocess.run([sys.executable, "-c", f"import {m}"], capture_output=True, text=True, env=os.environ.copy())
    print(("OK   " if r.returncode == 0 else "FAIL ") + m)
    if r.returncode:
        bad.append(m)
        print("\\n".join(r.stderr.strip().splitlines()[-12:]))
assert not bad, f"imports failing: {bad}"
""", """
# ---- 1. DP debug training on CPU (2 epochs x 3 steps) -> checkpoint; builds the zarr cache on first load ----
os.environ["HYDRA_FULL_ERROR"] = "1"
for name, task_cfg in VARIANTS.items():
    variant = name.split("_")[1]
    run_dir = f"{FA_DATA}/dp_check/{name}"
    sh(f"cd {env['DP_ROOT']} && python train.py --config-name=train_diffusion_unet_ddim_hybrid_workspace "
       f"task={task_cfg} task.dataset_path={FA_DATA}/dp_{SUITE}_{variant}.hdf5 task.task_name={SUITE} "
       f"policy.num_inference_steps=16 policy.crop_shape=[116,116] training.debug=True training.device=cpu "
       f"checkpoint.topk.k=0 logging.mode=disabled dataloader.batch_size=8 val_dataloader.batch_size=8 "
       f"dataloader.num_workers=0 val_dataloader.num_workers=0 hydra.run.dir={run_dir} 2>&1 | tail -n 40")
    sh(f"ls -la {run_dir}/checkpoints/ {FA_DATA}/*.zarr.zip")
""", """
# ---- 2. load each checkpoint through fa.policies.DPPolicy, predict, check shared-noise determinism ----
import numpy as np
from fa.policies import DPPolicy
for name in VARIANTS:
    pol = DPPolicy(f"{FA_DATA}/dp_check/{name}/checkpoints/latest.ckpt", device="cpu")
    rng = np.random.default_rng(0)
    hist = [dict(agent=rng.integers(0, 255, (128, 128, 3), dtype=np.uint8),
                 wrist=rng.integers(0, 255, (128, 128, 3), dtype=np.uint8),
                 state=rng.normal(size=8).astype(np.float32)) for _ in range(pol.history)]
    a1, a2 = pol.predict(hist, task_idx=3, seed=11), pol.predict(hist, task_idx=3, seed=11)
    a3 = pol.predict(hist, task_idx=3, seed=12)
    print(name, "keys", pol.obs_keys, "cams", pol.cams, "chunk", a1.shape, "query_period", pol.query_period,
          "| same seed identical:", np.allclose(a1, a2), "| other seed differs:", not np.allclose(a1, a3),
          "| emb", None if pol.last_embedding is None else pol.last_embedding.shape)
    assert a1.shape[-1] == 7 and np.allclose(a1, a2)
""", """
# ---- 3. one real MuJoCo episode per variant with the debug checkpoint (OSMesa on CPU) ----
sh(f"cd {FA_ROOT} && python -m fa.make_manifest --suites {SUITE} --families --rollout_sets 1 "
   f"--clean_calib_per_task 1 --clean_test_per_task 0 --out {FA_RUNS}/manifest_check.jsonl | tail -n 2")
for name in VARIANTS:
    sh(f"cd {FA_ROOT} && timeout 1800 python -m fa.rollout --policy dp --ckpt {FA_DATA}/dp_check/{name}/checkpoints/latest.ckpt "
       f"--policy_name check_{name} --manifest {FA_RUNS}/manifest_check.jsonl --out {FA_RUNS}/rollouts_check "
       f"--log_size 128 --limit 1 2>&1 | tail -n 5")
sh(f"cat {FA_RUNS}/rollouts_check/*/results_shard0.jsonl; ls -la {FA_RUNS}/rollouts_check/*/episodes/")
sh(f"rm -rf {FA_DATA}/dp_check/*/checkpoints")   # debug weights are useless; keep only the caches + logs
"""],
    ),
    # ------------------------------------------------------------------------------------------
    "fa-03-pilot": dict(
        title="FA 03 pilot", gpu=True, machine="NvidiaTeslaT4", inputs=["kernel:fa-02-train-dp"],
        params='''
SUITE = "libero_spatial"
SEED = 0
FAMILIES = "camera light"
POLICIES = ["dp_wrist", "dp_nowrist"]
SETUP_FLAGS = ""
''',
        cells=[restore_cell(["data/dp_runs/*/checkpoints/latest.ckpt", "runs/manifest_pilot.jsonl",
                             "runs/rollouts/**"]), '''
# ---- pilot manifest: clean calib/test + 2 variants x 10 tasks per family ----
if not os.path.exists(f"{FA_RUNS}/manifest_pilot.jsonl"):
    sh(f"cd {FA_ROOT} && python -m fa.make_manifest --suites {SUITE} --families {FAMILIES} --pilot")
''', '''
# ---- rollouts, one policy per GPU (resumable: finished episodes are skipped) ----
import torch
n_gpu = max(torch.cuda.device_count(), 1)
procs = {}
for i, pol in enumerate(POLICIES):
    ckpt = f"{FA_DATA}/dp_runs/{pol}_s{SEED}/checkpoints/latest.ckpt"
    cmd = (f"cd {FA_ROOT} && python -m fa.rollout --policy dp --ckpt {ckpt} --policy_name {pol} "
           f"--manifest {FA_RUNS}/manifest_pilot.jsonl --log_size 128 > {FA_RUNS}/rollout_{pol}.log 2>&1")
    e = os.environ.copy()
    e["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
    e["MUJOCO_EGL_DEVICE_ID"] = "0"   # only one GPU is visible -> EGL device index is always 0
    procs[pol] = subprocess.Popen(["bash", "-c", cmd], env=e)
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    for pol in POLICIES:
        sh(f"grep -c success= {FA_RUNS}/rollout_{pol}.log; tail -n 1 {FA_RUNS}/rollout_{pol}.log", check=False)
print({k: p.returncode for k, p in procs.items()})
''', '''
# ---- pilot gate report (+ projection for the full manifest) ----
sh(f"cd {FA_ROOT} && python -m fa.make_manifest --suites {SUITE} --max_per_task_family 10 --rollout_sets 2 "
   f"--out {FA_RUNS}/manifest_full_projection.jsonl | tail -1")
sh(f"cd {FA_ROOT} && python -m fa.pilot_report --policies {' '.join(POLICIES)} "
   f"--full_manifest {FA_RUNS}/manifest_full_projection.jsonl | tee {FA_RUNS}/pilot_report.txt")
'''],
    ),
    # ------------------------------------------------------------------------------------------
    "fa-04-rollouts": dict(
        title="FA 04 rollouts", gpu=True, machine="NvidiaTeslaT4", inputs=["kernel:fa-02-train-dp"],
        params='''
SUITE = "libero_spatial"
SEED = 0
SHARD = "0/1"           # teammates: "0/4", "1/4", ... -- each account runs a different shard
POLICIES = ["dp_wrist", "dp_nowrist"]
MANIFEST_ARGS = "--max_per_task_family 10 --rollout_sets 2"   # shrink if the pilot projection is too big
HOURS = 11.0
SETUP_FLAGS = ""
''',
        cells=[restore_cell(["data/dp_runs/*/checkpoints/latest.ckpt", "runs/manifest.jsonl", "runs/rollouts/**"]), '''
# ---- full manifest (deterministic: same args -> same file on every account) ----
if not os.path.exists(f"{FA_RUNS}/manifest.jsonl"):
    sh(f"cd {FA_ROOT} && python -m fa.make_manifest --suites {SUITE} {MANIFEST_ARGS}")
''', '''
import torch
n_gpu = max(torch.cuda.device_count(), 1)
procs = {}
for i, pol in enumerate(POLICIES):
    ckpt = f"{FA_DATA}/dp_runs/{pol}_s{SEED}/checkpoints/latest.ckpt"
    cmd = (f"cd {FA_ROOT} && timeout {HOURS}h python -m fa.rollout --policy dp --ckpt {ckpt} --policy_name {pol} "
           f"--manifest {FA_RUNS}/manifest.jsonl --shard {SHARD} --log_size 128 "
           f">> {FA_RUNS}/rollout_{pol}_{SHARD.replace('/', 'of')}.log 2>&1")
    e = os.environ.copy()
    e["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
    e["MUJOCO_EGL_DEVICE_ID"] = "0"   # only one GPU is visible -> EGL device index is always 0
    procs[pol] = subprocess.Popen(["bash", "-c", cmd], env=e)
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    sh(f"for f in {FA_RUNS}/rollout_*.log; do echo $f $(grep -c success= $f); done", check=False)
print({k: p.returncode for k, p in procs.items()})
sh(f"cd {FA_ROOT} && python -m fa.pilot_report --policies {' '.join(POLICIES)}", check=False)
'''],
    ),
    # ------------------------------------------------------------------------------------------
    "fa-05-memory-and-score": dict(
        title="FA 05 memory and score", gpu=True, machine="NvidiaTeslaT4",
        inputs=["kernel:fa-01-smoke-and-data", "kernel:fa-02-train-dp", "kernel:fa-04-rollouts"],
        params='''
SUITE = "libero_spatial"
SEED = 0
POLICIES = ["dp_wrist", "dp_nowrist"]
SHARD = "0/1"
# (method, extra args); every method writes runs/scores/<policy>/<method><tag>/<ep_id>.npz
METHODS = [("cf_drift", ""), ("cf_drift", "--tau_q 0.995 --tag _tau995"), ("random_loc", ""),
           ("neutral_fill", ""), ("whole_image", ""), ("dino_knn", ""), ("dino_maha", ""), ("export_feats", "")]
SETUP_FLAGS = "--no-assets"
''',
        cells=[restore_cell([f"data/libero_spatial_128/**", "data/memory/**",
                             "data/dp_runs/*/checkpoints/latest.ckpt", "runs/rollouts/**", "runs/scores/**"]), '''
# ---- demo memory: DINOv2 features of training demos, tau_loc from 5 held-out demos/task ----
if not os.path.exists(f"{FA_DATA}/memory/{SUITE}/action_std.npy"):
    sh(f"cd {FA_ROOT} && python -m fa.memory --suite {SUITE} --size 128")
''', '''
# ---- score every logged episode offline (resumable) ----
for pol in POLICIES:
    ckpt = f"{FA_DATA}/dp_runs/{pol}_s{SEED}/checkpoints/latest.ckpt"
    for method, extra in METHODS:
        sh(f"cd {FA_ROOT} && python -m fa.score --method {method} --policy dp --ckpt {ckpt} --policy_name {pol} "
           f"--shard {SHARD} {extra} | tail -n 3", check=False)
sh(f"for d in {FA_RUNS}/scores/*/*; do echo $d $(ls $d | wc -l); done")
'''],
    ),
    # ------------------------------------------------------------------------------------------
    # Reduced 7-Dec plan: ONE notebook per account does rollouts -> pilot report -> memory -> scores.
    # Accounts split the manifest: account a of n sets SHARD = "a/n". Re-running continues (resumable).
    "fa-06-run-shard": dict(
        title="FA 06 run shard", gpu=True, machine="NvidiaTeslaT4",
        # its own previous output is an input too, so a re-run resumes (finished episodes/scores are skipped)
        inputs=["kernel:fa-01-smoke-and-data", "kernel:fa-02-train-dp", "kernel:fa-06-run-shard"],
        params="""
SUITE = "libero_spatial"
SEED = 0
SHARD = "0/1"           # account a of n accounts: "a/n" (e.g. "0/2" and "1/2"); every account uses the same MANIFEST_ARGS
POLICIES = ["dp_wrist", "dp_nowrist"]
MANIFEST_ARGS = "--families camera light background layout noise --rollout_sets 1 --clean_calib_per_task 20 --clean_test_per_task 10 --max_per_task_family 6"
# rollout processes per policy (4 sims total on the 4 CPU cores); dp_wrist is ~90% done, dp_nowrist not started
PROCS_PER_POLICY = {"dp_wrist": 1, "dp_nowrist": 3}
ROLLOUT_HOURS = 7.0     # then memory + scoring; re-run the notebook to continue whatever is unfinished
SCORE_HOURS = 3.0
# scored in this order (most important first); every method writes runs/scores/<policy>/<method><tag>/<ep_id>.npz
METHODS = [("cf_drift", ""), ("dino_knn", ""), ("dino_maha", ""), ("whole_image", ""), ("random_loc", ""),
           ("neutral_fill", ""), ("cf_drift", "--tau_q 0.995 --tag _tau995"), ("export_feats", "")]
SETUP_FLAGS = ""
""",
        cells=[restore_cell(["data/libero_spatial_128/**", "data/memory/**",
                             "data/dp_runs/*/checkpoints/latest.ckpt", "runs/manifest.jsonl",
                             "runs/rollouts/**", "runs/scores/**"]), """
# ---- manifest (deterministic: same args -> identical file on every account) ----
if not os.path.exists(f"{FA_RUNS}/manifest.jsonl"):
    sh(f"cd {FA_ROOT} && python -m fa.make_manifest --suites {SUITE} {MANIFEST_ARGS}")
sh(f"wc -l {FA_RUNS}/manifest.jsonl; md5sum {FA_RUNS}/manifest.jsonl")   # md5 must match across accounts
""", """
# ---- rollouts: this account's shard, split into PROCS_PER_POLICY sub-shards per policy ----
import torch
n_gpu = max(torch.cuda.device_count(), 1)
acc, n_acc = map(int, SHARD.split("/"))
procs = {}
for i, pol in enumerate(POLICIES):
    ckpt = f"{FA_DATA}/dp_runs/{pol}_s{SEED}/checkpoints/latest.ckpt"
    assert os.path.exists(ckpt), f"missing {ckpt}: attach the fa-02-train-dp output"
    P = PROCS_PER_POLICY[pol] if isinstance(PROCS_PER_POLICY, dict) else PROCS_PER_POLICY
    for j in range(P):
        sub = f"{acc * P + j}/{n_acc * P}"
        cmd = (f"cd {FA_ROOT} && timeout {ROLLOUT_HOURS}h python -m fa.rollout --policy dp --ckpt {ckpt} "
               f"--policy_name {pol} --manifest {FA_RUNS}/manifest.jsonl --shard {sub} --shuffle --log_size 128 "
               f">> {FA_RUNS}/rollout_{pol}_{sub.replace('/', 'of')}.log 2>&1")
        e = os.environ.copy()
        # Both GPUs stay visible: robosuite asserts MUJOCO_EGL_DEVICE_ID is listed in CUDA_VISIBLE_DEVICES, and
        # MuJoCo only enumerates the visible EGL devices, so restricting CUDA_VISIBLE_DEVICES=1 breaks either way.
        # Rendering always on EGL device 0 (proven to work); the policy network goes to its own GPU via FA_DEVICE.
        e.pop("CUDA_VISIBLE_DEVICES", None)
        e["MUJOCO_EGL_DEVICE_ID"] = "0"
        e["FA_DEVICE"] = f"cuda:{i % n_gpu}"
        procs[(pol, j)] = subprocess.Popen(["bash", "-c", cmd], env=e)
t_roll = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    sh(f"for f in {FA_RUNS}/rollout_*.log; do echo $f $(grep -c success= $f); tail -n 1 $f; done", check=False)
print({k: p.returncode for k, p in procs.items()}, f"{(time.time() - t_roll) / 3600:.2f} h")   # 124 = time limit
""", """
# ---- pilot-style report on what this account has rolled out (success per family, both outcomes?) ----
sh(f"cd {FA_ROOT} && python -m fa.pilot_report --policies {' '.join(POLICIES)} | tee {FA_RUNS}/pilot_report_{SHARD.replace('/', 'of')}.txt", check=False)
""", """
# ---- demo memory: DINOv2 features of training demos, tau_loc from 5 held-out demos/task ----
if not os.path.exists(f"{FA_DATA}/memory/{SUITE}/action_std.npy"):
    sh(f"cd {FA_ROOT} && python -m fa.memory --suite {SUITE} --size 128")
""", """
# ---- score this account's episodes, one policy per GPU, methods in priority order (resumable) ----
procs = {}
for i, pol in enumerate(POLICIES):
    ckpt = f"{FA_DATA}/dp_runs/{pol}_s{SEED}/checkpoints/latest.ckpt"
    loop = " ; ".join(f"python -m fa.score --method {m} --policy dp --ckpt {ckpt} --policy_name {pol} {x}"
                      for m, x in METHODS)
    cmd = f"cd {FA_ROOT} && timeout {SCORE_HOURS}h bash -c '{loop}' >> {FA_RUNS}/score_{pol}.log 2>&1"
    e = os.environ.copy()
    e["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
    procs[pol] = subprocess.Popen(["bash", "-c", cmd], env=e)
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    sh(f"for d in {FA_RUNS}/scores/*/*; do echo $d $(ls $d | wc -l); done", check=False)
print({k: p.returncode for k, p in procs.items()})
sh(f"for d in {FA_RUNS}/scores/*/*; do echo $d $(ls $d | wc -l); done; tail -n 5 {FA_RUNS}/score_*.log", check=False)
"""],
    ),
}


def notebook(cells):
    def cell(src):
        src = textwrap.dedent(src).strip("\n")
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "id": f"c{len(src)}{abs(hash(src)) % 10**6}",
                "source": [l + "\n" for l in src.split("\n")[:-1]] + [src.split("\n")[-1]]}
    return {"cells": [cell(c) for c in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", required=True, help="Kaggle username that owns the notebooks and fa-code dataset")
    p.add_argument("--code_dataset", default="fa-code")
    p.add_argument("--extra_datasets", nargs="*", default=[], help="e.g. <user>/fa-dp-ckpt to resume from a dataset")
    p.add_argument("--out", default=os.path.join(HERE, "nb"))
    a = p.parse_args()
    for name, spec in NOTEBOOKS.items():
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        header = f"# {spec['title']}\n# Settings: Accelerator = {'GPU T4 x2' if spec['gpu'] else 'None (CPU)'}, " \
                 f"Internet = ON, Persistence: files.\n# Inputs: fa-code dataset" + \
                 "".join(f", output of {i.split(':', 1)[1]}" for i in spec["inputs"]) + "\n"
        cells = [header + spec["params"], SETUP] + spec["cells"] + [SUMMARY]
        with open(os.path.join(d, f"{name}.ipynb"), "w") as f:
            json.dump(notebook(cells), f, indent=1)
        meta = {
            "id": f"{a.user}/{name}", "title": spec["title"], "code_file": f"{name}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": spec["gpu"], "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [f"{a.user}/{a.code_dataset}"] + list(a.extra_datasets),
            "kernel_sources": [f"{a.user}/{i.split(':', 1)[1]}" for i in spec["inputs"]],
            "competition_sources": [], "model_sources": [],
        }
        if spec["machine"]:
            meta["machine_shape"] = spec["machine"]
        with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print("wrote", d)


if __name__ == "__main__":
    main()

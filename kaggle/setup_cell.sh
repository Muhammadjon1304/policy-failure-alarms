#!/usr/bin/env bash
# Kaggle session setup: MuJoCo + robosuite + LIBERO-Plus + Diffusion Policy + this repo.
#   bash <code dir>/kaggle/setup_cell.sh [--no-dp] [--no-assets]
# Idempotent: re-running in the same session skips finished parts (~5-10 min the first time).
#
# Layout (only /kaggle/working is saved when a notebook version is committed):
#   /root/work/                 repos + LIBERO-Plus assets  (temporary, re-created every session)
#   /root/work/failalarm        copy of this repo
#   /kaggle/working/data        FA_DATA: regenerated demos, DP datasets, checkpoints, memory   (saved)
#   /kaggle/working/runs        FA_RUNS: manifests, rollouts, scores                          (saved)
# Environment variables are written to /root/work/fa_env.sh AND printed as JSON on the last line,
# so the notebook can load them into os.environ (see kaggle/build_notebooks.py, SETUP cell).
#
# Rules: never reinstall Kaggle's torch; robosuite 1.4.1 needs mujoco==3.2.6 (3.17 breaks it).
set -eo pipefail
WITH_DP=1; WITH_ASSETS=1
for arg in "$@"; do
  case $arg in --no-dp) WITH_DP=0 ;; --no-assets) WITH_ASSETS=0 ;; esac
done
CODE_SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK=/root/work
FA_ROOT=$WORK/failalarm
export FA_DATA=${FA_DATA:-/kaggle/working/data}
export FA_RUNS=${FA_RUNS:-/kaggle/working/runs}
mkdir -p "$WORK" "$FA_DATA" "$FA_RUNS"
log() { echo "[setup $(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 1. system packages (rendering)
if [ ! -f $WORK/.apt_done ]; then
  log "apt packages"
  apt-get -qq update >/dev/null
  DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends \
    libegl1 libgl1 libglvnd0 libgles2 libosmesa6 libosmesa6-dev libglew-dev patchelf \
    libmagickwand-dev unzip >/dev/null
  touch $WORK/.apt_done
fi

# ---------------------------------------------------------------- 2. repos
cd $WORK
rm -rf "$FA_ROOT" && cp -r "$CODE_SRC" "$FA_ROOT"      # input datasets are read-only -> copy
[ -d LIBERO-plus ]      || git clone -q --depth 1 https://github.com/sylvestf/LIBERO-plus.git
# NumPy 2 removed np.float_ (LIBERO-Plus noise/fog uses it in env_wrapper.plasma_fractal); idempotent
grep -rlE '\bnp\.float_\b' LIBERO-plus/libero --include='*.py' | xargs -r perl -pi -e 's/\bnp\.float_(?!\w)/np.float64/g'
if [ $WITH_DP = 1 ]; then
  [ -d diffusion_policy ] || git clone -q --depth 1 https://github.com/real-stanford/diffusion_policy.git
  cp "$FA_ROOT"/configs/dp_libero*.yaml diffusion_policy/diffusion_policy/config/task/
  # newer diffusers no longer re-exports typing/torch names from diffusers.optimization (idempotent patch)
  python "$FA_ROOT"/kaggle/patch_dp.py diffusion_policy
fi

# ---------------------------------------------------------------- 3. python packages
if [ ! -f $WORK/.pip_done ]; then
  log "pip: simulator stack"
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  pip install -q "mujoco==3.2.6" "robosuite==1.4.1" "bddl==1.0.1" "gym==0.25.2" easydict cloudpickle \
      "imageio[ffmpeg]" wand scikit-image "usd-core>=25.5" future huggingface_hub h5py dill
  if [ $WITH_DP = 1 ]; then
    log "pip: diffusion policy (no deps, newer pins that have wheels for Kaggle's Python)"
    pip install -q -e diffusion_policy --no-deps
    pip install -q "robomimic==0.2.0" --no-deps
    # hydra 1.2 breaks on Python >= 3.11 (dataclass mutable default) -> 1.3.2; zarr must stay 2.x (ZipStore API)
    pip install -q "hydra-core==1.3.2" omegaconf "zarr>=2.16,<3" "numcodecs<0.16" imagecodecs einops \
        tensorboardX termcolor psutil diffusers filelock threadpoolctl
  fi
  touch $WORK/.pip_done
fi

# ---------------------------------------------------------------- 4. LIBERO config (first import asks interactively otherwise)
R=$WORK/LIBERO-plus/libero/libero
mkdir -p ~/.libero
cat > ~/.libero/config.yaml <<EOF
benchmark_root: $R
bddl_files: $R/bddl_files
init_states: $R/init_files
datasets: $WORK/libero_raw
assets: $R/assets
EOF

# ---------------------------------------------------------------- 5. LIBERO-Plus assets (light/background/layout need them)
if [ $WITH_ASSETS = 1 ] && [ ! -f $WORK/.assets_done ]; then
  log "LIBERO-Plus assets.zip (Hugging Face dataset Sylvest/LIBERO-plus)"
  python - <<'EOF'
from huggingface_hub import hf_hub_download
p = hf_hub_download("Sylvest/LIBERO-plus", "assets.zip", repo_type="dataset", local_dir="/root/work/hf_assets")
print(p)
EOF
  # The zip stores files under the authors' absolute path (inspire/hdd/.../LIBERO-plus-0/assets/...),
  # so unzip to a scratch dir and move the folder that holds scenes/ into $R/assets.
  rm -rf $WORK/assets_unzip && mkdir -p $WORK/assets_unzip
  unzip -q -o $WORK/hf_assets/assets.zip -d $WORK/assets_unzip
  rm -f $WORK/hf_assets/assets.zip
  SCENE=$(find $WORK/assets_unzip -path '*/assets/scenes/libero_tabletop_base_style.xml' | head -1)
  [ -n "$SCENE" ] || { echo "assets.zip layout changed: no assets/scenes/libero_tabletop_base_style.xml"; exit 1; }
  SRC_ASSETS=$(dirname "$(dirname "$SCENE")")
  log "assets found at $SRC_ASSETS"
  mkdir -p "$R/assets"
  cp -rl "$SRC_ASSETS"/. "$R/assets/" 2>/dev/null || cp -r "$SRC_ASSETS"/. "$R/assets/"
  rm -rf $WORK/assets_unzip
  touch $WORK/.assets_done
fi
if [ $WITH_ASSETS = 1 ] && [ ! -f "$R/assets/scenes/libero_tabletop_base_style.xml" ]; then
  echo "LIBERO assets missing at $R/assets"; exit 1
fi

# ---------------------------------------------------------------- 6. environment
# EGL renders on the GPU; on a CPU-only session use OSMesa.
if [ -n "${FA_GL:-}" ]; then GL=$FA_GL
elif python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then GL=egl; else GL=osmesa; fi
cat > $WORK/fa_env.sh <<EOF
export MUJOCO_GL=$GL
export PYOPENGL_PLATFORM=$GL
export FA_DATA=$FA_DATA
export FA_RUNS=$FA_RUNS
export FA_ROOT=$FA_ROOT
export DP_ROOT=$WORK/diffusion_policy
export PYTHONPATH=$WORK/LIBERO-plus:$WORK/diffusion_policy:$FA_ROOT:\${PYTHONPATH}
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
# LIBERO(-Plus) loads its numpy init-state files with torch.load(); torch>=2.6 blocks that by default
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
EOF
# numba's LLVM JIT segfaults on Kaggle CPU-only machines (seen in robosuite robot.reset); there, run
# robosuite's few @njit helpers as plain Python (same results, slightly slower)
if [ "$GL" = osmesa ]; then echo "export NUMBA_DISABLE_JIT=1" >> $WORK/fa_env.sh; fi
# diffusion_policy imports pytorch3d.transforms (only used for absolute actions; LIBERO uses delta actions).
# pytorch3d has no wheels for Kaggle's torch/Python -> use our fail-loudly stub unless the real one exists.
if ! python -c "import pytorch3d.transforms" 2>/dev/null; then
  echo "export PYTHONPATH=$FA_ROOT/kaggle/shims:\${PYTHONPATH}" >> $WORK/fa_env.sh
fi
source $WORK/fa_env.sh
python -c "import mujoco, robosuite; print('mujoco', mujoco.__version__, '| robosuite', robosuite.__version__)"
python -c "from fa.libero_tasks import CLEAN_TASKS; print('LIBERO-Plus import OK')" 2>&1 | grep -v "using task orders"
log "done (MUJOCO_GL=$GL)"
python - <<EOF
import json, os
print("FA_ENV_JSON=" + json.dumps({k: os.environ[k] for k in
      ["MUJOCO_GL", "PYOPENGL_PLATFORM", "FA_DATA", "FA_RUNS", "FA_ROOT", "DP_ROOT", "PYTHONPATH",
       "TOKENIZERS_PARALLELISM", "WANDB_MODE", "PYTHONUNBUFFERED", "PYTHONFAULTHANDLER", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]
      + (["NUMBA_DISABLE_JIT"] if "NUMBA_DISABLE_JIT" in os.environ else [])}))
EOF

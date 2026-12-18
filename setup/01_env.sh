#!/usr/bin/env bash
# Step 2 — one conda env ("fa") with MuJoCo, LIBERO-Plus, OpenVLA-OFT, Diffusion Policy and this repo.
#   source ~/.bashrc && bash setup/01_env.sh
set -eo pipefail
FA_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$HOME/work"
mkdir -p "$WORK" "$HOME/data"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

conda create -y -n fa python=3.10
conda activate fa

cd "$WORK"
[ -d openvla-oft ]      || git clone https://github.com/moojink/openvla-oft.git
[ -d LIBERO-plus ]      || git clone https://github.com/sylvestf/LIBERO-plus.git
[ -d diffusion_policy ] || git clone https://github.com/real-stanford/diffusion_policy.git

# --- PyTorch + OpenVLA-OFT (pins torch 2.2.0 and its transformers fork)
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
pip install -e openvla-oft

# --- MuJoCo simulator stack. robosuite 1.4.1 BREAKS with the newest MuJoCo (3.17: joint-type assertion),
#     3.2.6 is tested to work with LIBERO-Plus.
pip install robosuite==1.4.1 mujoco==3.2.6 bddl==1.0.1 easydict cloudpickle gym==0.25.2 "imageio[ffmpeg]"

# --- LIBERO-Plus (replaces LIBERO; do NOT also install the original LIBERO)
#     Its setup.py finds no packages in editable mode, so we put it on PYTHONPATH instead.
pip install wand scikit-image "usd-core>=25.5" future huggingface_hub
mkdir -p "$HOME/.libero"
R="$WORK/LIBERO-plus/libero/libero"
cat > "$HOME/.libero/config.yaml" <<EOF
benchmark_root: $R
bddl_files: $R/bddl_files
init_states: $R/init_files
datasets: $WORK/LIBERO-plus/libero/datasets
assets: $R/assets
EOF

# --- Diffusion Policy (inference + training) in the SAME env, without its old pinned stack
pip install -e diffusion_policy --no-deps
pip install robomimic==0.2.0 --no-deps
pip install hydra-core==1.2.0 omegaconf zarr==2.12.0 numcodecs==0.10.2 imagecodecs dill einops \
            tensorboardX termcolor psutil h5py opencv-python-headless scikit-learn pytest

# --- this repo
pip install -e "$FA_ROOT"

# --- environment variables (headless MuJoCo rendering on the GPU via EGL)
grep -q "FA env" "$HOME/.bashrc" || cat >> "$HOME/.bashrc" <<EOF
# FA env
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OFT_ROOT=$WORK/openvla-oft
export PYTHONPATH=$WORK/LIBERO-plus:$WORK/openvla-oft:$FA_ROOT:\$PYTHONPATH
export HF_HOME=$HOME/data/hf
export TOKENIZERS_PARALLELISM=false
conda activate fa
EOF
echo "Done. Now run:  source ~/.bashrc && bash setup/02_download.sh"

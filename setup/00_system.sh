#!/usr/bin/env bash
# Step 1 — system packages + Miniconda on a fresh vast.ai Ubuntu 22.04 GPU machine.
# Run as root (vast.ai default):   bash setup/00_system.sh
set -euo pipefail

apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y \
  git git-lfs tmux htop unzip wget curl build-essential cmake \
  libegl1 libgl1 libglvnd-dev libgles2 libosmesa6-dev libglew-dev patchelf ffmpeg \
  libexpat1 libfontconfig1-dev libpython3-stdlib libmagickwand-dev
git lfs install

if [ ! -d "$HOME/miniconda3" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$HOME/miniconda3"
fi
"$HOME/miniconda3/bin/conda" init bash
echo "Done. Now run:  source ~/.bashrc && bash setup/01_env.sh"

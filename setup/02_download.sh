#!/usr/bin/env bash
# Step 3 — LIBERO-Plus assets, LIBERO demonstrations, policy checkpoints, DINOv2.
#   source ~/.bashrc && bash setup/02_download.sh
set -eo pipefail
WORK="$HOME/work"

# 1) LIBERO-Plus assets (new objects, textures, light scenes, ...): unzip into LIBERO-plus/libero/libero/
huggingface-cli download Sylvest/LIBERO-plus --repo-type dataset --include "assets.zip" --local-dir "$HOME/data/liberoplus_assets"
unzip -q -o "$HOME/data/liberoplus_assets/assets.zip" -d "$WORK/LIBERO-plus/libero/libero/"
ls "$WORK/LIBERO-plus/libero/libero/assets" | head    # expect: articulated_objects new_objects scenes textures ...

# 2) Original LIBERO human demos (HDF5) for the two suites
cd "$WORK/LIBERO-plus"
python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial --use-huggingface
python benchmark_scripts/download_libero_datasets.py --datasets libero_object --use-huggingface

# 3) Policy checkpoints (~15 GB each)
#    oft_wrist   : OpenVLA-OFT trained on all 4 LIBERO suites, 3rd-person + wrist camera
#    oft_nowrist : OpenVLA-OFT trained without wrist camera (LIBERO-Plus authors)
huggingface-cli download moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10
huggingface-cli download Sylvest/openvla-7b-oft-finetuned-libero-without-wrist

# 4) DINOv2 ViT-S/14 (cached by torch.hub)
python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"
echo "Downloads done. Next: python -m fa.smoke_test --out runs/smoke"

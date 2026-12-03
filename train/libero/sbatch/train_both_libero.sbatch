#!/bin/bash
#SBATCH --job-name=train_both_libero
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --output=./logs/train_both_libero_%j.out
# Adjust COSMOS_FRAMEWORK_DIR and REPO_ROOT for your own cluster layout.
set -x
cd "$COSMOS_FRAMEWORK_DIR"
source .venv/bin/activate
export N_STEPS=400
export ANCHOR_WEIGHT=1.0
export OUT_TAG="_both_libero"
python3 "$REPO_ROOT/train/libero/finetune_both_libero.py"
echo "=== TRAIN BOTH LIBERO DONE ==="

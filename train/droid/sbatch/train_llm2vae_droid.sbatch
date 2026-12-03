#!/bin/bash
#SBATCH --job-name=train_llm2vae_droid
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --output=./logs/train_llm2vae_droid_%j.out
# Adjust COSMOS_FRAMEWORK_DIR and REPO_ROOT for your own cluster layout.
set -x
cd "$COSMOS_FRAMEWORK_DIR"
source .venv/bin/activate
export N_STEPS=800
export ANCHOR_WEIGHT=1.0
export OUT_TAG="_llm2vae_16tasks"
python3 "$REPO_ROOT/train/droid/finetune_llm2vae_droid.py"
echo "=== TRAIN LLM2VAE DROID DONE ==="

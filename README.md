# mINT-cosmos

Lightweight-fine-tune fix for a Cosmos3 action-policy robustness gap: under scene
perturbations the model wasn't designed for (table recoloring, 0.01x low-light
scenes), performance drops sharply even though the policy itself still works.
Instead of fine-tuning the whole backbone, mINT freezes everything and trains
only the two small bridge modules between the vision tokenizer and the LLM
backbone — `net.vae2llm` and `net.llm2vae` — with a self-distillation + anchor
loss that needs no action labels: the perturbed-scene input is pushed to
produce the same bridge output as the unperturbed scene's own encoding.

This repo has the training code and the activation-scan ("which of the ~30
candidate modules in the backbone actually matter") code. **No trained
checkpoints or result files are included** — only code.

## Layout

- `train/libero/` — LIBERO-10 color-robustness fine-tune
  - `finetune_vae2llm_libero.py` — vae2llm-only (earlier, simpler variant)
  - `finetune_both_libero.py` — joint vae2llm + llm2vae (final recipe)
  - `serve_finetuned_vae2llm_libero.py` — swaps a fine-tuned vae2llm into the
    stock action-policy server at load time
  - `sbatch/train_both_libero.sbatch` — example SLURM launcher
- `train/droid/` — DROID low-light (0.01x) robustness fine-tune, same recipe
  - `finetune_llm2vae_droid.py`, `finetune_both_droid.py`
  - `serve_finetuned_llm2vae_droid.py`, `serve_finetuned_both_droid.py`
  - `check_vae2llm_module.py` — small helper to locate/inspect the bridge
    module by name on a loaded checkpoint
  - `sbatch/` — example SLURM launchers
- `scan/` — the module-importance scan that motivated targeting
  `vae2llm`/`llm2vae` specifically: a forward-stepwise regression (with
  permutation testing) of ~30 candidate modules' (28 backbone layers + 2
  bridges) activation divergence against the policy's action-output
  divergence, plus a direction-consistency probe used to characterize what
  each layer is actually encoding.
  - `regression_analysis.py`, `conditional_contrib_all30.py` — the stepwise
    regression + conditional/incremental-R² analysis
  - `probe_l4_direction_consistency.py` — per-layer direction-consistency
    (cosine similarity + PCA) of the perturbation's activation shift
  - `stitch_sharded_regression_acts.py` — merges a sharded multi-job
    activation collection into the single layout the analysis scripts expect

## Not included

- Trained checkpoints (`.pt` files)
- Collected activation/pair datasets
- Result/log files (losses, regression outputs, eval numbers)
- The simulation/data-collection infrastructure used to generate matched
  normal/perturbed activation pairs (depends on internal cluster + Isaac Sim
  setup) — the scripts above assume these pairs already exist on disk in the
  shape each script's docstring describes.

## Usage note

Paths (`CKPT_DIR`, `TIER_A`, `sys.path.insert(...)`, etc.) are hardcoded to
the cluster this was developed on — adjust them for your own environment
before running.

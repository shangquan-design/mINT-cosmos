"""Fine-tune net.llm2vae (not vae2llm) using pairs from the 16 struggling
tasks, 5 seeds/task. The fresh DROID module scan found llm2vae has the
highest wood-vs-dark activation divergence on real DROID data (12.36%,
rank 1/30) while vae2llm -- the module this investigation has fine-tuned
all along -- ranks only 23/30 (1.30%). Testing whether fine-tuning the
actual highest-divergence module recovers performance better."""
import glob
import json
import os
import sys

sys.path.insert(0, "/data/home/sunsean/upstream_test/official_cosmos_framework")

import torch
import torch.nn.functional as F

import cosmos_framework.scripts.action_policy_server_robolab as server_mod

CKPT = "/data/home/sunsean/upstream_test/droid_demo/Cosmos3-Edge-Policy-DROID"
PAIRS_ROOT = "/data/home/sunsean/upstream_test/tier_a/droid_llm2vae_pairs_16"
CHUNK_TASKS_DIR = "/data/home/sunsean/upstream_test/droid_demo/task_chunks_16"
TIER_A = "/data/home/sunsean/upstream_test/tier_a"
TARGET_MODULE = "net.llm2vae"
N_STEPS = int(os.environ.get("N_STEPS", "800"))
LR = float(os.environ.get("LR", "1e-4"))
ANCHOR_WEIGHT = float(os.environ.get("ANCHOR_WEIGHT", "1.0"))
N_SEEDS_PER_TASK = 5
SUBSTEPS = 8
SLICE_SIZE = N_SEEDS_PER_TASK * SUBSTEPS  # 40
OUT_TAG = os.environ.get("OUT_TAG", "_llm2vae_16tasks")


def main() -> None:
    pairs = []
    for chunk_idx in range(4):
        chunk_name = f"chunk{chunk_idx:02d}"
        tasks = open(f"{CHUNK_TASKS_DIR}/{chunk_name}.txt").read().split()
        normal_files = sorted(glob.glob(f"{PAIRS_ROOT}/{chunk_name}/normal/act_*.pt"))
        dark_files = sorted(glob.glob(f"{PAIRS_ROOT}/{chunk_name}/dark/act_*.pt"))
        for i, task_name in enumerate(tasks):
            start = i * SLICE_SIZE
            end = start + SLICE_SIZE
            n_slice = normal_files[start:end]
            d_slice = dark_files[start:end]
            assert len(n_slice) == SLICE_SIZE and len(d_slice) == SLICE_SIZE, (
                f"{task_name}: expected {SLICE_SIZE} files, got {len(n_slice)}/{len(d_slice)}"
            )
            task_pairs = 0
            for n, d in zip(n_slice, d_slice):
                na = torch.load(n, map_location="cpu")
                da = torch.load(d, map_location="cpu")
                if na.shape == da.shape:
                    pairs.append((na, da))
                    task_pairs += 1
            print(f"{task_name} ({chunk_name}[{i}]): {task_pairs} pairs", flush=True)
    print(f"TOTAL loaded {len(pairs)} pairs from 16 tasks", flush=True)
    assert len(pairs) > 0

    args = server_mod.RobolabServerArgs(checkpoint_path=CKPT, format_prompt_as_json=True)
    service = server_mod.RobolabPolicyService(args)

    import torch._dynamo as _dynamo
    _dynamo.reset()
    _dynamo.config.disable = True

    target_module = dict(service.model.named_modules())[TARGET_MODULE]

    for p in service.model.parameters():
        p.requires_grad = False
    with torch.no_grad():
        target_module.weight = torch.nn.Parameter(target_module.weight.detach().clone(), requires_grad=True)
        if target_module.bias is not None:
            target_module.bias = torch.nn.Parameter(target_module.bias.detach().clone(), requires_grad=True)
    n_trainable = sum(p.numel() for p in target_module.parameters())
    print(f"trainable params: {n_trainable}", flush=True)

    import copy
    orig_module = copy.deepcopy(target_module)
    for p in orig_module.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW(target_module.parameters(), lr=LR)

    import random
    losses, distill_losses, anchor_losses = [], [], []
    with torch.enable_grad():
        for step in range(N_STEPS):
            normal_x, dark_x = random.choice(pairs)
            device = next(target_module.parameters()).device
            dtype = next(target_module.parameters()).dtype
            normal_xd, dark_xd = normal_x.to(device=device, dtype=dtype), dark_x.to(device=device, dtype=dtype)
            with torch.no_grad():
                orig_normal_target = orig_module(normal_xd).float()
            pred_dark = target_module(dark_xd).float()
            pred_normal = target_module(normal_xd).float()
            distill_loss = F.mse_loss(pred_dark, orig_normal_target)
            anchor_loss = F.mse_loss(pred_normal, orig_normal_target)
            loss = distill_loss + ANCHOR_WEIGHT * anchor_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            distill_losses.append(distill_loss.item())
            anchor_losses.append(anchor_loss.item())
            if step % 50 == 0 or step == N_STEPS - 1:
                recent = losses[-50:]
                print(f"step {step:4d} loss={loss.item():.6f} distill={distill_loss.item():.6f} "
                      f"anchor={anchor_loss.item():.6f} mean_recent={sum(recent)/len(recent):.6f}", flush=True)

    out_path = f"{TIER_A}/vae2llm_finetuned_droid_dark{OUT_TAG}.pt"
    torch.save(target_module.state_dict(), out_path)
    print(f"saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()

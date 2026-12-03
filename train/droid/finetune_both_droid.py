"""Fine-tune net.vae2llm AND net.llm2vae TOGETHER using pairs from the 16
struggling tasks, 5 seeds/task. Module-sweep's real LIBERO+DROID-averaged
scan found these are the two standout bridge modules (vae2llm highest on
LIBERO, llm2vae highest on DROID) -- this is the final production recipe:
fine-tune both simultaneously rather than picking just one."""
import glob
import json
import os
import sys

sys.path.insert(0, "/data/home/sunsean/upstream_test/official_cosmos_framework")

import torch
import torch.nn.functional as F

import cosmos_framework.scripts.action_policy_server_robolab as server_mod

CKPT = "/data/home/sunsean/upstream_test/droid_demo/Cosmos3-Edge-Policy-DROID"
PAIRS_ROOT = "/data/home/sunsean/upstream_test/tier_a/droid_both_pairs_16"
CHUNK_TASKS_DIR = "/data/home/sunsean/upstream_test/droid_demo/task_chunks_16"
TIER_A = "/data/home/sunsean/upstream_test/tier_a"
TARGET_MODULES = ["net.vae2llm", "net.llm2vae"]
N_STEPS = int(os.environ.get("N_STEPS", "800"))
LR = float(os.environ.get("LR", "1e-4"))
ANCHOR_WEIGHT = float(os.environ.get("ANCHOR_WEIGHT", "1.0"))
N_SEEDS_PER_TASK = 5
SUBSTEPS = 8
SLICE_SIZE = N_SEEDS_PER_TASK * SUBSTEPS  # 40
OUT_TAG = os.environ.get("OUT_TAG", "_both_16tasks")


def load_module_pairs(module_key: str):
    pairs = []
    for chunk_idx in range(4):
        chunk_name = f"chunk{chunk_idx:02d}"
        tasks = open(f"{CHUNK_TASKS_DIR}/{chunk_name}.txt").read().split()
        normal_files = sorted(glob.glob(f"{PAIRS_ROOT}/{chunk_name}/normal/{module_key}/act_*.pt"))
        dark_files = sorted(glob.glob(f"{PAIRS_ROOT}/{chunk_name}/dark/{module_key}/act_*.pt"))
        for i, task_name in enumerate(tasks):
            start = i * SLICE_SIZE
            end = start + SLICE_SIZE
            n_slice = normal_files[start:end]
            d_slice = dark_files[start:end]
            assert len(n_slice) == SLICE_SIZE and len(d_slice) == SLICE_SIZE, (
                f"{module_key}/{task_name}: expected {SLICE_SIZE} files, got {len(n_slice)}/{len(d_slice)}"
            )
            task_pairs = 0
            for n, d in zip(n_slice, d_slice):
                na = torch.load(n, map_location="cpu")
                da = torch.load(d, map_location="cpu")
                if na.shape == da.shape:
                    pairs.append((na, da))
                    task_pairs += 1
            print(f"[{module_key}] {task_name} ({chunk_name}[{i}]): {task_pairs} pairs", flush=True)
    print(f"[{module_key}] TOTAL loaded {len(pairs)} pairs from 16 tasks", flush=True)
    assert len(pairs) > 0
    return pairs


def main() -> None:
    pairs_by_module = {m: load_module_pairs(m.split(".")[-1]) for m in TARGET_MODULES}
    n_pairs = len(pairs_by_module[TARGET_MODULES[0]])
    for m in TARGET_MODULES:
        assert len(pairs_by_module[m]) == n_pairs, "modules must have matched pair counts (collected in the same forward passes)"

    args = server_mod.RobolabServerArgs(checkpoint_path=CKPT, format_prompt_as_json=True)
    service = server_mod.RobolabPolicyService(args)

    import torch._dynamo as _dynamo
    _dynamo.reset()
    _dynamo.config.disable = True

    named = dict(service.model.named_modules())
    targets = {}
    origs = {}
    trainable_params = []
    import copy
    for m in TARGET_MODULES:
        tm = named[m]
        for p in tm.parameters():
            p.requires_grad = False
        with torch.no_grad():
            tm.weight = torch.nn.Parameter(tm.weight.detach().clone(), requires_grad=True)
            if tm.bias is not None:
                tm.bias = torch.nn.Parameter(tm.bias.detach().clone(), requires_grad=True)
        targets[m] = tm
        trainable_params += list(tm.parameters())
        orig = copy.deepcopy(tm)
        for p in orig.parameters():
            p.requires_grad = False
        origs[m] = orig
        print(f"trainable params [{m}]: {sum(p.numel() for p in tm.parameters())}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=LR)

    import random
    losses = []
    with torch.enable_grad():
        for step in range(N_STEPS):
            idx = random.randrange(n_pairs)
            optimizer.zero_grad()
            total_loss = 0.0
            step_log = {}
            for m in TARGET_MODULES:
                normal_x, dark_x = pairs_by_module[m][idx]
                tm, orig = targets[m], origs[m]
                device = next(tm.parameters()).device
                dtype = next(tm.parameters()).dtype
                normal_xd, dark_xd = normal_x.to(device=device, dtype=dtype), dark_x.to(device=device, dtype=dtype)
                with torch.no_grad():
                    orig_normal_target = orig(normal_xd).float()
                pred_dark = tm(dark_xd).float()
                pred_normal = tm(normal_xd).float()
                distill_loss = F.mse_loss(pred_dark, orig_normal_target)
                anchor_loss = F.mse_loss(pred_normal, orig_normal_target)
                m_loss = distill_loss + ANCHOR_WEIGHT * anchor_loss
                total_loss = total_loss + m_loss
                step_log[m] = (m_loss.item(), distill_loss.item(), anchor_loss.item())
            total_loss.backward()
            optimizer.step()
            losses.append(total_loss.item())
            if step % 50 == 0 or step == N_STEPS - 1:
                recent = losses[-50:]
                parts = " | ".join(f"{m}: loss={v[0]:.6f} distill={v[1]:.6f} anchor={v[2]:.6f}" for m, v in step_log.items())
                print(f"step {step:4d} total={total_loss.item():.6f} mean_recent_total={sum(recent)/len(recent):.6f} | {parts}", flush=True)

    for m in TARGET_MODULES:
        tag = m.split(".")[-1]
        out_path = f"{TIER_A}/vae2llm_finetuned_droid_dark{OUT_TAG}__{tag}.pt"
        torch.save(targets[m].state_dict(), out_path)
        print(f"saved [{m}] to {out_path}", flush=True)


if __name__ == "__main__":
    main()

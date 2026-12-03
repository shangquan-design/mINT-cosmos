"""LIBERO counterpart of finetune_droid_dark_both_16tasks.py: fine-tune
net.vae2llm AND net.llm2vae TOGETHER (not just vae2llm alone, as the
earlier collect_and_finetune_vae2llm_libero_new.py did). Module-sweep's
real LIBERO+DROID-averaged scan found these are the two standout bridge
modules -- vae2llm highest on LIBERO, llm2vae highest on DROID -- so the
final production recipe fine-tunes both simultaneously.

Reuses the same color-paired self-distillation + anchor loss recipe and the
same color_pairs_all10 manifest (the 4 LIBERO-10 tasks whose tabletop is a
flat/untextured material, so recoloring actually renders) as the vae2llm-only
script. No action labels needed; both modules' targets are "make a
differently-colored (but otherwise identical) scene produce the same bridge
output as the scene's own wood-table encoding"."""
from __future__ import annotations

import base64
import json
import os
import sys

sys.path.insert(0, "/data/home/sunsean/upstream_test/official_cosmos_framework")

import torch
import torch.nn.functional as F
import tyro
from PIL import Image

from cosmos_framework.scripts.action_policy_server_libero import ActionModelService, ActionServerArgs

CKPT_DIR = "/home/sunsean/.cache/huggingface/hub/models--nvidia--cosmos3-nano-libero10-sft-exports/snapshots/8bf6d86936509b9395035b1933926ed7ed0331d4/iter2000"
STATS = "/data/home/sunsean/upstream_test/official_cosmos_framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json"
TIER_A = "/data/home/sunsean/upstream_test/tier_a"
PAIRS_DIR = f"{TIER_A}/color_pairs_all10"
MANIFEST = f"{PAIRS_DIR}/manifest_valid.json"
TARGET_MODULES = ["net.vae2llm", "net.llm2vae"]
N_STEPS = int(os.environ.get("N_STEPS", "400"))
LR = float(os.environ.get("LR", "1e-4"))
ANCHOR_WEIGHT = float(os.environ.get("ANCHOR_WEIGHT", "1.0"))
OUT_TAG = os.environ.get("OUT_TAG", "_both_libero_new")
HELD_OUT_EVAL_COLORS = {"cyan", "magenta"}  # never trained on, held out for generalization check


def png_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def main() -> None:
    manifest = json.load(open(MANIFEST))
    print(f"loaded manifest with {len(manifest)} scene groups", flush=True)

    print("Loading model in-process...", flush=True)
    argv = [
        "--checkpoint-path", CKPT_DIR,
        "--format-prompt-as-json", "True",
        "--action-normalization", "quantile_rot",
        "--action-stats-path", STATS,
        "--raw-action-dim", "10", "--fps", "20", "--port", "29998",
    ]
    args = tyro.cli(ActionServerArgs, args=argv)
    service = ActionModelService(args)
    print("Model loaded.", flush=True)

    import torch._dynamo as _dynamo
    _dynamo.reset()
    _dynamo.config.disable = True
    print("torch._dynamo disabled.", flush=True)

    named = dict(service.model.named_modules())
    target_modules = {m: named[m] for m in TARGET_MODULES}

    def capture_inputs(req) -> dict[str, torch.Tensor]:
        captured: dict[str, torch.Tensor] = {}
        handles = []
        for m, tm in target_modules.items():
            def pre_hook(module, inp, _m=m):
                captured[_m] = inp[0].detach().float().clone()
            handles.append(tm.register_forward_pre_hook(pre_hook))
        try:
            with torch.no_grad():
                service.predict_policy(req)
        finally:
            for h in handles:
                h.remove()
        return {m: captured[m].clone() for m in TARGET_MODULES}

    # ---- Phase 1: collect training pairs (wood_input, color_input) per group, per module.
    pairs_by_module: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {m: [] for m in TARGET_MODULES}
    for entry in manifest:
        group_tag = entry["group_tag"]
        prompt = entry["prompt"]
        wood_path = f"{PAIRS_DIR}/concat_wood_{group_tag}.png"
        image_size = Image.open(wood_path).size[1]
        req_wood = {"image": png_to_b64(wood_path), "prompt": prompt, "domain_name": "libero", "image_size": image_size}
        wood_inputs = capture_inputs(req_wood)
        train_colors = [c for c in entry["train_colors"] if c not in HELD_OUT_EVAL_COLORS]
        for cname in train_colors:
            color_path = f"{PAIRS_DIR}/concat_{cname}_{group_tag}.png"
            req_color = {"image": png_to_b64(color_path), "prompt": prompt, "domain_name": "libero", "image_size": image_size}
            color_inputs = capture_inputs(req_color)
            for m in TARGET_MODULES:
                if color_inputs[m].shape == wood_inputs[m].shape:
                    pairs_by_module[m].append((wood_inputs[m], color_inputs[m]))
                else:
                    print(f"  [skip] {m}/{group_tag}/{cname}: shape mismatch {color_inputs[m].shape} vs {wood_inputs[m].shape}", flush=True)
        print(f"collected group {group_tag} ({prompt!r}): {len(train_colors)} color pairs", flush=True)

    for m in TARGET_MODULES:
        print(f"[{m}] Total training pairs: {len(pairs_by_module[m])}", flush=True)
    n_pairs = len(pairs_by_module[TARGET_MODULES[0]])
    for m in TARGET_MODULES:
        assert len(pairs_by_module[m]) == n_pairs, "modules must have matched pair counts (collected in the same forward passes)"

    with open(f"{TIER_A}/vae2llm_pairs_meta{OUT_TAG}.json", "w") as f:
        json.dump({
            "n_pairs": n_pairs, "n_groups": len(manifest),
            "pairs_dir": PAIRS_DIR, "target_modules": TARGET_MODULES, "out_tag": OUT_TAG,
            "anchor_weight": ANCHOR_WEIGHT, "n_steps": N_STEPS, "lr": LR,
            "checkpoint": CKPT_DIR,
        }, f, indent=2)

    # ---- Phase 2: freeze everything except vae2llm+llm2vae, train jointly with self-distillation.
    for p in service.model.parameters():
        p.requires_grad = False
    import copy
    origs = {}
    trainable_params = []
    for m in TARGET_MODULES:
        tm = target_modules[m]
        with torch.no_grad():
            tm.weight = torch.nn.Parameter(tm.weight.detach().clone(), requires_grad=True)
            if tm.bias is not None:
                tm.bias = torch.nn.Parameter(tm.bias.detach().clone(), requires_grad=True)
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
                wood_x, color_x = pairs_by_module[m][idx]
                tm, orig = target_modules[m], origs[m]
                device = next(tm.parameters()).device
                dtype = next(tm.parameters()).dtype
                wood_xd, color_xd = wood_x.to(device=device, dtype=dtype), color_x.to(device=device, dtype=dtype)
                with torch.no_grad():
                    orig_wood_target = orig(wood_xd).float()
                pred_color = tm(color_xd).float()
                pred_wood = tm(wood_xd).float()
                distill_loss = F.mse_loss(pred_color, orig_wood_target)
                anchor_loss = F.mse_loss(pred_wood, orig_wood_target)
                m_loss = distill_loss + ANCHOR_WEIGHT * anchor_loss
                total_loss = total_loss + m_loss
                step_log[m] = (m_loss.item(), distill_loss.item(), anchor_loss.item())
            total_loss.backward()
            optimizer.step()
            losses.append(total_loss.item())
            if step % 25 == 0 or step == N_STEPS - 1:
                recent = losses[-25:]
                parts = " | ".join(f"{m}: loss={v[0]:.6f} distill={v[1]:.6f} anchor={v[2]:.6f}" for m, v in step_log.items())
                print(f"step {step:4d} total={total_loss.item():.6f} mean_recent_total={sum(recent)/len(recent):.6f} | {parts}", flush=True)

    for m in TARGET_MODULES:
        tag = m.split(".")[-1]
        out_path = f"{TIER_A}/vae2llm_finetuned{OUT_TAG}__{tag}.pt"
        torch.save(target_modules[m].state_dict(), out_path)
        print(f"saved [{m}] to {out_path}", flush=True)


if __name__ == "__main__":
    main()

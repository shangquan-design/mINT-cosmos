"""Adapted from the original collect_and_finetune_vae2llm.py (built against a
locally-trained Edge checkpoint on the old Hedra-fork framework) to the
CURRENT official NVIDIA cosmos3-nano-libero10-sft-exports checkpoint, served
through the freshly-cloned official cosmos-framework.

Freeze everything except net.vae2llm (a single nn.Linear, patch_latent_dim ->
hidden_size), train it via color-paired self-distillation + anchor loss so
differently-colored (but otherwise identical) scenes produce the same
vae2llm output as the scene's wood-table encoding -- no action labels needed.

Pairs come from only the 4 LIBERO-10 tasks (2, 3, 8, 9) whose tabletop is a
flat/untextured material -- the other 6 tasks' tables are bound to a GPU
texture that this render path never re-uploads, so recoloring them is a
silent no-op (confirmed: mean rendered pixel value identical before/after,
across mat_rgba write, mat_texid unbind, AND raw texture pixel overwrite)."""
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
TARGET_MODULE = "net.vae2llm"
N_STEPS = 400
LR = 1e-4
ANCHOR_WEIGHT = float(os.environ.get("ANCHOR_WEIGHT", "1.0"))
OUT_TAG = os.environ.get("OUT_TAG", "")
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
        "--raw-action-dim", "10", "--fps", "20", "--port", "29997",
    ]
    args = tyro.cli(ActionServerArgs, args=argv)
    service = ActionModelService(args)
    print("Model loaded.", flush=True)

    import torch._dynamo as _dynamo
    _dynamo.reset()
    _dynamo.config.disable = True
    print("torch._dynamo disabled.", flush=True)

    target_module = dict(service.model.named_modules())[TARGET_MODULE]

    def capture_input(req) -> torch.Tensor:
        captured = {}

        def pre_hook(module, inp):
            captured["x"] = inp[0].detach().float().clone()

        h = target_module.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                service.predict_policy(req)
        finally:
            h.remove()
        return captured["x"].clone()

    # ---- Phase 1: collect training pairs (wood_input, color_input) per group.
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for entry in manifest:
        group_tag = entry["group_tag"]
        prompt = entry["prompt"]
        wood_path = f"{PAIRS_DIR}/concat_wood_{group_tag}.png"
        image_size = Image.open(wood_path).size[1]
        req_wood = {"image": png_to_b64(wood_path), "prompt": prompt, "domain_name": "libero", "image_size": image_size}
        wood_input = capture_input(req_wood)
        train_colors = [c for c in entry["train_colors"] if c not in HELD_OUT_EVAL_COLORS]
        for cname in train_colors:
            color_path = f"{PAIRS_DIR}/concat_{cname}_{group_tag}.png"
            req_color = {"image": png_to_b64(color_path), "prompt": prompt, "domain_name": "libero", "image_size": image_size}
            color_input = capture_input(req_color)
            if color_input.shape == wood_input.shape:
                pairs.append((wood_input, color_input))
            else:
                print(f"  [skip] {group_tag}/{cname}: shape mismatch {color_input.shape} vs {wood_input.shape}", flush=True)
        print(f"collected group {group_tag} ({prompt!r}): {len(train_colors)} color pairs", flush=True)

    print(f"\nTotal training pairs: {len(pairs)}", flush=True)
    with open(f"{TIER_A}/vae2llm_pairs_meta_libero_new{OUT_TAG}.json", "w") as f:
        json.dump({
            "n_pairs": len(pairs), "n_groups": len(manifest),
            "pairs_dir": PAIRS_DIR, "target_module": TARGET_MODULE, "out_tag": OUT_TAG,
            "anchor_weight": ANCHOR_WEIGHT, "n_steps": N_STEPS, "lr": LR,
            "checkpoint": CKPT_DIR,
        }, f, indent=2)

    # ---- Phase 2: freeze everything except vae2llm, train with self-distillation.
    for p in service.model.parameters():
        p.requires_grad = False
    print(f"vae2llm.weight is_inference={torch.is_inference(target_module.weight)}", flush=True)
    with torch.no_grad():
        target_module.weight = torch.nn.Parameter(target_module.weight.detach().clone(), requires_grad=True)
        if target_module.bias is not None:
            target_module.bias = torch.nn.Parameter(target_module.bias.detach().clone(), requires_grad=True)
    n_trainable = sum(p.numel() for p in target_module.parameters())
    print(f"trainable params (vae2llm only): {n_trainable}, is_inference now={torch.is_inference(target_module.weight)}", flush=True)

    import copy
    orig_module = copy.deepcopy(target_module)
    for p in orig_module.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW(target_module.parameters(), lr=LR)

    import random
    losses, distill_losses, anchor_losses = [], [], []
    with torch.enable_grad():
        for step in range(N_STEPS):
            wood_x, color_x = random.choice(pairs)
            device = next(target_module.parameters()).device
            dtype = next(target_module.parameters()).dtype
            wood_xd, color_xd = wood_x.to(device=device, dtype=dtype), color_x.to(device=device, dtype=dtype)
            with torch.no_grad():
                orig_wood_target = orig_module(wood_xd).float()
            pred_color = target_module(color_xd).float()
            pred_wood = target_module(wood_xd).float()
            distill_loss = F.mse_loss(pred_color, orig_wood_target)
            anchor_loss = F.mse_loss(pred_wood, orig_wood_target)
            loss = distill_loss + ANCHOR_WEIGHT * anchor_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            distill_losses.append(distill_loss.item())
            anchor_losses.append(anchor_loss.item())
            if step % 25 == 0 or step == N_STEPS - 1:
                recent = losses[-25:]
                print(f"step {step:4d}  loss={loss.item():.6f}  distill={distill_loss.item():.6f}  anchor={anchor_loss.item():.6f}  mean_recent={sum(recent) / len(recent):.6f}", flush=True)

    out_path = f"{TIER_A}/vae2llm_finetuned_libero_new{OUT_TAG}.pt"
    torch.save(target_module.state_dict(), out_path)
    print(f"saved fine-tuned vae2llm state_dict to {out_path}", flush=True)
    with open(f"{TIER_A}/vae2llm_finetune_losses_libero_new{OUT_TAG}.json", "w") as f:
        json.dump({"total": losses, "distill": distill_losses, "anchor": anchor_losses}, f)
    print(f"saved vae2llm_finetune_losses_libero_new{OUT_TAG}.json", flush=True)


if __name__ == "__main__":
    main()

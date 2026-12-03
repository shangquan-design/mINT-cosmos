"""Wrapper around the official action_policy_server_libero.py CLI entrypoint
that, after the model loads normally, swaps net.vae2llm's weights for the
color-robustness-finetuned state_dict -- everything else (sampler, action
normalization, checkpoint, serving loop) stays exactly the stock server."""
import os
import sys

sys.path.insert(0, "/data/home/sunsean/upstream_test/official_cosmos_framework")

import torch

import cosmos_framework.scripts.action_policy_server_libero as server_mod

FINETUNED_PATH = os.environ.get(
    "FINETUNED_VAE2LLM_PATH", "/data/home/sunsean/upstream_test/tier_a/vae2llm_finetuned_libero_new.pt"
)

_orig_init = server_mod.ActionModelService.__init__


def _patched_init(self, args):
    _orig_init(self, args)
    target = dict(self.model.named_modules())["net.vae2llm"]
    state = torch.load(FINETUNED_PATH, map_location="cpu")
    with torch.no_grad():
        target.weight.copy_(state["weight"].to(device=target.weight.device, dtype=target.weight.dtype))
        if target.bias is not None and "bias" in state:
            target.bias.copy_(state["bias"].to(device=target.bias.device, dtype=target.bias.dtype))
    print(f"[finetuned-vae2llm] swapped in weights from {FINETUNED_PATH}", flush=True)


server_mod.ActionModelService.__init__ = _patched_init

if __name__ == "__main__":
    server_mod.main()

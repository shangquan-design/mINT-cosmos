"""Server wrapper: swap in BOTH the dark-scene-finetuned net.vae2llm and
net.llm2vae weights after normal model load, for evaluating the combined
fine-tune recipe under the 0.01x dark condition."""
import os
import sys

sys.path.insert(0, "/data/home/sunsean/upstream_test/official_cosmos_framework")

import torch

import cosmos_framework.scripts.action_policy_server_robolab as server_mod

TIER_A = "/data/home/sunsean/upstream_test/tier_a"
VAE2LLM_PATH = os.environ.get("FINETUNED_VAE2LLM_PATH", f"{TIER_A}/vae2llm_finetuned_droid_dark_both_16tasks__vae2llm.pt")
LLM2VAE_PATH = os.environ.get("FINETUNED_LLM2VAE_PATH", f"{TIER_A}/vae2llm_finetuned_droid_dark_both_16tasks__llm2vae.pt")

_orig_init = server_mod.RobolabPolicyService.__init__


def _patched_init(self, args):
    _orig_init(self, args)
    named = dict(self.model.named_modules())
    for module_name, path in [("net.vae2llm", VAE2LLM_PATH), ("net.llm2vae", LLM2VAE_PATH)]:
        target = named[module_name]
        state = torch.load(path, map_location="cpu")
        with torch.no_grad():
            target.weight.copy_(state["weight"].to(device=target.weight.device, dtype=target.weight.dtype))
            if target.bias is not None and "bias" in state:
                target.bias.copy_(state["bias"].to(device=target.bias.device, dtype=target.bias.dtype))
        print(f"[finetuned-both-droid-dark] swapped in {module_name} weights from {path}", flush=True)


server_mod.RobolabPolicyService.__init__ = _patched_init

if __name__ == "__main__":
    server_mod.main()

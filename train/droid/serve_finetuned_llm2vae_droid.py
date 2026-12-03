"""Server wrapper: swap in the dark-scene-finetuned net.llm2vae weights
after normal model load, for evaluating recovery under the 0.01x dark
condition. Same pattern as server_finetuned_droid_dark.py but targets
llm2vae instead of vae2llm."""
import os
import sys

sys.path.insert(0, "/data/home/sunsean/upstream_test/official_cosmos_framework")

import torch

import cosmos_framework.scripts.action_policy_server_robolab as server_mod

FINETUNED_PATH = os.environ.get(
    "FINETUNED_LLM2VAE_PATH", "/data/home/sunsean/upstream_test/tier_a/vae2llm_finetuned_droid_dark_llm2vae_16tasks.pt"
)

_orig_init = server_mod.RobolabPolicyService.__init__


def _patched_init(self, args):
    _orig_init(self, args)
    target = dict(self.model.named_modules())["net.llm2vae"]
    state = torch.load(FINETUNED_PATH, map_location="cpu")
    with torch.no_grad():
        target.weight.copy_(state["weight"].to(device=target.weight.device, dtype=target.weight.dtype))
        if target.bias is not None and "bias" in state:
            target.bias.copy_(state["bias"].to(device=target.bias.device, dtype=target.bias.dtype))
    print(f"[finetuned-llm2vae-droid-dark] swapped in weights from {FINETUNED_PATH}", flush=True)


server_mod.RobolabPolicyService.__init__ = _patched_init

if __name__ == "__main__":
    server_mod.main()

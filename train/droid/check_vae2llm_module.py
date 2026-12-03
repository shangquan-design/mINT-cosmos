import sys

sys.path.insert(0, "/data/home/sunsean/upstream_test/official_cosmos_framework")
import tyro

from cosmos_framework.scripts.action_policy_server_robolab import RobolabPolicyService, RobolabServerArgs

CKPT = "/data/home/sunsean/upstream_test/droid_demo/Cosmos3-Edge-Policy-DROID"

argv = ["--checkpoint-path", CKPT, "--port", "29998", "--format-prompt-as-json", "True"]
args = tyro.cli(RobolabServerArgs, args=argv)
service = RobolabPolicyService(args)
print("Model loaded.", flush=True)

names = dict(service.model.named_modules())
hits = [n for n in names if "vae2llm" in n.lower()]
print("candidate modules:", hits, flush=True)
for n in hits:
    m = names[n]
    print(f"  {n}: {type(m).__name__}", flush=True)
    if hasattr(m, "weight"):
        print(f"    weight shape: {tuple(m.weight.shape)}", flush=True)
print("=== DONE ===", flush=True)

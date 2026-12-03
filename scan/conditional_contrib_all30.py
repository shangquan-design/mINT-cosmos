"""For the Figure 5 visualization: compute each of the 27 non-selected
candidates' INCREMENTAL R^2 contribution given that {vae2llm, L4, L15} are
ALREADY in the model -- this is the quantity that actually determines
significance (and should correctly show them all as small), unlike raw
marginal/univariate R^2 which is inflated by cross-layer collinearity."""
import json
import numpy as np
import torch
from sklearn.linear_model import LinearRegression

BASE = "/data/home/sunsean/upstream_test/tier_a/droid_regression_acts/chunk00"
N_SAMPLES = 200
N_LAYERS = 28
FEATURE_NAMES = ["vae2llm", "llm2vae"] + [f"L{i}_o_proj_moe_gen" for i in range(N_LAYERS)]
TARGET_NAME = "llm2action_out"
SELECTED = ["L4_o_proj_moe_gen", "L15_o_proj_moe_gen", "vae2llm"]


def divergence_scalar(a, b):
    diff = (a - b).float()
    per_token_l2 = diff.flatten(1).norm(dim=-1) if diff.dim() > 1 else diff.abs()
    return per_token_l2.mean().item()


def load_feature(name):
    vals = np.zeros(N_SAMPLES, dtype=np.float64)
    for i in range(N_SAMPLES):
        a = torch.load(f"{BASE}/normal/{name}/act_{i:04d}.pt")
        b = torch.load(f"{BASE}/dark/{name}/act_{i:04d}.pt")
        vals[i] = divergence_scalar(a, b)
    return vals


def zscore(x):
    mu, sd = x.mean(), x.std()
    return (x - mu) / sd if sd > 0 else x - mu


def r2(X, y):
    if X.shape[1] == 0:
        return 0.0
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def main():
    print("Loading target...")
    y = zscore(load_feature(TARGET_NAME))

    print("Loading all 30 features...")
    features = {}
    for name in FEATURE_NAMES:
        features[name] = zscore(load_feature(name))
        print(f"  loaded {name}")

    X_base = np.concatenate([features[name][:, None] for name in SELECTED], axis=1)
    base_r2 = r2(X_base, y)
    print(f"\nBase R^2 with {SELECTED} = {base_r2:.4f}")

    conditional = {}
    for name in FEATURE_NAMES:
        if name in SELECTED:
            conditional[name] = None  # shown separately as the stepwise incremental values
            continue
        X_with = np.concatenate([X_base, features[name][:, None]], axis=1)
        full_r2 = r2(X_with, y)
        conditional[name] = full_r2 - base_r2
        print(f"  {name:24s} conditional_delta_R2={conditional[name]:.4f}")

    out = {"base_r2_given_selected": base_r2, "selected": SELECTED, "conditional_delta_r2_rest": conditional}
    out_path = "/data/home/sunsean/upstream_test/tier_a/droid_regression_acts/conditional_contrib_result.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

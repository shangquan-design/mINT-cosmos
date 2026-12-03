"""Regression analysis for Michael Loh's request:

"I think we can collect all the activation divergence and its delta on the
flow velocity and we can do a linear regression on that. Then we can unfreeze
the parameters that contribute to 80% or 90% of the total impact to action
velocity."

Pipeline:
  1. For each of the 30 hooked modules (vae2llm, llm2vae, L0..L27 o_proj_moe_gen),
     and for each of the 200 matched normal/dark samples, compute a scalar
     "activation divergence" = mean per-token L2 distance between the normal
     and dark activation tensors (same shape per sample, verified earlier).
  2. Compute the same kind of scalar for llm2action_out (the predicted
     action/velocity) -- this is the regression TARGET.
  3. Standardize all 30 feature vectors (z-score across the 200 samples).
  4. Forward stepwise least-squares: at each step, try adding each remaining
     feature, keep the one that most increases R^2, test significance of that
     R^2 increase via a permutation test (shuffle the target 2000x, refit,
     compare). Stop when the best candidate's p-value > 0.05.
  5. Report modules in selection order with their incremental and cumulative
     R^2 contribution (normalized to sum to 1 across selected modules), and
     find the prefix that reaches 80% / 90% of the final cumulative R^2.
"""
import json
import numpy as np
import torch
from sklearn.linear_model import LinearRegression

BASE = "/data/home/sunsean/upstream_test/tier_a/droid_regression_acts/chunk00"
N_SAMPLES = 200
N_LAYERS = 28
FEATURE_NAMES = ["vae2llm", "llm2vae"] + [f"L{i}_o_proj_moe_gen" for i in range(N_LAYERS)]
TARGET_NAME = "llm2action_out"

rng = np.random.default_rng(0)


def divergence_scalar(a: torch.Tensor, b: torch.Tensor) -> float:
    # mean per-token L2 distance, so modules with different token counts /
    # feature dims are on a comparable per-token footing
    diff = (a - b).float()
    per_token_l2 = diff.flatten(1).norm(dim=-1) if diff.dim() > 1 else diff.abs()
    return per_token_l2.mean().item()


def load_feature(name: str) -> np.ndarray:
    vals = np.zeros(N_SAMPLES, dtype=np.float64)
    for i in range(N_SAMPLES):
        a = torch.load(f"{BASE}/normal/{name}/act_{i:04d}.pt")
        b = torch.load(f"{BASE}/dark/{name}/act_{i:04d}.pt")
        vals[i] = divergence_scalar(a, b)
    return vals


def zscore(x: np.ndarray) -> np.ndarray:
    mu, sd = x.mean(), x.std()
    return (x - mu) / sd if sd > 0 else x - mu


def r2(X: np.ndarray, y: np.ndarray) -> float:
    if X.shape[1] == 0:
        return 0.0
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def permutation_pvalue(X_selected: np.ndarray, X_candidate: np.ndarray, y: np.ndarray,
                        n_perm: int = 2000) -> tuple[float, float]:
    base_r2 = r2(X_selected, y)
    full_r2 = r2(np.concatenate([X_selected, X_candidate[:, None]], axis=1), y)
    observed_delta = full_r2 - base_r2

    null_deltas = np.zeros(n_perm)
    for p in range(n_perm):
        y_perm = rng.permutation(y)
        base_r2_p = r2(X_selected, y_perm)
        full_r2_p = r2(np.concatenate([X_selected, X_candidate[:, None]], axis=1), y_perm)
        null_deltas[p] = full_r2_p - base_r2_p

    pval = (np.sum(null_deltas >= observed_delta) + 1) / (n_perm + 1)
    return observed_delta, pval


def main():
    print("Loading target (llm2action_out) divergence...")
    y_raw = load_feature(TARGET_NAME)
    y = zscore(y_raw)

    print("Loading 30 module divergence features...")
    features = {}
    for name in FEATURE_NAMES:
        features[name] = zscore(load_feature(name))
        print(f"  loaded {name}")

    print("\nStandalone (univariate) R^2 for all 30 candidates vs target...")
    marginal_r2 = {}
    for name in FEATURE_NAMES:
        marginal_r2[name] = r2(features[name][:, None], y)
        print(f"  {name:24s} marginal_R2={marginal_r2[name]:.4f}")

    remaining = list(FEATURE_NAMES)
    selected = []
    X_selected = np.zeros((N_SAMPLES, 0))
    steps = []

    print("\nForward stepwise selection (permutation test, alpha=0.05)...")
    while remaining:
        best_name = None
        best_delta = -np.inf
        best_pval = None
        for name in remaining:
            cand = features[name]
            delta, pval = permutation_pvalue(X_selected, cand, y, n_perm=500)
            if delta > best_delta:
                best_delta = delta
                best_name = name
                best_pval = pval

        # re-run the winner with a higher-precision permutation test
        cand = features[best_name]
        delta, pval = permutation_pvalue(X_selected, cand, y, n_perm=3000)

        if pval > 0.05:
            print(f"  stopping: best candidate {best_name} delta_R2={delta:.4f} p={pval:.4f} (not significant)")
            break

        X_selected = np.concatenate([X_selected, cand[:, None]], axis=1)
        selected.append(best_name)
        remaining.remove(best_name)
        cum_r2 = r2(X_selected, y)
        steps.append({"module": best_name, "delta_r2": delta, "p_value": pval, "cumulative_r2": cum_r2})
        print(f"  + {best_name:24s} delta_R2={delta:.4f}  p={pval:.4f}  cumulative_R2={cum_r2:.4f}")

    final_r2 = steps[-1]["cumulative_r2"] if steps else 0.0
    print(f"\nFinal model: {len(selected)} modules, R^2={final_r2:.4f}")

    print("\nModule contributions (normalized to the final model's R^2):")
    cum = 0.0
    cutoff_80 = None
    cutoff_90 = None
    results = []
    for s in steps:
        frac = s["delta_r2"] / final_r2 if final_r2 > 0 else 0.0
        cum += frac
        results.append({
            "module": s["module"],
            "delta_r2": s["delta_r2"],
            "p_value": s["p_value"],
            "frac_of_total": frac,
            "cumulative_frac": cum,
        })
        print(f"  {s['module']:24s} delta_R2={s['delta_r2']:.4f}  frac={frac:.3f}  cumulative={cum:.3f}")
        if cutoff_80 is None and cum >= 0.80:
            cutoff_80 = s["module"]
        if cutoff_90 is None and cum >= 0.90:
            cutoff_90 = s["module"]

    print(f"\n80% cumulative contribution reached at: {cutoff_80}")
    print(f"90% cumulative contribution reached at: {cutoff_90}")

    out = {
        "n_samples": N_SAMPLES,
        "final_r2": final_r2,
        "selected_modules_in_order": selected,
        "contributions": results,
        "cutoff_80pct_module": cutoff_80,
        "cutoff_90pct_module": cutoff_90,
        "marginal_r2_all_30": marginal_r2,
    }
    out_path = "/data/home/sunsean/upstream_test/tier_a/droid_regression_acts/regression_result.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved full result to {out_path}")


if __name__ == "__main__":
    main()

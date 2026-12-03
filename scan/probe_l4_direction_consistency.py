"""Follow-up to Mike's doc comment: "examine why L4 is so significant. what is
this layer learning? contrast? brightness? and why here?"

Context: the regression dataset's "dark" condition is NOT a color/texture
change (unlike the blue-table work) -- it is a scene-wide light-intensity cut
to 1% of normal (client_collect_dark_pairs_multitask.py: scale=0.01 on both
the sphere and dome lights) plus a tonemap-operator change. So the perturbation
IS, almost literally, "brightness/exposure", confirming this is a sane
hypothesis to test rather than a guess.

Test: if a layer is mostly encoding a *global, scene-independent* photometric
signal (brightness/exposure), then its (dark - normal) activation shift should
point in roughly the SAME direction across many different tasks/scenes/seeds,
since the same light-intensity cut was applied every time. If a layer is
mostly encoding scene-/task-specific semantic content, the shift direction
should vary a lot sample to sample (no single dominant direction), since the
content differs per sample.

Method, per layer:
  1. Mean-pool each sample's activation over the token dimension -> one vector
     per sample per condition.
  2. delta_i = dark_i - normal_i  (200 delta vectors, D-dim)
  3. (a) mean pairwise cosine similarity among the 200 deltas -- a single
         "common direction" look like a tight cluster of high cosine sims.
     (b) PCA on the 200 deltas -- a single dominant mechanism looks like a
         tiny number of components explaining almost all the variance.
  4. Run this for the 3 selected modules (vae2llm, L4, L15) and a spread of
     comparison layers across depth (L0, L1, L8, L20, L27, llm2vae) to see
     whether "consistent global direction" tracks the regression's selection
     and/or depth.
"""
import json

import numpy as np
import torch

BASE = "/data/home/sunsean/upstream_test/tier_a/droid_regression_acts/chunk00"
N_SAMPLES = 200
LAYERS = ["vae2llm", "L0_o_proj_moe_gen", "L1_o_proj_moe_gen", "L4_o_proj_moe_gen",
          "L8_o_proj_moe_gen", "L15_o_proj_moe_gen", "L20_o_proj_moe_gen",
          "L27_o_proj_moe_gen", "llm2vae"]


def load_mean_pooled(name: str) -> tuple[np.ndarray, np.ndarray]:
    normal = np.zeros((N_SAMPLES, ), dtype=object)
    dark = np.zeros((N_SAMPLES, ), dtype=object)
    normal_vecs = []
    dark_vecs = []
    for i in range(N_SAMPLES):
        a = torch.load(f"{BASE}/normal/{name}/act_{i:04d}.pt")
        b = torch.load(f"{BASE}/dark/{name}/act_{i:04d}.pt")
        a_mean = a.mean(dim=0).numpy() if a.dim() > 1 else a.numpy()
        b_mean = b.mean(dim=0).numpy() if b.dim() > 1 else b.numpy()
        normal_vecs.append(a_mean)
        dark_vecs.append(b_mean)
    return np.stack(normal_vecs), np.stack(dark_vecs)


def analyze_layer(name: str) -> dict:
    normal, dark = load_mean_pooled(name)
    delta = dark - normal  # (N, D)

    # (a) mean pairwise cosine similarity
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    unit = delta / norms
    sim = unit @ unit.T
    iu = np.triu_indices(N_SAMPLES, k=1)
    mean_cos = float(sim[iu].mean())
    std_cos = float(sim[iu].std())

    # (b) PCA on deltas: variance explained by top-1 / top-3 components
    delta_c = delta - delta.mean(axis=0, keepdims=True)
    # economy SVD
    try:
        u, s, vt = np.linalg.svd(delta_c, full_matrices=False)
        var = s ** 2
        var_ratio = var / var.sum()
        top1 = float(var_ratio[0])
        top3 = float(var_ratio[:3].sum())
    except np.linalg.LinAlgError:
        top1 = top3 = float("nan")

    # magnitude of the shift itself (how much does dark condition move this layer at all)
    mean_delta_norm = float(np.linalg.norm(delta, axis=1).mean())
    mean_normal_norm = float(np.linalg.norm(normal, axis=1).mean())
    rel_shift = mean_delta_norm / mean_normal_norm if mean_normal_norm > 0 else float("nan")

    return {
        "layer": name,
        "mean_pairwise_cosine": mean_cos,
        "std_pairwise_cosine": std_cos,
        "pca_top1_var_ratio": top1,
        "pca_top3_var_ratio": top3,
        "mean_delta_norm": mean_delta_norm,
        "mean_normal_norm": mean_normal_norm,
        "relative_shift": rel_shift,
    }


if __name__ == "__main__":
    results = []
    for name in LAYERS:
        print(f"analyzing {name} ...", flush=True)
        r = analyze_layer(name)
        results.append(r)
        print(f"  mean_pairwise_cosine={r['mean_pairwise_cosine']:.3f} "
              f"pca_top1={r['pca_top1_var_ratio']:.3f} "
              f"pca_top3={r['pca_top3_var_ratio']:.3f} "
              f"relative_shift={r['relative_shift']:.3f}", flush=True)

    with open("/data/home/sunsean/upstream_test/tier_a/droid_regression_acts/l4_direction_probe.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved l4_direction_probe.json")

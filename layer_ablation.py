"""
CLSD - Layer-by-layer ablation
---------------------------------------------------------------------------
The 4 summary drift stats (sum/var/late/peak) collapse all 12 layer
transitions into one number each. This can hide signal that's concentrated
in just one or two specific layers. This script tests each layer and each
transition INDIVIDUALLY, so we can see exactly where (if anywhere) the
separating information lives.

TWO complementary tests:
  (A) Raw embedding per layer: for each layer l, use the raw 768-dim
      embedding at that layer alone as classifier input. This tests
      whether some layer's representation directly encodes something
      related to the label - independent of any drift computation.
  (B) Single transition drift: for each transition i (between layer i and
      i+1), use ONLY that one scalar cosine-distance value as the
      classifier input. This tests exactly where in the "journey" the
      drift itself is most informative.

Can be run on the FULL dataset, or restricted to a subset (e.g. excluding
HaluEval-QA) via --exclude_source, to check whether a real but subtle
cross-dataset signal might be hiding in a specific layer that the pooled
4-stat summary missed.

USAGE:
    python layer_ablation.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv

    python layer_ablation.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv --exclude_source halueval_qa
---------------------------------------------------------------------------
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--drift_dir", type=str, required=True)
parser.add_argument("--prepared_file", type=str, required=True)
parser.add_argument("--exclude_source", type=str, default=None,
                     help="If set, drop this source before running the ablation (e.g. halueval_qa)")
parser.add_argument("--only_source", type=str, default=None,
                     help="If set, keep ONLY this source before running the ablation")
parser.add_argument("--n_folds", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

drift_df = pd.read_csv(f"{args.drift_dir}/drift_scores.csv")
layer_embeddings = np.load(f"{args.drift_dir}/layer_embeddings.npy")  # (n, num_layers, hidden_dim)
source_df = pd.read_csv(args.prepared_file)[["text", "source"]]

merged = drift_df.reset_index().merge(source_df, on="text", how="left")
keep_idx = merged["index"].values  # positions into the original layer_embeddings array

if args.exclude_source:
    mask = merged["source"] != args.exclude_source
    merged = merged[mask]
    keep_idx = keep_idx[mask.values]
    print(f"Excluded source '{args.exclude_source}': {len(merged)} rows remain")

if args.only_source:
    mask = merged["source"] == args.only_source
    merged = merged[mask]
    keep_idx = keep_idx[mask.values]
    print(f"Restricted to source '{args.only_source}': {len(merged)} rows remain")

labels = merged["label"].values
layer_embeddings = layer_embeddings[keep_idx]  # subset to match filtered rows

n, num_layers, hidden_dim = layer_embeddings.shape
print(f"\nRunning ablation on {n} claims, {num_layers} layers, {hidden_dim}-dim embeddings")
print(f"Label balance: {pd.Series(labels).value_counts().to_dict()}\n")


def cosine_distance_batch(a, b):
    a_norm = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return 1.0 - np.sum(a_norm * b_norm, axis=-1)


def cv_auroc(X, y, n_folds, seed):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    scores = cross_val_score(clf, X, y, cv=skf, scoring="roc_auc")
    return scores.mean(), scores.std()


# ---------------------------------------------------------------------------
# Test A: raw embedding at each individual layer
# ---------------------------------------------------------------------------
print("=== Test A: raw embedding, one layer at a time ===")
layer_results = []
for l in range(num_layers):
    X = layer_embeddings[:, l, :]  # (n, hidden_dim)
    mean_auc, std_auc = cv_auroc(X, labels, args.n_folds, args.seed)
    layer_results.append((l, mean_auc, std_auc))
    print(f"  layer {l:2d}: AUROC = {mean_auc:.3f} +/- {std_auc:.3f}")

best_layer = max(layer_results, key=lambda r: r[1])
print(f"\nBest single layer: layer {best_layer[0]} (AUROC {best_layer[1]:.3f})")

# ---------------------------------------------------------------------------
# Test B: single transition drift value at each individual transition
# ---------------------------------------------------------------------------
print("\n=== Test B: single transition drift (d_i), one transition at a time ===")
transition_results = []
for i in range(num_layers - 1):
    d_i = cosine_distance_batch(layer_embeddings[:, i, :], layer_embeddings[:, i + 1, :]).reshape(-1, 1)
    mean_auc, std_auc = cv_auroc(d_i, labels, args.n_folds, args.seed)
    transition_results.append((i, mean_auc, std_auc))
    print(f"  transition {i:2d} -> {i+1:2d}: AUROC = {mean_auc:.3f} +/- {std_auc:.3f}")

best_transition = max(transition_results, key=lambda r: r[1])
print(f"\nBest single transition: {best_transition[0]} -> {best_transition[0]+1} (AUROC {best_transition[1]:.3f})")

# ---------------------------------------------------------------------------
# Save results + plot
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

layers_x = [r[0] for r in layer_results]
layers_auc = [r[1] for r in layer_results]
layers_std = [r[2] for r in layer_results]
axes[0].errorbar(layers_x, layers_auc, yerr=layers_std, marker="o", capsize=3)
axes[0].axhline(0.5, color="gray", linestyle="--", label="chance")
axes[0].set_xlabel("Layer index")
axes[0].set_ylabel("AUROC")
axes[0].set_title("Test A: raw embedding per layer")
axes[0].legend()

trans_x = [r[0] for r in transition_results]
trans_auc = [r[1] for r in transition_results]
trans_std = [r[2] for r in transition_results]
axes[1].errorbar(trans_x, trans_auc, yerr=trans_std, marker="o", capsize=3, color="tab:orange")
axes[1].axhline(0.5, color="gray", linestyle="--", label="chance")
axes[1].set_xlabel("Transition index (layer i -> i+1)")
axes[1].set_ylabel("AUROC")
axes[1].set_title("Test B: single transition drift")
axes[1].legend()

plt.tight_layout()
out_name = f"{args.drift_dir}/layer_ablation"
if args.exclude_source:
    out_name += f"_excl_{args.exclude_source}"
if args.only_source:
    out_name += f"_only_{args.only_source}"
plt.savefig(out_name + ".png", dpi=150)

results_df = pd.DataFrame({
    "layer": layers_x, "layer_embedding_auroc": layers_auc, "layer_embedding_std": layers_std,
})
trans_df = pd.DataFrame({
    "transition": trans_x, "transition_drift_auroc": trans_auc, "transition_drift_std": trans_std,
})
results_df.to_csv(out_name + "_layers.csv", index=False)
trans_df.to_csv(out_name + "_transitions.csv", index=False)

print(f"\nSaved: {out_name}.png, {out_name}_layers.csv, {out_name}_transitions.csv")
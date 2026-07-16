"""
CLSD - Cross-validated separability check
---------------------------------------------------------------------------
A single 70/30 train/test split (what train_classifier_on_drift.py does) is
noisy at n=150 - the AUROC can shift meaningfully depending on which rows
happened to land in the test set. This script instead runs stratified
K-FOLD cross-validation, so every claim gets tested exactly once across
the folds, and reports the mean AUROC +/- standard deviation across folds.

If the mean CV AUROC is close to the single-split number AND the standard
deviation isn't huge, that's good evidence the signal is real rather than
a lucky split. A large std (e.g. +/- 0.15) means the result is fragile.

USAGE:
    python cross_validate_drift.py --drift_dir clsd_output_gpt2_last
    python cross_validate_drift.py --drift_dir clsd_output_gpt2_mean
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
parser.add_argument("--drift_dir", type=str, default="clsd_output")
parser.add_argument("--n_folds", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

print(f"Loading from {args.drift_dir}/ ...\n")

drift_df = pd.read_csv(f"{args.drift_dir}/drift_scores.csv")
layer_embeddings = np.load(f"{args.drift_dir}/layer_embeddings.npy")
labels = drift_df["label"].values

print(f"Loaded {len(labels)} claims, running {args.n_folds}-fold stratified CV\n")


def cosine_distance_batch(a, b):
    a_norm = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return 1.0 - np.sum(a_norm * b_norm, axis=-1)


def build_full_step_distance_features(layer_embeddings):
    n, num_layers, _ = layer_embeddings.shape
    features = np.zeros((n, num_layers - 1))
    for i in range(num_layers - 1):
        features[:, i] = cosine_distance_batch(layer_embeddings[:, i, :], layer_embeddings[:, i + 1, :])
    return features


def run_cv(X, y, feature_name, n_folds, seed):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    scores = cross_val_score(clf, X, y, cv=skf, scoring="roc_auc")
    print(f"[{feature_name}]")
    print(f"  per-fold AUROC: {np.round(scores, 3).tolist()}")
    print(f"  mean AUROC: {scores.mean():.3f}  +/- {scores.std():.3f}\n")
    return scores.mean(), scores.std()


print("=== CV test: 4 summary drift stats ===")
X_summary = drift_df[["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]].values
mean_summary, std_summary = run_cv(X_summary, labels, "summary stats (4 features)", args.n_folds, args.seed)

print("=== CV test: full per-layer step-distance vector ===")
X_full = build_full_step_distance_features(layer_embeddings)
mean_full, std_full = run_cv(X_full, labels, f"full step vector ({X_full.shape[1]} features)", args.n_folds, args.seed)

print("=== Interpretation ===")
print("AUROC 0.5 = no signal | 0.6 = weak | 0.7+ = meaningful")
print("Large std (e.g. > 0.12) across folds = result is fragile, treat with caution")
best_mean = max(mean_summary, mean_full)
best_std = std_summary if mean_summary >= mean_full else std_full
print(f"\nBest: mean AUROC {best_mean:.3f} +/- {best_std:.3f}")
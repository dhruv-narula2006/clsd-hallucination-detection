"""
CLSD - Sensitive separability test via classifier (not just mean comparison)
---------------------------------------------------------------------------
Mean-difference comparisons (what we did so far) only catch signal that
shifts the AVERAGE drift score. If hallucinated vs grounded claims differ
in spread, or in a combination of features rather than any single one,
a mean comparison misses it entirely even if real signal exists.

This script trains a small Logistic Regression classifier on:
  (a) the 4 summary drift stats (clsd_sum, clsd_var, clsd_late, clsd_peak)
  (b) the FULL per-layer step-distance vector (more information, 12 numbers
      instead of 4 summaries) - computed fresh from layer_embeddings.npy

...and reports accuracy + AUROC with a proper train/test split, plus a
random-baseline comparison so the numbers are interpretable.

USAGE:
    python train_classifier_on_drift.py --drift_dir clsd_output
    python train_classifier_on_drift.py --drift_dir clsd_output_roberta
    python train_classifier_on_drift.py --drift_dir clsd_output_deberta
---------------------------------------------------------------------------
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser()
parser.add_argument("--drift_dir", type=str, default="clsd_output")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

print(f"Loading from {args.drift_dir}/ ...\n")

drift_df = pd.read_csv(f"{args.drift_dir}/drift_scores.csv")
layer_embeddings = np.load(f"{args.drift_dir}/layer_embeddings.npy")  # (n, num_layers, hidden_dim)
labels = drift_df["label"].values

print(f"Loaded {len(labels)} claims, {layer_embeddings.shape[1]} layers, "
      f"{layer_embeddings.shape[2]}-dim embeddings")
print(f"Label balance: {pd.Series(labels).value_counts().to_dict()}\n")


def cosine_distance_batch(a, b):
    a_norm = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return 1.0 - np.sum(a_norm * b_norm, axis=-1)


def build_full_step_distance_features(layer_embeddings):
    """Returns (n_claims, num_layers - 1) matrix of layer-to-layer distances."""
    n, num_layers, _ = layer_embeddings.shape
    features = np.zeros((n, num_layers - 1))
    for i in range(num_layers - 1):
        features[:, i] = cosine_distance_batch(layer_embeddings[:, i, :], layer_embeddings[:, i + 1, :])
    return features


def evaluate(X, y, feature_name, seed):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)[:, 1]
    preds = clf.predict(X_test)

    acc = accuracy_score(y_test, preds)
    try:
        auc = roc_auc_score(y_test, probs)
    except ValueError:
        auc = float("nan")  # happens if test set ends up single-class

    print(f"[{feature_name}]  n_test={len(y_test)}  accuracy={acc:.3f}  AUROC={auc:.3f}")
    return auc


print("=== Classifier test: 4 summary drift stats ===")
X_summary = drift_df[["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]].values
auc_summary = evaluate(X_summary, labels, "summary stats (4 features)", args.seed)

print("\n=== Classifier test: full per-layer step-distance vector ===")
X_full = build_full_step_distance_features(layer_embeddings)
auc_full = evaluate(X_full, labels, f"full step vector ({X_full.shape[1]} features)", args.seed)

print("\n=== Interpretation guide ===")
print("AUROC 0.5  = no better than random guessing (no signal)")
print("AUROC 0.6  = weak signal")
print("AUROC 0.7+ = meaningful signal worth building on")
print(f"\nBest AUROC here: {max(auc_summary, auc_full):.3f}")
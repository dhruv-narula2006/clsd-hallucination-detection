"""
CLSD - Confound check: does token length alone explain the signal?
---------------------------------------------------------------------------
The per-source breakdown showed inconsistent signs across datasets - a
classic symptom of a confound (e.g. length/style differences between
grounded and hallucinated text that differ per-dataset) rather than a real
universal effect.

This script tests the simplest possible confound: token count. If a
classifier using ONLY sequence length achieves similar AUROC to the CLSD
drift features, that's strong evidence CLSD isn't adding real signal -
it's just correlating with length, same as the length artifact already
documented in HaluEval.

USAGE:
    python check_length_confound.py --drift_dir clsd_output_gpt2_last --prepared_file data/prepared/combined_small.csv
---------------------------------------------------------------------------
"""

import argparse
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--drift_dir", type=str, default="clsd_output")
parser.add_argument("--prepared_file", type=str, default="data/prepared/combined_small.csv")
parser.add_argument("--tokenizer_name", type=str, default="gpt2",
                     help="Which tokenizer to count tokens with (match whichever model produced the drift scores)")
parser.add_argument("--n_folds", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

print(f"Loading drift scores from {args.drift_dir}/drift_scores.csv ...")
drift_df = pd.read_csv(f"{args.drift_dir}/drift_scores.csv")
labels = drift_df["label"].values

print(f"Counting tokens using '{args.tokenizer_name}' tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
token_lengths = drift_df["text"].astype(str).apply(lambda t: len(tokenizer.encode(t))).values.reshape(-1, 1)

print(f"Loaded {len(labels)} claims\n")
print("Token length stats by label:")
length_df = pd.DataFrame({"label": labels, "token_length": token_lengths.flatten()})
print(length_df.groupby("label")["token_length"].agg(["mean", "std", "min", "max"]).round(2))
print()


def run_cv(X, y, feature_name, n_folds, seed):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    scores = cross_val_score(clf, X, y, cv=skf, scoring="roc_auc")
    print(f"[{feature_name}]")
    print(f"  per-fold AUROC: {np.round(scores, 3).tolist()}")
    print(f"  mean AUROC: {scores.mean():.3f}  +/- {scores.std():.3f}\n")
    return scores.mean()


print("=== Control: length alone ===")
auc_length = run_cv(token_lengths, labels, "token length (1 feature)", args.n_folds, args.seed)

print("=== Comparison: CLSD summary stats (from earlier) ===")
X_summary = drift_df[["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]].values
auc_clsd = run_cv(X_summary, labels, "CLSD summary stats (4 features)", args.n_folds, args.seed)

print("=== Control: CLSD summary stats + length combined ===")
X_combined = np.hstack([X_summary, token_lengths])
auc_combined = run_cv(X_combined, labels, "CLSD + length (5 features)", args.n_folds, args.seed)

print("=== Interpretation ===")
print(f"Length alone:        {auc_length:.3f}")
print(f"CLSD alone:          {auc_clsd:.3f}")
print(f"CLSD + length:       {auc_combined:.3f}")
print()
if auc_length >= auc_clsd - 0.03:
    print("VERDICT: length alone explains about as much as CLSD does.")
    print("This suggests CLSD's signal is likely a length/style confound, not real drift-based detection.")
elif auc_combined > max(auc_length, auc_clsd) + 0.03:
    print("VERDICT: combining CLSD + length beats either alone - CLSD may be adding real information on top of length.")
else:
    print("VERDICT: mixed - CLSD may add a little beyond length, but interpret cautiously given small sample size.")
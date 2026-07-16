"""
CLSD - Decisive check: is the signal just HaluEval's known length artifact?
---------------------------------------------------------------------------
The per-source breakdown showed HaluEval-QA's effect size is 5-20x larger
than any other source - suggesting the pooled AUROC may be driven almost
entirely by one dataset, which happens to be the exact dataset with a
previously-documented severe length artifact (right_answer ~2 words vs
hallucinated_answer ~11 words).

This script runs three focused tests:
  (a) CLSD AUROC using ONLY HaluEval-QA rows
  (b) CLSD AUROC using the OTHER THREE sources only (HaluEval excluded)
  (c) Token length alone AUROC, restricted to HaluEval-QA rows only

If (a) is high, (b) is near chance, and (c) is also high -> the whole
"signal" is very likely just HaluEval's known length artifact, not a real
universal drift-based hallucination detector.

USAGE:
    python check_halueval_specific.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv --tokenizer_name gpt2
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
parser.add_argument("--drift_dir", type=str, required=True)
parser.add_argument("--prepared_file", type=str, required=True)
parser.add_argument("--tokenizer_name", type=str, default="gpt2")
parser.add_argument("--n_folds", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

drift_df = pd.read_csv(f"{args.drift_dir}/drift_scores.csv")
source_df = pd.read_csv(args.prepared_file)[["text", "source"]]
merged = drift_df.merge(source_df, on="text", how="left")
print(f"Merged {len(merged)} rows, missing source: {merged['source'].isna().sum()}\n")

metrics = ["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]


def run_cv(X, y, name, n_folds, seed):
    if len(np.unique(y)) < 2 or len(y) < n_folds * 2:
        print(f"[{name}] skipped - not enough data/classes ({len(y)} rows)")
        return None
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    scores = cross_val_score(clf, X, y, cv=skf, scoring="roc_auc")
    print(f"[{name}]  per-fold: {np.round(scores, 3).tolist()}  mean: {scores.mean():.3f} +/- {scores.std():.3f}")
    return scores.mean()


print("=== (a) CLSD AUROC: HaluEval-QA ONLY ===")
halueval_rows = merged[merged["source"] == "halueval_qa"]
X_a = halueval_rows[metrics].values
y_a = halueval_rows["label"].values
auc_a = run_cv(X_a, y_a, "CLSD, HaluEval-QA only", args.n_folds, args.seed)

print("\n=== (b) CLSD AUROC: all OTHER sources (HaluEval excluded) ===")
other_rows = merged[merged["source"] != "halueval_qa"]
X_b = other_rows[metrics].values
y_b = other_rows["label"].values
auc_b = run_cv(X_b, y_b, "CLSD, excluding HaluEval-QA", args.n_folds, args.seed)

print("\n=== (c) Token length alone, HaluEval-QA ONLY ===")
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
halueval_rows = halueval_rows.copy()
halueval_rows["token_length"] = halueval_rows["text"].astype(str).apply(lambda t: len(tokenizer.encode(t)))
print("Token length by label (HaluEval-QA only):")
print(halueval_rows.groupby("label")["token_length"].agg(["mean", "std", "min", "max"]).round(2))
X_c = halueval_rows[["token_length"]].values
y_c = halueval_rows["label"].values
auc_c = run_cv(X_c, y_c, "length only, HaluEval-QA only", args.n_folds, args.seed)

print("\n=== Verdict ===")
print(f"(a) CLSD within HaluEval-QA:      {auc_a}")
print(f"(b) CLSD excluding HaluEval-QA:   {auc_b}")
print(f"(c) Length within HaluEval-QA:    {auc_c}")
print()
if auc_a is not None and auc_b is not None:
    if auc_a > 0.65 and auc_b < 0.58:
        print("The signal is concentrated in HaluEval-QA - NOT a general effect across datasets.")
        if auc_c is not None and auc_c > 0.65:
            print("AND length alone explains HaluEval-QA nearly as well as CLSD does.")
            print("-> Strong evidence the whole pooled result is HaluEval's known length artifact,")
            print("   not a real drift-based hallucination signal.")
        else:
            print("But length alone does NOT explain it as well - something else within HaluEval-QA")
            print("specifically may be driving this (worth deeper investigation, but still not a")
            print("general cross-dataset finding).")
    else:
        print("Signal appears more evenly distributed than suspected - re-examine per-source numbers.")
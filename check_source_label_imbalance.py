"""
CLSD - Check source/label imbalance (Simpson's paradox style confound)
---------------------------------------------------------------------------
The combined_small.csv file balances 0/1 labels GLOBALLY, but does NOT
guarantee each source contributes equally to each label. If, say, HADES
(which has a higher baseline drift regardless of label) happened to be
oversampled into the hallucinated group, and FactCHD (lower baseline drift)
oversampled into the grounded group, a classifier could learn "high drift
-> hallucinated" purely from this composition imbalance - NOT from any
real per-claim signal. This would explain: (a) a real pooled AUROC, and
(b) inconsistent/opposite signs per source at the same time.

USAGE:
    python check_source_label_imbalance.py --prepared_file data/prepared/combined_small.csv
---------------------------------------------------------------------------
"""

import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--prepared_file", type=str, default="data/prepared/combined_small.csv")
args = parser.parse_args()

df = pd.read_csv(args.prepared_file)

print(f"Loaded {len(df)} rows from {args.prepared_file}\n")

print("=== Source counts WITHIN each label ===")
counts = df.groupby(["label", "source"]).size().unstack(fill_value=0)
print(counts)
print()

print("=== Source proportions WITHIN each label (should be similar across label 0 vs 1 if unbiased) ===")
proportions = counts.div(counts.sum(axis=1), axis=0).round(3)
print(proportions)
print()

print("=== Difference in source proportion between label 1 and label 0 ===")
diff = (proportions.loc[1] - proportions.loc[0]).round(3)
print(diff)
print()

max_diff = diff.abs().max()
print(f"Largest imbalance: {max_diff:.3f}")
if max_diff > 0.10:
    print("WARNING: notable source/label imbalance detected (>10 percentage points).")
    print("This could be creating a spurious pooled signal via source composition,")
    print("rather than genuine within-source hallucination detection.")
else:
    print("Source composition looks reasonably balanced across labels.")
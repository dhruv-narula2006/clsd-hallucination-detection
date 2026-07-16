"""
CLSD - Week 2 diagnostic: does drift separation differ by dataset source?
---------------------------------------------------------------------------
Merges <drift_dir>/drift_scores.csv (which has drift scores but no source
column) back with <prepared_file> (which has the source column) by matching
on text, then shows group averages PER SOURCE.

USAGE:
    python analyze_by_source.py --drift_dir clsd_output
    python analyze_by_source.py --drift_dir clsd_output_roberta
    python analyze_by_source.py --drift_dir clsd_output_deberta
---------------------------------------------------------------------------
"""

import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--drift_dir", type=str, default="clsd_output",
                     help="Folder containing drift_scores.csv (matches --output_dir used in extract_clsd.py)")
parser.add_argument("--prepared_file", type=str, default="data/prepared/combined_small.csv",
                     help="The prepared CSV that has the 'source' column")
args = parser.parse_args()

print(f"Analyzing: {args.drift_dir}/drift_scores.csv\n")

drift_df = pd.read_csv(f"{args.drift_dir}/drift_scores.csv")
source_df = pd.read_csv(args.prepared_file)[["text", "source"]]

merged = drift_df.merge(source_df, on="text", how="left")

print(f"Merged {len(merged)} rows (should match your original claim count)")
print(f"Rows with missing source after merge: {merged['source'].isna().sum()}\n")

metrics = ["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]

print("=== Mean drift score by source AND label ===")
print(merged.groupby(["source", "label"])[metrics].mean().round(4))

print("\n=== Per-source separation (hallucinated mean - grounded mean) ===")
print("Positive clsd_var here means hallucinated claims drift MORE (matches our hypothesis)\n")
for src in merged["source"].dropna().unique():
    sub = merged[merged["source"] == src]
    grounded_mean = sub[sub["label"] == 0][metrics].mean()
    halluc_mean = sub[sub["label"] == 1][metrics].mean()
    diff = (halluc_mean - grounded_mean).round(4)
    print(f"{src}:")
    print(f"  {diff.to_dict()}")

out_path = f"{args.drift_dir}/drift_scores_with_source.csv"
merged.to_csv(out_path, index=False)
print(f"\nSaved merged file to {out_path}")
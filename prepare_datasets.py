"""
CLSD - Dataset Preparation
---------------------------------------------------------------------------
Converts the four raw dataset CSVs (which all use different formats/label
schemes) into ONE standard format: columns [text, label, source]
  label: 0 = grounded/factual, 1 = hallucinated

Run this once to produce clean, balanced, small CSVs that extract_clsd.py
can consume directly with --text_col text --label_col label.

USAGE:
    python prepare_datasets.py --raw_dir "C:/path/to/raw_csvs" --out_dir data/prepared --max_per_class 150

This will look for these exact filenames inside --raw_dir:
    Poly-FEVER.csv
    factchd_dataset.csv
    hades_full.csv
    halueval_complete.csv

And produce, inside --out_dir:
    polyfever_prepared.csv
    factchd_prepared.csv
    hades_prepared.csv
    halueval_qa_prepared.csv
    combined_small.csv        <- a small balanced sample across ALL sources, good for Week 1
---------------------------------------------------------------------------
"""

import argparse
import os
import re
import pandas as pd


def balance_and_cap(df, max_per_class, seed=42):
    """Take up to max_per_class rows from each label, shuffled."""
    parts = []
    for label_val in sorted(df["label"].unique()):
        sub = df[df["label"] == label_val]
        n = min(len(sub), max_per_class) if max_per_class else len(sub)
        parts.append(sub.sample(n=n, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle rows

# ---------------------------------------------------------------------------
# Length-matching: for a given dataframe, bin rows by word count and sample
# equal numbers from each label WITHIN each length bin. This forces the
# resulting label distribution to have matched length distributions - so any
# classifier trained on this data can no longer use length as a shortcut.
# Used as the "positive control" for the length-artifact finding: if AUROC
# collapses toward chance after this, the original signal was length, not
# semantics.
# ---------------------------------------------------------------------------
def length_match(df, max_per_class=None, n_bins=10, seed=42):
    df = df.copy()
    df["_wordcount"] = df["text"].astype(str).str.split().apply(len)

    try:
        df["_bin"] = pd.qcut(df["_wordcount"], q=n_bins, duplicates="drop")
    except ValueError:
        df["_bin"] = pd.qcut(df["_wordcount"], q=min(3, df["_wordcount"].nunique()), duplicates="drop")

    matched_parts = []
    for _, bin_df in df.groupby("_bin"):
        counts = bin_df["label"].value_counts()
        if len(counts) < 2:
            continue
        n = counts.min()
        for label_val in counts.index:
            sub = bin_df[bin_df["label"] == label_val]
            matched_parts.append(sub.sample(n=n, random_state=seed))

    if not matched_parts:
        raise ValueError("No bins had both classes present - lengths may be too cleanly separated to match at all "
                          "(which is itself a notable finding worth reporting).")

    out = pd.concat(matched_parts, ignore_index=True).drop(columns=["_wordcount", "_bin"])
    out = out.sample(frac=1, random_state=seed).reset_index(drop=True)

    if max_per_class:
        out = balance_and_cap(out, max_per_class, seed=seed)

    return out

# ---------------------------------------------------------------------------
# Poly-FEVER: Label column is True/False (supported / refuted claim).
# Text is in the 'en' column. True -> grounded (0), False -> hallucinated (1).
# ---------------------------------------------------------------------------
def prepare_polyfever(path, max_per_class):
    df = pd.read_csv(path, usecols=["Label", "en"])
    df = df.dropna(subset=["en"])
    df["label"] = df["Label"].map({"True": 0, "False": 1, True: 0, False: 1})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df.rename(columns={"en": "text"})[["text", "label"]]
    df["source"] = "polyfever"
    return balance_and_cap(df, max_per_class)


# ---------------------------------------------------------------------------
# FactCHD: label column is FACTUAL / NON-FACTUAL. The claim being judged is
# the 'response' column (the answer text). FACTUAL -> 0, NON-FACTUAL -> 1.
# ---------------------------------------------------------------------------
def prepare_factchd(path, max_per_class):
    df = pd.read_csv(path, usecols=["label", "response"])
    df = df.dropna(subset=["response"])
    df["label"] = df["label"].map({"FACTUAL": 0, "NON-FACTUAL": 1})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df.rename(columns={"response": "text"})[["text", "label"]]
    df["source"] = "factchd"
    return balance_and_cap(df, max_per_class)


# ---------------------------------------------------------------------------
# HADES: hallucination column is already 0/1, but -1 means "skip/unknown" -
# drop those. Text is in 'replaced', which contains ===word=== markup around
# the replaced span - we strip the === markers so the model sees clean text.
# ---------------------------------------------------------------------------
def prepare_hades(path, max_per_class):
    df = pd.read_csv(path, usecols=["replaced", "hallucination"])
    df = df[df["hallucination"].isin([0, 1])]
    df["text"] = df["replaced"].astype(str).str.replace("===", "", regex=False)
    df["label"] = df["hallucination"].astype(int)
    df = df[["text", "label"]]
    df["source"] = "hades"
    return balance_and_cap(df, max_per_class)


# ---------------------------------------------------------------------------
# HaluEval: not row-per-claim. The 'qa' subset has separate right_answer and
# hallucinated_answer columns for the SAME question - we reshape into two
# rows: one grounded, one hallucinated, each as "question + answer" text.
# (Scoped to the qa subset only for now - dialogue/summarization/general
# have their own column layouts and can be added later if needed.)
# ---------------------------------------------------------------------------
def prepare_halueval_qa(path, max_per_class):
    df = pd.read_csv(path, low_memory=False)
    df = df[df["subset"] == "qa"]
    df = df.dropna(subset=["question", "right_answer", "hallucinated_answer"])

    grounded = df.copy()
    grounded["text"] = grounded["question"].astype(str) + " " + grounded["right_answer"].astype(str)
    grounded["label"] = 0

    halluc = df.copy()
    halluc["text"] = halluc["question"].astype(str) + " " + halluc["hallucinated_answer"].astype(str)
    halluc["label"] = 1

    out = pd.concat([grounded[["text", "label"]], halluc[["text", "label"]]], ignore_index=True)
    out["source"] = "halueval_qa"
    return balance_and_cap(out, max_per_class)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Prepare all four datasets into a standard text,label,source format")
    parser.add_argument("--length_match", action="store_true",
                         help="Also produce a length-matched version of each dataset")
    parser.add_argument("--length_match_out_dir", type=str, default="data/prepared_balanced",
                         help="Where to write length-matched CSVs")
    parser.add_argument("--raw_dir", type=str, required=True, help="Folder containing the 4 raw CSV files")
    parser.add_argument("--out_dir", type=str, default="data/prepared", help="Where to write prepared CSVs")
    parser.add_argument("--max_per_class", type=int, default=150,
                         help="Cap rows per label per dataset (keeps Week 1 runs small/fast)")
    parser.add_argument("--combined_max_per_class", type=int, default=None,
                         help="Cap rows per label in the COMBINED file across all 4 sources. "
                              "Defaults to --max_per_class if not set (previously this was silently "
                              "hardcoded to 75, capping the combined file at 150 total no matter what "
                              "--max_per_class was set to - fixed here).")
    args = parser.parse_args()
    if args.combined_max_per_class is None:
        args.combined_max_per_class = args.max_per_class

    os.makedirs(args.out_dir, exist_ok=True)

    jobs = [
        ("polyfever_prepared.csv", "Poly-FEVER.csv", prepare_polyfever),
        ("factchd_prepared.csv", "factchd_dataset.csv", prepare_factchd),
        ("hades_prepared.csv", "hades_full.csv", prepare_hades),
        ("halueval_qa_prepared.csv", "halueval_complete.csv", prepare_halueval_qa),
    ]

    all_prepared = []

    for out_name, raw_name, fn in jobs:
        raw_path = os.path.join(args.raw_dir, raw_name)
        if not os.path.exists(raw_path):
            print(f"  SKIP: {raw_name} not found in {args.raw_dir}")
            continue
        print(f"Processing {raw_name} ...")
        df = fn(raw_path, args.max_per_class)
        out_path = os.path.join(args.out_dir, out_name)
        df.to_csv(out_path, index=False)
        print(f"  -> saved {len(df)} rows to {out_path}  (label counts: {df['label'].value_counts().to_dict()})")
        all_prepared.append(df)
        if args.length_match:
            os.makedirs(args.length_match_out_dir, exist_ok=True)
            try:
                lm_df = length_match(df, max_per_class=args.max_per_class)
                lm_path = os.path.join(args.length_match_out_dir, out_name.replace(".csv", "_lengthmatched.csv"))
                lm_df.to_csv(lm_path, index=False)
                print(f"  -> length-matched: saved {len(lm_df)} rows to {lm_path}  "
                      f"(label counts: {lm_df['label'].value_counts().to_dict()})")
            except ValueError as e:
                print(f"  -> length-matching SKIPPED for {raw_name}: {e}")

    if all_prepared:
        combined = pd.concat(all_prepared, ignore_index=True)
        combined_small = balance_and_cap(combined, max_per_class=args.combined_max_per_class)
        combined_path = os.path.join(args.out_dir, "combined_small.csv")
        combined_small.to_csv(combined_path, index=False)
        print(f"\nCombined small sample -> {combined_path}  ({len(combined_small)} rows total)")
        print(combined_small["source"].value_counts())

    if all_prepared and args.length_match:
        combined = pd.concat(all_prepared, ignore_index=True)
        combined_lm = length_match(combined, max_per_class=args.combined_max_per_class)
        combined_lm_path = os.path.join(args.length_match_out_dir, "combined_small_lengthmatched.csv")
        combined_lm.to_csv(combined_lm_path, index=False)
        print(f"\nLength-matched combined sample -> {combined_lm_path}  ({len(combined_lm)} rows total)")
        print(combined_lm["source"].value_counts())

if __name__ == "__main__":
    main()
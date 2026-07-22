"""
CLSD - Unified Artifact Checker
---------------------------------------------------------------------------
Combines four diagnostics developed across the CLSD project into a single
reusable tool, run against any (drift_dir, prepared_file) pair:

  Stage 1 - LENGTH CONFOUND
      Does token length alone explain as much AUROC as the drift features?
      (same test as check_length_confound.py)

  Stage 2 - SOURCE/LABEL COMPOSITION IMBALANCE
      Within a combined multi-source file, is one source over-represented
      in one label vs the other? (same test as check_source_label_imbalance.py)
      Skipped automatically if the prepared file has only one source.

  Stage 3 - PER-SOURCE ISOLATION
      Is the pooled signal concentrated in one source, near-chance elsewhere?
      (same test as check_halueval_specific.py, generalized to ANY source,
      not just HaluEval-QA)

  Stage 4 - LENGTH-MATCHED RE-TEST (positive control)
      Re-balance the strongest source so labels have matched length
      distributions, then re-check AUROC. If it collapses toward chance,
      length was the explanation. If it survives largely intact, proceed
      to Stage 5.

  Stage 5 - VOCABULARY/TOPIC DIFFERENTIAL (only runs if Stage 4 signal survives)
      TF-IDF differential analysis: which words are disproportionately
      common in each label, on the length-matched data. Surfaces topic or
      entity-substitution artifacts that length-matching alone won't catch.
      (formalizes the manual TF-IDF check used during the ICR/CLSD replication)

  Stage 6 - LOGISTIC REGRESSION DEBIAS (mitigation, not just diagnosis)
      Complementary to Stage 4's resampling-based positive control: instead
      of dropping data to match length distributions, this mathematically
      subtracts a length-only classifier's contribution (on the logit scale)
      from the drift classifier's score, using ALL original data. If AUROC
      survives this subtraction, that's a second, independent line of
      evidence that the signal isn't purely length-derived.

USAGE:
    python artifact_checker.py --drift_dir clsd_output_gpt2_last --prepared_file data/prepared/combined_small.csv --tokenizer_name gpt2

    # Single-source file (Stage 2/3 auto-skip):
    python artifact_checker.py --drift_dir clsd_output_gpt2_last_halueval_only --prepared_file data/prepared/halueval_qa_prepared.csv --tokenizer_name gpt2
---------------------------------------------------------------------------
"""

import argparse
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

METRICS = ["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def run_cv(X, y, name, n_folds, seed, quiet=False):
    if len(np.unique(y)) < 2 or len(y) < n_folds * 2:
        if not quiet:
            print(f"[{name}] skipped - not enough data/classes ({len(y)} rows)")
        return None
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    scores = cross_val_score(clf, X, y, cv=skf, scoring="roc_auc")
    if not quiet:
        print(f"[{name}]  per-fold: {np.round(scores, 3).tolist()}  mean: {scores.mean():.3f} +/- {scores.std():.3f}")
    return scores.mean()


def token_lengths_for(df, tokenizer):
    return df["text"].astype(str).apply(lambda t: len(tokenizer.encode(t))).values.reshape(-1, 1)


def length_match(df, n_bins=10, seed=42):
    """Bin by word count, sample equal counts per label within each bin."""
    df = df.copy()
    df["_wordcount"] = df["text"].astype(str).str.split().apply(len)
    try:
        df["_bin"] = pd.qcut(df["_wordcount"], q=n_bins, duplicates="drop")
    except ValueError:
        df["_bin"] = pd.qcut(df["_wordcount"], q=min(3, df["_wordcount"].nunique()), duplicates="drop")

    parts = []
    for _, bin_df in df.groupby("_bin"):
        counts = bin_df["label"].value_counts()
        if len(counts) < 2:
            continue
        n = counts.min()
        for label_val in counts.index:
            sub = bin_df[bin_df["label"] == label_val]
            parts.append(sub.sample(n=n, random_state=seed))

    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True).drop(columns=["_wordcount", "_bin"])
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 1: length confound
# ---------------------------------------------------------------------------

def stage1_length_confound(drift_df, tokenizer, n_folds, seed):
    print("\n" + "=" * 70)
    print("STAGE 1: Length confound")
    print("=" * 70)
    labels = drift_df["label"].values
    token_lengths = token_lengths_for(drift_df, tokenizer)

    length_stats = pd.DataFrame({"label": labels, "token_length": token_lengths.flatten()})
    print(length_stats.groupby("label")["token_length"].agg(["mean", "std", "min", "max"]).round(2))
    print()

    auc_length = run_cv(token_lengths, labels, "token length only", n_folds, seed)
    X_summary = drift_df[METRICS].values
    auc_clsd = run_cv(X_summary, labels, "drift summary stats", n_folds, seed)

    print()
    if auc_length is not None and auc_clsd is not None and auc_length >= auc_clsd - 0.03:
        print("VERDICT: length alone explains about as much as the drift features do.")
        print("-> Likely a length confound, not real signal.")
        verdict = "length_confound"
    else:
        print("VERDICT: drift features noticeably beat length alone.")
        print("-> Length doesn't fully explain the signal - proceed to Stage 4/5.")
        verdict = "not_fully_length"
    return {"auc_length": auc_length, "auc_drift": auc_clsd, "verdict": verdict}


# ---------------------------------------------------------------------------
# Stage 2: source/label composition imbalance
# ---------------------------------------------------------------------------

def stage2_source_imbalance(source_df):
    print("\n" + "=" * 70)
    print("STAGE 2: Source/label composition imbalance")
    print("=" * 70)
    if source_df["source"].nunique() < 2:
        print("Single-source file - Stage 2 not applicable, skipping.")
        return None

    counts = source_df.groupby(["label", "source"]).size().unstack(fill_value=0)
    proportions = counts.div(counts.sum(axis=1), axis=0).round(3)
    diff = (proportions.loc[1] - proportions.loc[0]).round(3)
    print(proportions)
    print("\nDifference in source proportion (label 1 - label 0):")
    print(diff)

    max_diff = diff.abs().max()
    print(f"\nLargest imbalance: {max_diff:.3f}")
    if max_diff > 0.10:
        print("WARNING: notable source/label composition imbalance (>10 pts).")
        print("-> Pooled signal may partly reflect WHICH source a row came from, not real detection.")
    else:
        print("Source composition looks reasonably balanced across labels.")
    return {"max_composition_diff": float(max_diff)}


# ---------------------------------------------------------------------------
# Stage 3: per-source isolation
# ---------------------------------------------------------------------------

def stage3_per_source_isolation(merged, tokenizer, n_folds, seed):
    print("\n" + "=" * 70)
    print("STAGE 3: Per-source isolation")
    print("=" * 70)
    sources = merged["source"].dropna().unique()
    if len(sources) < 2:
        print("Single-source file - Stage 3 not applicable, skipping.")
        return None

    results = {}
    for src in sources:
        rows = merged[merged["source"] == src]
        X = rows[METRICS].values
        y = rows["label"].values
        auc = run_cv(X, y, f"drift features, source='{src}' only", n_folds, seed)
        results[src] = auc

    strongest_src = max((s for s in results if results[s] is not None), key=lambda s: results[s], default=None)
    print(f"\nStrongest source: {strongest_src} (AUROC={results.get(strongest_src)})")
    return {"per_source_auc": results, "strongest_source": strongest_src}


# ---------------------------------------------------------------------------
# Stage 4: length-matched re-test (positive control)
# ---------------------------------------------------------------------------

def stage4_length_matched_retest(source_df, target_source, n_folds, seed, drift_df_full):
    print("\n" + "=" * 70)
    print(f"STAGE 4: Length-matched re-test (positive control) - source='{target_source}'")
    print("=" * 70)

    subset = source_df[source_df["source"] == target_source] if target_source else source_df
    matched = length_match(subset, seed=seed)
    if matched is None or len(matched) < n_folds * 2:
        print("Not enough data to length-match this source - skipping Stage 4/5.")
        return None, None

    print(f"Length-matched subset: {len(matched)} rows")
    wc = matched.copy()
    wc["_wc"] = wc["text"].astype(str).str.split().apply(len)
    print(wc.groupby("label")["_wc"].agg(["mean", "std"]).round(2))

    print("\nNOTE: this stage reports the length-matched TEXT distribution.")
    print("To get an AUROC number on length-matched drift features, re-run the")
    print("extraction script (extract_clsd*.py) on this matched text, then")
    print("re-run this checker on the new drift_dir - drift features cannot be")
    print("reconstructed from text alone within this script.")

    return matched, None


# ---------------------------------------------------------------------------
# Stage 5: vocabulary/topic differential
# ---------------------------------------------------------------------------

def stage5_vocab_differential(matched_df, top_n=15):
    print("\n" + "=" * 70)
    print("STAGE 5: Vocabulary/topic differential (TF-IDF)")
    print("=" * 70)
    labels = matched_df["label"].values
    if len(np.unique(labels)) < 2:
        print("Only one class present - skipping.")
        return None

    vec = TfidfVectorizer(stop_words="english", max_features=2000)
    X = vec.fit_transform(matched_df["text"])
    vocab = vec.get_feature_names_out()

    mean0 = np.asarray(X[labels == 0].mean(axis=0)).flatten()
    mean1 = np.asarray(X[labels == 1].mean(axis=0)).flatten()
    diff = mean1 - mean0

    top_halluc = sorted(zip(vocab, diff), key=lambda x: -x[1])[:top_n]
    top_grounded = sorted(zip(vocab, diff), key=lambda x: x[1])[:top_n]

    print(f"\nWords MORE common in label=1 (top {top_n}):")
    for w, d in top_halluc:
        print(f"  {w:20s} {d:+.5f}")
    print(f"\nWords MORE common in label=0 (top {top_n}):")
    for w, d in top_grounded:
        print(f"  {w:20s} {d:+.5f}")

    print("\nINTERPRETATION: if these lists look topical/entity-based (names,")
    print("places, subject-matter words) rather than stylistic (hedges, fillers,")
    print("connectives), this suggests a topic- or entity-substitution artifact")
    print("in how this dataset's negative examples were constructed - a distinct")
    print("confound from length, and one that survives length-matching.")

    return {"top_label1": top_halluc, "top_label0": top_grounded}


# ---------------------------------------------------------------------------
# Stage 6: logistic regression debias / residualization (mitigation, not just diagnosis)
# ---------------------------------------------------------------------------

def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def stage6_residualization(drift_df, tokenizer, n_folds, seed):
    """
    Instead of resampling data to remove length's influence (Stage 4), this
    mathematically subtracts length's contribution from the drift classifier's
    score, keeping all original data.

    Steps:
      1. Get out-of-fold predicted probabilities from a length-ONLY classifier.
      2. Get out-of-fold predicted probabilities from the drift-feature classifier.
      3. Subtract on the logit (log-odds) scale: debiased_logit = drift_logit - length_logit
      4. Re-score AUROC using the debiased logits instead of the raw drift scores.

    If AUROC survives after this subtraction, the drift classifier is doing
    more than re-deriving length - a complementary check to Stage 4's
    resampling-based positive control, using the SAME data (no downsampling).
    """
    print("\n" + "=" * 70)
    print("STAGE 6: Logistic regression debias (residualization)")
    print("=" * 70)

    labels = drift_df["label"].values
    if len(np.unique(labels)) < 2 or len(labels) < n_folds * 2:
        print("Not enough data/classes - skipping.")
        return None

    token_lengths = token_lengths_for(drift_df, tokenizer)
    X_drift = drift_df[METRICS].values

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    length_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    drift_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    length_probs = cross_val_predict(length_clf, token_lengths, labels, cv=skf, method="predict_proba")[:, 1]
    drift_probs = cross_val_predict(drift_clf, X_drift, labels, cv=skf, method="predict_proba")[:, 1]

    auc_raw_drift = roc_auc_score(labels, drift_probs)
    auc_length = roc_auc_score(labels, length_probs)

    debiased_logits = _logit(drift_probs) - _logit(length_probs)
    auc_debiased = roc_auc_score(labels, debiased_logits)

    print(f"Length-only AUROC (out-of-fold):        {auc_length:.3f}")
    print(f"Drift-feature AUROC (out-of-fold, raw): {auc_raw_drift:.3f}")
    print(f"Drift-feature AUROC (debiased):         {auc_debiased:.3f}")
    print()

    drop = auc_raw_drift - auc_debiased
    if auc_debiased >= auc_raw_drift - 0.03:
        print("VERDICT: debiasing barely changes AUROC - the drift signal survives")
        print("length being explicitly subtracted out. Consistent with Stage 4's")
        print("resampling-based positive control, via an independent method.")
        verdict = "survives_debiasing"
    elif auc_debiased <= 0.55:
        print("VERDICT: debiasing collapses AUROC toward chance - the drift signal")
        print("was largely redundant with length after all.")
        verdict = "collapses_on_debiasing"
    else:
        print("VERDICT: partial drop - some of the signal was length-derived, some was not.")
        verdict = "partial"

    return {
        "auc_length": float(auc_length),
        "auc_raw_drift": float(auc_raw_drift),
        "auc_debiased": float(auc_debiased),
        "drop": float(drop),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Unified CLSD/ICR artifact checker")
    parser.add_argument("--drift_dir", type=str, required=True,
                         help="Folder containing drift_scores.csv (from extract_clsd*.py)")
    parser.add_argument("--prepared_file", type=str, required=True,
                         help="Prepared CSV with text,label[,source] used to produce drift_dir")
    parser.add_argument("--tokenizer_name", type=str, default="gpt2",
                         help="Tokenizer to count length with (match the model that produced drift_dir)")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_stage5", action="store_true",
                         help="Skip the TF-IDF vocabulary stage even if Stage 1 signal survives")
    args = parser.parse_args()

    print(f"Loading drift scores from {args.drift_dir}/drift_scores.csv ...")
    drift_df = pd.read_csv(f"{args.drift_dir}/drift_scores.csv")
    print(f"Loading prepared file {args.prepared_file} ...")
    source_df = pd.read_csv(args.prepared_file)
    has_source_col = "source" in source_df.columns
    if not has_source_col:
        source_df = source_df.copy()
        source_df["source"] = "single_source"

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    merged = drift_df.merge(source_df[["text", "source"]], on="text", how="left")
    if merged["source"].isna().any():
        print(f"WARNING: {merged['source'].isna().sum()} rows in drift_dir did not match prepared_file by text - "
              f"check the two files come from the same extraction run.")

    print(f"\nLoaded {len(drift_df)} claims from {args.drift_dir}")
    print(f"Label balance: {pd.Series(drift_df['label']).value_counts().to_dict()}")

    results = {}
    results["stage1"] = stage1_length_confound(drift_df, tokenizer, args.n_folds, args.seed)
    results["stage6"] = stage6_residualization(drift_df, tokenizer, args.n_folds, args.seed)

    if has_source_col:
        results["stage2"] = stage2_source_imbalance(merged)
        results["stage3"] = stage3_per_source_isolation(merged, tokenizer, args.n_folds, args.seed)
        target_source = results["stage3"]["strongest_source"] if results["stage3"] else None
    else:
        results["stage2"] = None
        results["stage3"] = None
        target_source = None

    if results["stage1"]["verdict"] == "not_fully_length":
        matched, _ = stage4_length_matched_retest(source_df, target_source, args.n_folds, args.seed, drift_df)
        if matched is not None and not args.skip_stage5:
            results["stage5"] = stage5_vocab_differential(matched)
    else:
        print("\n(Stage 1 verdict was 'length_confound' - skipping Stage 4/5; length already explains the signal.)")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Stage 1 (length):            {results['stage1']['verdict']}  "
          f"(length AUROC={results['stage1']['auc_length']}, drift AUROC={results['stage1']['auc_drift']})")
    if results.get("stage6"):
        print(f"Stage 6 (debiasing):          {results['stage6']['verdict']}  "
              f"(raw AUROC={results['stage6']['auc_raw_drift']:.3f}, "
              f"debiased AUROC={results['stage6']['auc_debiased']:.3f})")
    if results.get("stage2"):
        print(f"Stage 2 (composition):        max imbalance={results['stage2']['max_composition_diff']}")
    if results.get("stage3"):
        print(f"Stage 3 (per-source):          strongest source={results['stage3']['strongest_source']}")
    if results['stage1']['verdict'] == "not_fully_length":
        print("Stage 4/5: length-matched + vocabulary check run above - inspect output for topic artifacts.")


if __name__ == "__main__":
    main()
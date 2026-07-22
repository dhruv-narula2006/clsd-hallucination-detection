"""
CLSD - Gradio UI for artifact_checker.py
---------------------------------------------------------------------------
Interactive wrapper around artifact_checker.py's diagnostic stages. Lets you
pick a drift_dir + prepared_file from dropdowns (auto-scanned from the
project folder), click Run, and see the length-confound, source-imbalance,
per-source, length-matching, and TF-IDF results rendered as charts/tables
instead of scrolling terminal output. Built for live demo use - the same
underlying functions as artifact_checker.py, just with a UI on top.

SETUP:
    pip install gradio matplotlib

USAGE:
    python gradio_app.py
    (then open the local URL it prints, usually http://127.0.0.1:7860)
---------------------------------------------------------------------------
"""

import glob
import os

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer

from artifact_checker import (
    METRICS,
    stage1_length_confound,
    stage2_source_imbalance,
    stage3_per_source_isolation,
    stage4_length_matched_retest,
    stage5_vocab_differential,
    stage6_residualization,
)

_tokenizer_cache = {}


def get_tokenizer(name):
    if name not in _tokenizer_cache:
        _tokenizer_cache[name] = AutoTokenizer.from_pretrained(name)
    return _tokenizer_cache[name]


def scan_drift_dirs():
    dirs = sorted(d for d in glob.glob("clsd_output*") if os.path.isdir(d)
                  and os.path.exists(os.path.join(d, "drift_scores.csv")))
    return dirs


def scan_prepared_files():
    files = sorted(glob.glob("data/prepared*/*.csv"))
    return files


def refresh_dropdowns():
    return gr.update(choices=scan_drift_dirs()), gr.update(choices=scan_prepared_files())


def bar_chart(labels, before, after=None, title="", ylabel="AUROC"):
    fig, ax = plt.subplots(figsize=(7, max(2.2, 0.5 * len(labels))))
    y = range(len(labels))
    if after is not None:
        h = 0.35
        ax.barh([i + h / 2 for i in y], before, height=h, label="Before", color="#5b9bd5")
        ax.barh([i - h / 2 for i in y], after, height=h, label="After", color="#e8b34f")
        ax.legend(loc="lower right", fontsize=9)
    else:
        ax.barh(list(y), before, color="#5b9bd5")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel(ylabel)
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def run_diagnostics(drift_dir, prepared_file, tokenizer_name, n_folds, seed, skip_stage5, progress=gr.Progress()):
    if not drift_dir or not prepared_file:
        return ("Pick a drift_dir and prepared_file first.", None, None, None, None, None, None, None, None, "")

    progress(0.05, desc="Loading data...")
    drift_df = pd.read_csv(os.path.join(drift_dir, "drift_scores.csv"))
    source_df = pd.read_csv(prepared_file)
    has_source_col = "source" in source_df.columns
    if not has_source_col:
        source_df = source_df.copy()
        source_df["source"] = "single_source"

    progress(0.15, desc="Loading tokenizer...")
    tokenizer = get_tokenizer(tokenizer_name)

    merged = drift_df.merge(source_df[["text", "source"]], on="text", how="left")
    header = (f"Loaded {len(drift_df)} claims from {drift_dir}\n"
              f"Label balance: {pd.Series(drift_df['label']).value_counts().to_dict()}")
    if merged["source"].isna().any():
        header += f"\nWARNING: {merged['source'].isna().sum()} rows did not match prepared_file by text."

    progress(0.3, desc="Stage 1: length confound...")
    s1 = stage1_length_confound(drift_df, tokenizer, int(n_folds), int(seed))
    fig1 = bar_chart(
        ["Length only", "Drift features"],
        [s1["auc_length"] or 0, s1["auc_drift"] or 0],
        title="Stage 1 — Length vs. Drift-Feature AUROC",
    )
    s1_text = (f"Verdict: {s1['verdict']}\n"
               f"Length-only AUROC: {s1['auc_length']:.3f}\n"
               f"Drift-feature AUROC: {s1['auc_drift']:.3f}")

    progress(0.4, desc="Stage 6: debiasing...")
    s6 = stage6_residualization(drift_df, tokenizer, int(n_folds), int(seed))
    fig6 = None
    s6_text = "N/A — not enough data"
    if s6:
        fig6 = bar_chart(
            ["Length only", "Drift (raw)", "Drift (debiased)"],
            [s6["auc_length"], s6["auc_raw_drift"], s6["auc_debiased"]],
            title="Stage 6 — Effect of Subtracting Length (Logit Scale)",
        )
        s6_text = (f"Verdict: {s6['verdict']}\n"
                   f"Length-only AUROC: {s6['auc_length']:.3f}\n"
                   f"Drift AUROC (raw): {s6['auc_raw_drift']:.3f}\n"
                   f"Drift AUROC (debiased): {s6['auc_debiased']:.3f}")

    fig2 = None
    s2_text = "N/A — single-source file"
    fig3 = None
    s3_text = "N/A — single-source file"
    target_source = None

    if has_source_col:
        progress(0.5, desc="Stage 2: source imbalance...")
        s2 = stage2_source_imbalance(merged)
        if s2:
            s2_text = f"Largest source/label composition imbalance: {s2['max_composition_diff']:.3f}"
            if s2["max_composition_diff"] > 0.10:
                s2_text += "\nWARNING: notable imbalance (>0.10) — pooled signal may partly reflect source composition."

        progress(0.65, desc="Stage 3: per-source isolation...")
        s3 = stage3_per_source_isolation(merged, tokenizer, int(n_folds), int(seed))
        if s3:
            srcs = list(s3["per_source_auc"].keys())
            vals = [s3["per_source_auc"][s] or 0 for s in srcs]
            fig3 = bar_chart(srcs, vals, title="Stage 3 — AUROC per source")
            s3_text = f"Strongest source: {s3['strongest_source']} (AUROC={s3['per_source_auc'].get(s3['strongest_source'])})"
            target_source = s3["strongest_source"]

    s5_html = ""
    s4_text = ""
    if s1["verdict"] == "not_fully_length":
        progress(0.8, desc="Stage 4: length-matched re-test...")
        matched, _ = stage4_length_matched_retest(source_df, target_source, int(n_folds), int(seed), drift_df)
        if matched is not None:
            wc = matched.copy()
            wc["_wc"] = wc["text"].astype(str).str.split().apply(len)
            stats = wc.groupby("label")["_wc"].agg(["mean", "std"]).round(2)
            s4_text = ("Length-matched subset word-count stats (should be near-identical across labels):\n"
                       + stats.to_string())

            if not skip_stage5:
                progress(0.9, desc="Stage 5: vocabulary differential...")
                s5 = stage5_vocab_differential(matched)
                if s5:
                    rows_h = "".join(f"<tr><td>{w}</td><td style='text-align:right'>{d:+.5f}</td></tr>"
                                      for w, d in s5["top_label1"])
                    rows_g = "".join(f"<tr><td>{w}</td><td style='text-align:right'>{d:+.5f}</td></tr>"
                                      for w, d in s5["top_label0"])
                    s5_html = f"""
                    <div style="display:flex; gap:24px; font-family:monospace; font-size:13px;">
                      <div style="flex:1;">
                        <b style="color:#d9737a;">More common in label=1 (hallucinated)</b>
                        <table style="width:100%;">{rows_h}</table>
                      </div>
                      <div style="flex:1;">
                        <b style="color:#5b9bd5;">More common in label=0 (grounded)</b>
                        <table style="width:100%;">{rows_g}</table>
                      </div>
                    </div>
                    """
    else:
        s4_text = "Skipped — Stage 1 verdict was 'length_confound', length already explains the signal."

    progress(1.0, desc="Done")
    return header, fig1, s1_text, fig6, s6_text, s2_text, fig3, s3_text, s4_text, s5_html


with gr.Blocks(title="CLSD Artifact Checker") as demo:
    gr.Markdown("# CLSD Artifact Checker\nRun the full length / composition / topic diagnostic pipeline on any drift extraction.")

    with gr.Row():
        drift_dir = gr.Dropdown(label="drift_dir", choices=scan_drift_dirs(), scale=2)
        prepared_file = gr.Dropdown(label="prepared_file", choices=scan_prepared_files(), scale=2)
        refresh_btn = gr.Button("↻ Refresh", scale=1)

    with gr.Row():
        tokenizer_name = gr.Textbox(label="tokenizer_name", value="gpt2", scale=1)
        n_folds = gr.Number(label="n_folds", value=5, precision=0, scale=1)
        seed = gr.Number(label="seed", value=42, precision=0, scale=1)
        skip_stage5 = gr.Checkbox(label="Skip Stage 5 (TF-IDF)", value=False, scale=1)

    run_btn = gr.Button("Run Diagnostics", variant="primary")

    header_out = gr.Textbox(label="Summary", interactive=False)

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Stage 1 — Length Confound")
            fig1_out = gr.Plot()
            s1_out = gr.Textbox(label="Verdict", interactive=False)
        with gr.Column():
            gr.Markdown("### Stage 6 — Debiasing (Residualization)")
            fig6_out = gr.Plot()
            s6_out = gr.Textbox(label="Verdict", interactive=False)

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Stage 3 — Per-Source Isolation")
            fig3_out = gr.Plot()
            s3_out = gr.Textbox(label="Strongest source", interactive=False)
        with gr.Column():
            gr.Markdown("*(reserved)*")

    s2_out = gr.Textbox(label="Stage 2 — Source/Label Composition", interactive=False)
    s4_out = gr.Textbox(label="Stage 4 — Length-Matched Re-test", interactive=False)
    gr.Markdown("### Stage 5 — Vocabulary/Topic Differential")
    s5_out = gr.HTML()

    refresh_btn.click(refresh_dropdowns, outputs=[drift_dir, prepared_file])
    run_btn.click(
        run_diagnostics,
        inputs=[drift_dir, prepared_file, tokenizer_name, n_folds, seed, skip_stage5],
        outputs=[header_out, fig1_out, s1_out, fig6_out, s6_out, s2_out, fig3_out, s3_out, s4_out, s5_out],
    )

if __name__ == "__main__":
    demo.launch()
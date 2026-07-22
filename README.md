# CLSD: Cross-Layer Semantic Drift for Hallucination Detection

An empirical investigation into whether a language model's internal, layer-by-layer
representation of a claim can distinguish hallucinated text from grounded text.

## Core Hypothesis

Most hallucination detectors score a claim using a single frozen embedding (e.g. a
final-layer `[CLS]` token) fed into a classifier. This project asks a different
question: instead of one snapshot, does tracking how a claim's representation
*changes across every transformer layer* ("drift") carry information about whether
the claim is true or fabricated? The intuition: a model retrieving a genuine belief
might settle into a stable representation as it processes deeper layers, while a
model confabulating might show a more erratic trajectory.

## Key Findings

This was tested across **three architecturally distinct model families**, with
consistent, cross-validated methodology at every step.

| Model family | Pooling | Result |
|---|---|---|
| BERT / RoBERTa / DeBERTa (bidirectional encoders) | `[CLS]`, mean | **No signal** — AUROC 0.33–0.59 (chance) across all 6 conditions |
| GPT-2 (decoder-only, autoregressive) | last-token | **Signal appears** — AUROC 0.682 ± 0.041 (n=600, 5-fold CV) |
| GPT-2 | mean | No signal — AUROC ~0.45–0.59 |
| Flan-T5 (encoder-decoder, cross-attention) | last-token | **Signal replicates** — AUROC 0.622 ± 0.036 (n=600, 5-fold CV) |
| Flan-T5 | mean | No signal — AUROC ~0.54–0.55 |

**However — the aggregate signal is not general.** Decomposed by dataset source, it
is concentrated almost entirely in one benchmark:

| Test | GPT-2 | Flan-T5 |
|---|---|---|
| AUROC, HaluEval-QA only | 0.953 | 0.958 |
| AUROC, excluding HaluEval-QA | 0.538 (chance) | 0.507 (chance) |
| AUROC, token length alone within HaluEval-QA | 0.716 | 0.716 |

**Conclusion:** Cross-layer drift is not a general-purpose hallucination signal.
It shows a real, reproducible effect only on autoregressive models (decoder-only or
encoder-decoder with cross-attention), and that effect is substantially explained
by a pre-existing, independently documented **length artifact in HaluEval-QA**
(hallucinated answers average ~30–40% more tokens than grounded ones), rather than
a universal semantic property of hallucination. This was confirmed via two
independent confound checks (pooled length-alone test, source/label balance check)
and a full layer-by-layer ablation showing the HaluEval effect is visible even at
the pre-transformer input embedding layer.

See [`docs/CLSD_Findings_Report_(15-7-26).docx`](docs/CLSD_Findings_Report_(15-7-26).docx) for the full
experimental report with all tables and formulas.

### Follow-up: length-matched positive control (two-artifact finding)

The findings above establish that a length-only classifier can *match* the drift-based
signal — but that alone doesn't prove length is the *entire* explanation. A positive
control was run: HaluEval-QA was resampled so both classes have matched word-count
distributions (mean ~24.4 words, near-identical std, for both labels), then the full
extraction + classification pipeline was rerun on this length-matched data.

| Test | GPT-2 (last, full vector) | Flan-T5 (last, full vector) |
|---|---|---|
| AUROC, HaluEval-QA (original) | 0.978 | 0.976 |
| AUROC, HaluEval-QA (length-matched) | 0.952 | 0.982 |

**The signal barely moved.** If length were the whole story, matching the length
distributions should have driven AUROC toward chance (~0.5) — it didn't. A follow-up
TF-IDF differential analysis on the length-matched data surfaced a **second,
independent artifact**: hallucinated and grounded answers in HaluEval-QA cluster
around systematically different topics/entities (e.g. *stephen, drafted, actress,
comedian* vs. *new, city, county, football, coach*), consistent with how the
dataset's incorrect answers were likely constructed (cross-question entity
substitution rather than genuine model failure).

This same pattern was also checked on the full 5-architecture, multi-source
`combined_small.csv` file — there, no architecture ever exceeded ~0.69 AUROC even
*before* length-matching, and values shifted inconsistently afterward, consistent
with noise around chance rather than a suppressed effect. The strong, length-matching-
resistant signal is specific to HaluEval-QA.

See [`docs/length_matching_results.md`](docs/length_matching_results.md) for the full
before/after table across all 5 architectures, and
[`results_dashboard.html`](results_dashboard.html) for a visual summary (open directly
in a browser, no server required).

### Second confirmation: logistic regression debiasing (no data thrown away)

The length-matched positive control above works by *resampling* — deliberately
discarding rows so both classes have matched lengths. That's strong evidence, but it's
still worth confirming with a method that doesn't throw any data away. A second,
independent check — **residualization** — was added: fit a length-only classifier,
subtract its predicted contribution (on the log-odds scale) from the drift classifier's
score, and re-measure AUROC using every original example.

| Test | GPT-2 (last, HaluEval-QA) |
|---|---|
| AUROC, length-only | 0.733 |
| AUROC, drift features (raw) | 0.956 |
| AUROC, drift features (debiased — length's contribution subtracted out) | 0.930 |

The debiased AUROC barely drops from the raw score, agreeing with the resampling-based
result above via a completely independent statistical method. Three separate checks —
(1) drift beats a length-only baseline outright, (2) the signal survives resampling to
match lengths, (3) the signal survives having length's contribution mathematically
subtracted out — now converge on the same conclusion: **length is not the (whole)
explanation for HaluEval-QA's strong signal.** The topic/entity artifact from the
TF-IDF analysis remains the leading candidate for what the surviving signal reflects.

### Cross-paper validation: the same failure mode in an independent method

The length-artifact diagnostic developed here was generalized into a reusable tool
(see below) and applied to a completely separate, more recent published method — the
[ICR Probe](https://arxiv.org/abs/2507.16488) (Zhang et al., 2025) — replicated locally
on Qwen2.5-0.5B. The result: ICR Probe's one strong result (HaluEval-QA, AUROC 0.952,
8-seed mean gap vs. length-only of only +0.0097) is statistically indistinguishable
from a length-only baseline, while its results on three datasets without HaluEval's
length imbalance (SQuAD, HotpotQA, TriviaQA) hover near chance for both methods — the
same failure mode found in CLSD, independently confirmed on an unrelated architecture
and paper. See [`docs/icr_bridge_narrative.md`](docs/icr_bridge_narrative.md) for the
full writeup, including bugs found in the original paper's public repo along the way.

## Repository Structure

```
CLSD_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── prepare_datasets.py          # standardizes 4 raw datasets into text/label/source CSVs
│                                 # (--length_match flag produces a length-matched positive-control variant)
├── extract_clsd.py              # layer-wise extraction for encoder models (BERT/RoBERTa/DeBERTa)
├── extract_clsd_generative.py   # layer-wise extraction for decoder-only models (GPT-2)
├── extract_clsd_t5.py           # layer-wise extraction for encoder-decoder models (Flan-T5)
├── cross_validate_drift.py      # 5-fold CV AUROC test (primary evaluation)
├── train_classifier_on_drift.py # single-split classifier test
├── analyze_by_source.py         # per-dataset breakdown of drift separation
├── check_length_confound.py     # tests whether token length alone explains the signal
├── check_source_label_imbalance.py  # tests for sampling bias between labels
├── check_halueval_specific.py   # decisive test isolating the HaluEval-QA effect
├── layer_ablation.py            # per-layer / per-transition signal localization
├── artifact_checker.py          # unified diagnostic tool: combines length, composition,
│                                 # per-source, length-matching, TF-IDF topic, and
│                                 # logistic-regression debiasing checks into one
│                                 # reusable CLI, runnable on any drift/prepared pair
├── gradio_app.py                # interactive UI wrapping artifact_checker.py for live demos
├── results_dashboard.html       # static visual summary of all key results (open in browser)
└── docs/
    ├── CLSD_Findings_Report_(15-7-26).docx
    ├── length_matching_results.md   # before/after AUROC table, all 5 architectures
    └── icr_bridge_narrative.md      # cross-paper validation on ICR Probe + viva Q&A prep
```

> **Note on data:** the four raw datasets (Poly-FEVER, FactCHD, HADES, HaluEval) are
> not included in this repository due to size and licensing — see `.gitignore`.
> `prepare_datasets.py` expects them locally; see Setup below.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

For the interactive diagnostic UI (optional):
```bash
pip install gradio matplotlib
```

## Reproducing the Results

```bash
# 1. Standardize raw datasets into a common format
python prepare_datasets.py --raw_dir <path_to_raw_csvs> --out_dir data/prepared_600 --max_per_class 300 --combined_max_per_class 300

# 1b. (Optional) also produce a length-matched positive-control variant
python prepare_datasets.py --raw_dir <path_to_raw_csvs> --out_dir data/prepared --length_match

# 2. Extract layer-wise embeddings (choose one model family)
python extract_clsd_generative.py --input data/prepared_600/combined_small.csv --text_col text --label_col label --max_samples 600 --model_name gpt2 --pooling last --output_dir clsd_output_gpt2_last_600

# 3. Evaluate with cross-validation
python cross_validate_drift.py --drift_dir clsd_output_gpt2_last_600

# 4. Break down by dataset source
python analyze_by_source.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv

# 5. Run the decisive confound check
python check_halueval_specific.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv --tokenizer_name gpt2

# 6. Or run the full unified diagnostic pipeline in one command — length confound (Stage 1),
#    debiasing (Stage 6), source composition (Stage 2), per-source isolation (Stage 3),
#    length-matched re-test (Stage 4), and TF-IDF topic differential (Stage 5)
python artifact_checker.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv --tokenizer_name gpt2

# 7. Or launch the interactive version of the same tool
python gradio_app.py
# then open http://127.0.0.1:7860
```

## Datasets Used

- **Poly-FEVER** — multilingual fact-verification claims
- **FactCHD** — factuality-checked QA responses
- **HADES** — token-level hallucination detection with marked replacement spans
- **HaluEval-QA** — question-answering with paired grounded/hallucinated answers

## Author

Dhruv Narula, Research Intern, Dr. B R Ambedkar National Institute of Technology, Jalandhar
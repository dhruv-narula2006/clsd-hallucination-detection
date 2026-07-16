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

See [`docs/CLSD_Findings_Report.docx`](docs/CLSD_Findings_Report.docx) for the full
experimental report with all tables and formulas.

## Repository Structure

```
CLSD_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── prepare_datasets.py          # standardizes 4 raw datasets into text/label/source CSVs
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
└── docs/
    └── CLSD_Findings_Report.docx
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

## Reproducing the Results

```bash
# 1. Standardize raw datasets into a common format
python prepare_datasets.py --raw_dir <path_to_raw_csvs> --out_dir data/prepared_600 --max_per_class 300 --combined_max_per_class 300

# 2. Extract layer-wise embeddings (choose one model family)
python extract_clsd_generative.py --input data/prepared_600/combined_small.csv --text_col text --label_col label --max_samples 600 --model_name gpt2 --pooling last --output_dir clsd_output_gpt2_last_600

# 3. Evaluate with cross-validation
python cross_validate_drift.py --drift_dir clsd_output_gpt2_last_600

# 4. Break down by dataset source
python analyze_by_source.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv

# 5. Run the decisive confound check
python check_halueval_specific.py --drift_dir clsd_output_gpt2_last_600 --prepared_file data/prepared_600/combined_small.csv --tokenizer_name gpt2
```

## Datasets Used

- **Poly-FEVER** — multilingual fact-verification claims
- **FactCHD** — factuality-checked QA responses
- **HADES** — token-level hallucination detection with marked replacement spans
- **HaluEval-QA** — question-answering with paired grounded/hallucinated answers

## Author

Dhruv Narula, Research Intern, Dr. B R Ambedkar National Institute of Technology, Jalandhar
# CLSD — Length-Matching Positive Control Results

**Purpose:** Test whether the drift-based classifier signal survives once response length is
controlled for. If AUROC does not systematically drop after length-matching, the original
signal was not driven by a length confound (on this combined-source data). If it collapses
after length-matching, length was doing the work.

**Setup:** All models rerun on `data/prepared_balanced/combined_small_lengthmatched.csv`
(word-count-binned resampling so each label has a matched length distribution within every
source), compared against the original run on `data/prepared/combined_small.csv`.
Classifier: Logistic Regression, 70/30 train/test split, seed=42, via `train_classifier_on_drift.py`.

## Results

| Model | Pooling | Feature set | AUROC before | AUROC after (length-matched) | Change |
|---|---|---|---|---|---|
| BERT | cls | summary | 0.449 | 0.445 | ~flat |
| BERT | cls | full vector | 0.508 | 0.585 | +0.077 |
| BERT | mean | summary | 0.545 | 0.548 | ~flat |
| BERT | mean | full vector | 0.591 | 0.471 | −0.120 |
| RoBERTa | cls | summary | 0.538 | 0.570 | +0.032 |
| RoBERTa | cls | full vector | 0.551 | 0.691 | +0.140 |
| RoBERTa | mean | summary | 0.328 | 0.498 | +0.170 |
| RoBERTa | mean | full vector | 0.542 | 0.593 | +0.051 |
| DeBERTa | cls | summary | 0.547 | 0.490 | −0.057 |
| DeBERTa | cls | full vector | 0.581 | 0.626 | +0.045 |
| DeBERTa | mean | summary | 0.403 | 0.513 | +0.110 |
| DeBERTa | mean | full vector | 0.563 | 0.579 | +0.016 |
| GPT-2 | last | summary | 0.658 | 0.691 | +0.033 |
| GPT-2 | last | full vector | 0.642 | 0.649 | +0.007 |
| GPT-2 | mean | summary | 0.480 | 0.521 | +0.041 |
| GPT-2 | mean | full vector | 0.429 | 0.530 | +0.101 |
| T5 | last | summary | 0.632 | 0.618 | −0.014 |
| T5 | last | full vector | 0.635 | 0.621 | −0.014 |
| T5 | mean | summary | 0.546 | 0.557 | +0.011 |
| T5 | mean | full vector | 0.549 | 0.567 | +0.018 |

## Interpretation

- On the **combined-source dataset**, no architecture/pooling/feature-set combination ever
  exceeded ~0.69 AUROC even *before* length-matching — i.e. the "signal" here was already weak
  by the classifier's own interpretation guide (0.7+ = meaningful), not strong to begin with.
- After length-matching, AUROC values move inconsistently — some up, some down, none moving
  in a uniform direction. This is the expected signature of noise fluctuating around chance,
  not a real effect being suppressed by the intervention.
- **This is a distinct claim from the original strong HaluEval-QA-specific finding
  (~0.95 AUROC).** That result was observed on HaluEval-QA in isolation, not on this combined
  multi-source file, where the baseline signal was already weak. A length-matched rerun
  isolated to HaluEval-QA alone is needed to directly test whether *that* specific strong
  result collapses under the same control (see follow-up in project log).

## Reproduction

```
python prepare_datasets.py --raw_dir <path_to_raw_csvs> --out_dir data/prepared --length_match
python extract_clsd.py --input data/prepared_balanced/combined_small_lengthmatched.csv --text_col text --label_col label --model_name bert-base-uncased --pooling cls --output_dir clsd_output_bert_lengthmatched
# ... (repeat per model/pooling combination)
python train_classifier_on_drift.py --drift_dir clsd_output_bert_lengthmatched
```
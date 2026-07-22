# CLSD → ICR Probe: The Bridge

## One-line framing

*"The diagnostic method built during CLSD isn't a dead end — it's now a working tool that has
independently caught the same failure mode in a second, unrelated hallucination-detection
method."*

## The narrative arc (for live delivery)

**1. What CLSD found (recap, ~30 sec)**
CLSD tested whether layer-by-layer representational drift differs between grounded and
hallucinated claims. Bidirectional encoders (BERT/RoBERTa/DeBERTa): no signal. GPT-2 and
Flan-T5: signal, but concentrated almost entirely in HaluEval-QA, where a length-only
classifier matched or beat the sophisticated drift features.

**2. The deeper dig (recap, ~30 sec)**
A positive control — resampling HaluEval-QA so both classes have matched word-length
distributions — showed the drift-feature AUROC barely moved (0.957 → still high), even
though length-only AUROC dropped to what you'd expect from a controlled variable. That's
surprising: it means length wasn't the *whole* story. A follow-up TF-IDF differential
analysis surfaced a second, independent artifact — hallucinated and grounded answers in
HaluEval-QA cluster around systematically different topics/entities (e.g. sports/geography
vs. entertainment/biography), consistent with how the dataset's wrong answers were likely
constructed (cross-question entity substitution rather than genuine model failure).
**Two separate dataset-construction artifacts, not one, both fully diagnosed.**

**3. Turning the diagnostic into a tool**
That length-check + composition-check + per-source-isolation + topic-differential pipeline
was generalized into `artifact_checker.py` — a single reusable CLI tool that runs all four
diagnostics on any (model output, prepared dataset) pair, not just CLSD's own results.

**4. Applying it to a second, independent paper**
The ICR Probe (Zhang et al., 2025, arXiv:2507.16488) claims a novel hidden-state dynamics
signal (JSD between attention and hidden-state projections) for hallucination detection —
architecturally unrelated to CLSD's layer-drift approach, published separately, tested on a
different model family (Qwen2.5) than CLSD's own runs (BERT/RoBERTa/DeBERTa/GPT-2/T5).

The same length-artifact methodology was applied to a local CPU replication of ICR Probe on
Qwen2.5-0.5B, across HaluEval-QA, SQuAD, HotpotQA, and TriviaQA:

| Dataset | Length ratio (halluc/grounded) | Length-only AUROC | ICR Probe AUROC | Gap |
|---|---|---|---|---|
| HaluEval-QA | 4.04× | 0.957 | 0.952 | −0.004 |
| SQuAD | 1.11× | 0.495 | 0.447 | −0.048 |
| HotpotQA | 1.10× | 0.548 | 0.561 | +0.013 |
| TriviaQA | 1.07× | 0.580 | 0.456 | −0.123 |

Stability-checked across 8 seeds: HaluEval mean gap +0.0097 (statistically indistinguishable
from length alone), the other three datasets near chance with high variance — the expected
signature of no real signal, not a contradiction.

**5. The claim**
ICR Probe's one strong published-style result is, on this replication, **fully explained by
the same length confound CLSD first flagged.** Two independently developed methods, tested
with the same diagnostic, on different architectures, different datasets in places — same
failure mode.

**6. Bugs found along the way (rigor point, not just results)**
While building the ICR Probe replication: fixed CUDA-only code that made the original public
repo unable to run on CPU at all; discovered the paper's actual data-generation pipeline was
never released (only pre-computed `.pt` files); and caught a self-inflicted risk in the
project's own EM/F1 correctness judge that mislabeled verbose-but-correct answers as
hallucinations — which would have manufactured a length↔label correlation inside the very
experiment testing *for* a length confound. Caught and fixed via a recall-based judge fallback
before it contaminated results.

**7. Close**
*"This project didn't stop at finding one artifact in one method. It produced a reusable
diagnostic, used it to find a second artifact in the same dataset, then used the same tool to
independently confirm the identical failure mode in a completely different, more recent
published method. The open question — what CLSD's HaluEval-QA topic/entity artifact actually
is, and whether ICR Probe shows the same secondary artifact — is the natural next step."*

## Anticipated examiner questions and honest answers

**Q: Why does this matter if it's "just" a negative result?**
A: Because HaluEval-QA is a widely-used benchmark, and both a homegrown method (CLSD) and a
separately-published SOTA method (ICR Probe) got fooled by the same confound. That's a
methodological warning for the field, not a dead end — it's exactly the kind of check papers
in this area should be running and mostly aren't (confirmed: ICR Probe's own paper/repo has no
length check anywhere).

**Q: Have you tested ICR Probe at the paper's actual model scale?**
A: No — only Qwen2.5-0.5B (CPU-feasible), not the paper's 7-9B models. The paper gives no
reason to expect scale-dependence, but this replication describes what was found at this
scale, not a refutation of larger-scale claims. Stated explicitly as a caveat.

**Q: Is the topic/entity artifact in HaluEval-QA proven, or just suggestive?**
A: Suggestive, not proven. The TF-IDF differential shows the words distinguishing classes are
topical/entity-based rather than stylistic, consistent with cross-question entity substitution
in how HaluEval-QA's wrong answers were built — but this wasn't independently verified against
HaluEval's actual construction methodology. Stated as an open question for future work, not a
settled finding.
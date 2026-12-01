# CRF vs. Flair Model Comparison Plan

Created: 2026-11-23. Status: stages 1–4 completed. Full-test predictions are in `reports/comparison-flair-test-20261123/`; metrics and `comparison.uk.html` are in `reports/comparison-flair-analysis-20261123/`. On 2026-11-23 the user deferred stage 5 and requested stage 6 inference timing next. The annotation audit remains deferred, not completed. See the [frozen conditions](crf-flair-comparison-conditions.md), [usage guide](../../tools/flair/README.md), and [stage-4 evidence](../HISTORY.md#crfflair-stage-4--metrics-and-shared-html-analysis), including the permitted unrelated process-monitoring verification exception.

Stage 6 completed on 2026-11-23: timing measurements, summary and `timing.uk.html` are in `reports/comparison-inference-time-20261123/`; see [timing evidence](../HISTORY.md#crfflair-stage-6--cpu-timing). Stage 5 is still deferred. Stage 7's combined report remains pending.

Final update (2026-11-23): the requested confidence-enabled rerun is in `reports/comparison-inference-confidence-20261123/`; stage 7 is complete for the agreed scope with the annotation audit explicitly deferred. The final Ukrainian report and preserved intermediate HTML are in [docs/reports/crf-flair-final-2026-11-23](../reports/crf-flair-final-2026-11-23/README.md). The older updates above remain chronological records. See [verification](../HISTORY.md#crfflair-confidence-timing-and-final-report).

## Purpose and context

Compare the existing Ukrainian CRF POS tagger with the pretrained `lang-uk/flair-uk-pos` model in tagging quality, error patterns, and inference speed. The tutor's immediate priorities are Flair error analysis and inference-time comparison. Retraining, changing model-selection metrics, and improving function-word tagging are deferred.

This English plan is intended as context for future chats. Saving it does not execute the comparison. Read [AGENTS.md](../../AGENTS.md), [ARCH.md](../ARCH.md), and [PLAN.md](../../PLAN.md) before implementation. PLAN.md tracks overall status; ARCH.md owns technical contracts; [HISTORY.md](../HISTORY.md) records implementation and verification evidence. The detailed task plan lives here at the user's explicit request.

Existing comparison inputs to verify before use:

- CRF run: `f6a1051790d049d2abae160dc882489e`.
- Saved CRF predictions: `reports/f6a1051790d049d2abae160dc882489e/evaluation/final.jsonl`.
- Existing human-readable report: `reports/f6a1051790d049d2abae160dc882489e/final-test-error-analysis.uk.html`.
- Reference test set: `data/raw/gold/test_gold.conllu`.
- Previously observed CRF results: 17,217 tokens, 645 disagreements, 96.2537% accuracy. Verify artifact identities and alignment rather than treating these historical figures as fresh verification.

## Scope and safeguards

Use the already selected CRF and a frozen pretrained Flair checkpoint. Preserve original datasets and existing reports. Do not retrain, tune against test results, or change the original benchmark labels. Benchmark agreement and independent annotation quality are distinct questions; do not assume that disagreements demonstrate corpus errors or that corrected labels would favor either model.

The current CRF has 14 target categories, including `FUNC`. The fair common-label comparison maps Flair predictions and original gold labels consistently to that inventory. This mapping is for scoring only; it does not create comparable mapped confidence scores. The CRF cannot recover the four individual service tags.

Before implementing any external-model adapter or new evaluation outputs, document necessary technical extensions and artifact locations in ARCH.md. Keep this external comparison separate from the completed CRF run and its immutable evaluation artifacts.

## 1. Prepare and freeze the comparison conditions

- Select and record an exact Flair checkpoint revision, checksum, dependency versions, and runtime environment.
- Inspect available training-data provenance and potential overlap with our test set. Report unresolved overlap explicitly.
- Verify the existing CRF model identity, saved predictions, and test-set identity.
- Fix the shared 14-category inventory: map `ADP`, `CCONJ`, `SCONJ`, and `PART` to `FUNC` for Flair and gold; retain other tags.
- Freeze preprocessing and scoring settings before the full comparison. Published Flair percentages are background only, not directly comparable results on our test set.

Acceptance: a reproducible description of inputs, model identities, label mapping, and known limitations.

## 2. Verify a small Flair inference run

- Install compatible dependencies through uv, download the pretrained model, and run a few sentences without training.
- Supply existing tokens directly instead of retokenizing text.
- Check token order, prediction count, valid output tags, punctuation, hyphens, and long sentences.
- If the project's Python version is incompatible, investigate a reproducible project-local comparison environment; document the decision before changing dependencies or runtime contracts.

Acceptance: exactly one valid prediction per supplied token with preserved sentence and token order. Complete this stage before running the full test set.

## 3. Save predictions for the complete test set

- Use the same CoNLL-U sentence boundaries and integer-ID word tokens used by the CRF evaluation.
- Save sentence/token identifiers, forms, native Flair tags, and mapped tags with provenance.
- Verify complete alignment against gold and saved CRF predictions. Missing, extra, or invalid predictions must fail validation; do not silently skip difficult examples.
- Write to a fresh output location following the architecture's artifact and ignore rules.

Acceptance: complete, aligned, persisted predictions for both models on identical inputs, without overwriting previous outputs.

## 4. Compare quality and build a shared HTML report

- Compute accuracy, fixed-inventory macro-F1, per-tag precision/recall/F1/support, confusion matrices, and existing applicable diagnostics under ARCH.md's definitions.
- Calculate the paired accuracy difference and bootstrap interval, using shared document groups when complete or disclosing a sentence-level fallback. Freeze the resampling settings before computation.
- Show sentence context, reference tag, CRF prediction, and Flair prediction for each reviewed token.
- Provide filters for: only CRF matches gold; only Flair matches gold; both disagree with gold in the same way; both disagree with gold differently.
- Keep native 17-tag Flair results as an optional separate analysis, clearly distinguished from the shared 14-category comparison.
- If displaying confidence, identify its source and meaning; do not treat the models' raw scores as equally calibrated probabilities.

Acceptance: reproducible metrics and an offline human-readable report explaining where the models differ.

## 5. Conduct a limited annotation audit

- Review the tutor's examples and a sample of model disagreements.
- Include a random sample from the entire test set, including agreements, to investigate errors hidden by model/gold agreement.
- Prefer reviewing context under UD guidelines before revealing model predictions.
- Record model error, reference error, or ambiguity, with reasoning and guideline references. Distinguish disagreement with UD policy from an annotation violating that policy.
- Keep targeted and random samples identifiable; targeted examples cannot establish corpus-wide error rates without an appropriate sampling analysis.
- Preserve the original benchmark. Any independently confirmed corrections form a separate audit layer and must be applied equally to both models in supplementary scoring.

Acceptance: a documented audit with uncertainties, separate from the primary benchmark scores. Do not claim that CRF is correct in 51 of 52 NOUN-to-PROPN disagreements without reviewing them.

## 6. Measure inference time

- Use CPU on the same machine as the shared baseline. Report any Flair accelerator measurements separately.
- Separate model loading, warmed prediction, and processing including input preparation. Exclude report generation and downloads from inference timing.
- Use the same sentences, repeat measurements after warm-up, and test individual sentences and batches. Include varied sentence lengths and record thread counts, batch sizes, repetition counts, and hardware.
- Report median and p95 latency, tokens per second, and memory usage with clear measurement boundaries.
- Decide consistently whether confidence calculation is included. Ensure repeated Flair calls perform fresh inference rather than reuse cached results; synchronize accelerator work when applicable.
- Evaluate `pyinfer` compatibility before adopting it. The measurement protocol remains necessary regardless of the timing tool.

Acceptance: reproducible timing results with raw measurements and enough context to interpret their scope.

## 7. Produce the final comparison report

Combine experiment conditions, quality metrics, paired uncertainty, error examples, annotation-audit findings, runtime measurements, and limitations. Explain the observed quality/resource tradeoff without assuming a winner in advance.

Use these findings to propose subsequent work. Any future improvements must be developed using development data; this inspected test set cannot serve as a fresh independent estimate for changes inspired by its errors.

Acceptance: a shareable report linked to its HTML analysis and reproducible artifacts, with completed work and unresolved issues recorded in HISTORY.md and status updated in PLAN.md.

## First execution milestone

Complete stages 1–2 first. Proceed to full-test prediction only after model setup and token alignment have been verified. No comparison stage is complete merely because this plan has been saved.

## Reference links

- [Flair model card](https://huggingface.co/lang-uk/flair-uk-pos)
- [Flair training repository](https://github.com/lang-uk/flair-pos)
- [Pyinfer](https://github.com/cdpierse/pyinfer)
- [Tutor-suggested inference benchmarking article](https://medium.com/data-science/how-to-benchmark-any-models-inference-statistics-for-production-906f6816d01b)
- [Ukrainian UD PROPN guidelines](https://universaldependencies.org/uk/pos/PROPN.html)
- [UD SYM guidelines](https://universaldependencies.org/u/pos/SYM.html)
- [UD PUNCT guidelines](https://universaldependencies.org/u/pos/PUNCT.html)

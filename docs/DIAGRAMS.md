# Architecture diagrams

Open [architecture.drawio](diagrams/architecture.drawio) in draw.io / diagrams.net. The file contains two editable pages. Start with **1 - Architecture**, then use **2 - Core classes** to understand the records passed between components.

This is a selective navigation aid based on the current `src/crf/` implementation. [ARCH.md](ARCH.md) remains authoritative for technical contracts; [PLAN.md](../PLAN.md) tracks acceptance and corpus-readiness gates. Diagram creation and verification are recorded in [HISTORY.md](HISTORY.md#architecture-diagrams).

## Reading the architecture page

`scripts/run_pipeline.py` delegates development to `crf.pipeline.develop()` and final evaluation to `crf.final_evaluation.evaluate()`. `scripts/predict.py` delegates standalone inference to `crf.inference.predict()`.

Development prepares gold records and surface features, selects a gold-only gate, scores contamination-approved raw sentences, freezes one capped dataset per confidence threshold, and evaluates fresh final candidates or explicitly reuses baseline candidates for empty selections. `crf.experiments` validates persisted evidence and exposes the frozen experiment required by final evaluation. The default search accounts for nine baseline and 27 final configurations; this does not imply 36 fresh fits when baseline reuse applies.

Boxes marked `module` contain functions. Boxes marked `record` are dataclasses. Dashed arrows identify dependencies, calls or produced result types; this page is a responsibility map rather than a complete call graph. Memory monitoring and no-overwrite artifact publication apply across stages and are summarized in the footer.

## Reading the class page

- `GoldSentence` retains annotations separately from its label-free `GoldAuditSentence` and converts to `SentenceRecord` through `to_record()`.
- `SentenceRecord` represents either gold or pseudo-labeled sentences. Only pseudo records contain `PseudoMetadata`. Feature extraction consumes `feature_forms`, which exposes normalized token forms without labels.
- `ConfidenceCandidate` pairs a `RawSentence` with its `SentenceConfidence`; acceptance compares the smallest Viterbi-label marginal with the threshold.
- `LoadedBundle` pairs a runtime estimator with `BundleMetadata`, whose `TrainingRecord` preserves training identity and reproducibility information.
- `FrozenExperiment` stores configuration and `Selection`. The selection names gate, final and gold-only control through three `ModelReference` fields; these roles may refer to the same candidate when reuse applies.
- `Prediction` stores a `ModelReference` alongside aligned predicted labels, confidences and source provenance.

Solid lines represent stored typed references. Dashed arrows represent conversion dependencies. Fields and methods are intentionally selective; no inheritance or exclusive ownership is implied. Records are frozen dataclasses, although contained estimator state and some nested objects can be mutable. `LoadedBundle.model` is annotated `Any` in source; the diagram names its validated runtime estimator type.

The views document implementation structure, not measured model quality or production-corpus readiness. For operating instructions, see [DEVELOPMENT.md](DEVELOPMENT.md), and for full invariants consult [ARCH.md](ARCH.md).

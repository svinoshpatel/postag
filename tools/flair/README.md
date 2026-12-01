# Isolated Flair environment

Run commands from the repository root. This project uses CPython 3.12.13 and its own uv lockfile; the main CRF environment stays on Python 3.14. See [architecture](../../docs/ARCH.md#external-pretrained-pos-comparison), [comparison plan](../../docs/plans/crf-flair-comparison.md), and [frozen conditions](../../docs/plans/crf-flair-comparison-conditions.md).

## Installation

Keep downloaded interpreters and caches local, and do not add executable links to the user's system:

```sh
UV_CACHE_DIR=tools/flair/.cache/uv UV_PYTHON_INSTALL_DIR=tools/flair/.python UV_PYTHON_BIN_DIR=tools/flair/.python/bin uv python install 3.12.13
UV_CACHE_DIR=tools/flair/.cache/uv UV_PYTHON_INSTALL_DIR=tools/flair/.python uv sync --project tools/flair --locked
```

Download `pytorch_model.bin` from the exact Hugging Face revision and verify the size/SHA-256 listed in the frozen conditions. The stage-2 copy is at `models/external/flair/ae81f190427c6b667a1c6ea86353349f971d50e6/pytorch_model.bin`. Reuse an existing copy only when its checksum matches; never overwrite it.

## Small inference check

Choose a new output directory for every invocation. This command uses only synthetic examples and blocks Hugging Face downloads during inference:

```sh
PYTHONPATH=src FLAIR_DEVICE=cpu FLAIR_CACHE_ROOT=tools/flair/.cache/flair HF_HOME=tools/flair/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME=tools/flair/.cache MPLCONFIGDIR=tools/flair/.cache/matplotlib tools/flair/.venv/bin/python scripts/flair_smoke.py --model models/external/flair/ae81f190427c6b667a1c6ea86353349f971d50e6/pytorch_model.bin --output reports/comparison-flair-smoke-NEW_ID --seed 42
```

`smoke-predictions.jsonl` contains all inputs and native predictions. `smoke.json` is written last and records successful alignment, repeated-call agreement, model and source hashes, seed, CPU/thread settings, interpreter, and installed dependencies. A directory without that success record is incomplete. Refusal to reuse an output directory is intentional.

The verified legacy checkpoint needs a load-scoped WindowsPath compatibility alias on macOS. The worker applies it automatically after checksum verification and restores the original binding. This does not modify the model file. Native confidence values are not calibrated correctness estimates.

Smoke tags are not evidence of linguistic accuracy or representative inference speed.

## Full frozen-test prediction

Use the core interpreter to prepare and validate inputs, and let the coordinator launch the isolated Flair interpreter. Choose a fresh output path:

```sh
UV_CACHE_DIR=tools/flair/.cache/uv uv run python scripts/compare_flair.py --run-id f6a1051790d049d2abae160dc882489e --output reports/comparison-flair-test-NEW_ID --seed 42
```

The command first validates the frozen development history, prior evaluation hashes, and every gold/CRF sentence/token identity. The worker receives `worker-input.jsonl`, containing words and identifiers only. It uses the core-supplied normalized forms without retokenization or renormalization and writes native UPOS predictions and native scores. Progress and diagnostics appear in `worker.log`.

After validating the complete worker output, the coordinator writes `flair.jsonl`, retaining original/normalized forms, sentence/token identities, native labels/scores and mapped labels. Mapping is applied to labels only. `completion.json` is the final success record, binding source and output checksums, model identities, coverage and environment. Outputs without that record are incomplete; choose another directory after a failure rather than overwriting them. The native worker output and environment are retained in `flair-native.jsonl` and `worker.json`.

This stage saves predictions only. Metrics, HTML error analysis, annotation audit and timing benchmarks belong to later stages. Provenance limitations from the frozen conditions still apply; this command does not establish source independence.

## Cached metrics and offline HTML

Use a fresh output directory. This command reads existing predictions and performs no model inference:

```sh
UV_CACHE_DIR=tools/flair/.cache/uv uv run python scripts/analyze_flair.py --source reports/comparison-flair-test-20261123 --output reports/comparison-flair-analysis-NEW_ID --seed 42
```

Open `comparison.uk.html` directly in a browser; it embeds its data/styles/scripts and works offline. The default view shows the union of disagreements. Category filters also expose all benchmark agreements, and mapped/native tag filters and text search can be combined. Use the page controls to navigate 50-token pages and expand the original sentence beneath tokenized context.

`metrics.json` contains both systems' common-inventory metrics and identical diagnostic masks. `comparison.json` contains signed Flair-minus-CRF differences, the paired interval and five token agreement counts. `tokens.jsonl` preserves every compared token; `units.jsonl` preserves the resampling partition. `completion.json` binds outputs to their inputs, source code and environment. These external report schemas are separate from the original three-role CRF evaluation. The report documents provenance and native-score limitations; annotation adjudication and speed measurements remain subsequent work.

## CPU inference benchmark

Close competing workloads before measuring. The frozen protocol, timing boundaries, sampling and limitations are defined in [ARCH.md](../../docs/ARCH.md#external-pretrained-pos-comparison). Use a fresh directory:

```sh
UV_CACHE_DIR=tools/flair/.cache/uv uv run python scripts/benchmark_inference.py --output reports/comparison-inference-confidence-NEW_ID --seed 42 --confidence
```

The coordinator writes the 96-sentence label-free sample and protocol before launching sequential fresh worker processes. Do not run other project tests or training concurrently. Each worker's JSON/log records one trial. `requests.jsonl` retains raw durations and input identities, `summary.json` includes pooled/per-trial and length diagnostics, and `timing.uk.html` is the standalone Ukrainian timing report. A final `completion.json` binds sources and outputs. A failed directory must be preserved; choose a new name rather than overwriting it.

`--confidence` is the primary workload: CRF tags plus selected-tag marginals versus Flair tags plus native decoder scores. Without that flag the CLI retains the earlier label-only CRF mode for historical comparisons. Scores have different mathematical semantics and are not calibrated-equivalent probabilities.

These timings apply to pretokenized input on this CPU/environment and a deliberately length-balanced sample. They are not a full raw-text service benchmark, calibrated-confidence comparison, GPU result or guaranteed production tail latency. Annotation review remains deferred at the user's request.

## Final documentation archive

The [final report archive](../../docs/reports/crf-flair-final-2026-11-23/README.md) contains the combined Ukrainian HTML and editable Markdown, exact copies of the interactive quality report and both timing reports, numeric summaries and a checksum manifest. The confidence-enabled run is the primary timing result. Earlier tag-only timings are retained as a distinct workload; do not infer marginal-calculation overhead by subtracting independent runs with uncontrolled OS conditions.

To create a fresh archive from successful artifacts:

```sh
uv run python scripts/finalize_comparison.py --quality reports/comparison-flair-analysis-20261123 --timing reports/comparison-inference-confidence-20261123 --output docs/reports/NEW_ARCHIVE
```

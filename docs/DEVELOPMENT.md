# Running the development search

Use the project environment from the repository root:

```sh
uv sync --locked
uv run python scripts/run_pipeline.py develop --config path/to/pipeline.yaml --seed 42
```

Supply your UTF-8 YAML configuration using the [configuration contract](ARCH.md#cli--configuration-contract). Omitting `--seed` preserves the configuration's seed, which defaults to 42. Inputs must already exist at the configured paths. Each invocation creates a fresh run; partial runs cannot be resumed or overwritten.

The command writes one JSON result to stdout and diagnostics to stderr. A failed search exits nonzero. Its run ID locates the terminal trial ledger under `reports/<run_id>/trials.jsonl`, when publication was possible; partial artifacts alone do not indicate success.

A successful command returns `complete`, with the run ID and path to `run.json`. The [frozen selection](ARCH.md#frozen-model-selection) records the gate, final model and matched gold-only control. A valid completion record and unchanged linked artifacts are required before evaluation; a selection file alone does not authorize it.

The library's `search_development` primitive runs only the search and cannot authorize evaluation. `develop` performs the complete search/freeze workflow; `crf.experiments.load_development` validates an existing completed run without changing its history. See [history](HISTORY.md#m7-task-2--frozen-selection-and-development-authorization) for actual verification and limitations.

For a completed frozen run, evaluate with the recorded settings:

```sh
uv run python scripts/run_pipeline.py evaluate --run-id RUN_ID --seed 42
```

The optional seed asserts the frozen bootstrap seed; it cannot change it. Successful results under `reports/RUN_ID/evaluation/` are validated and returned from cache. Partial or failed attempts are not overwritten or automatically resumed. See the [evaluation contract](ARCH.md#final-evaluation-reports) for report interpretation.

For independent raw text prediction:

```sh
uv run python scripts/predict.py --model models/RUN_ID/candidates/CANDIDATE_ID --input path/to/text.txt
```

Use one trusted bundle directory, including its sidecar. Prediction follows its recorded encoding and preprocessing and creates a fresh report directory. The JSON result identifies the predictions, counts and label space; `diagnostics.json` reports resource exclusions and tokenizer limitations. Copied standalone bundles do not need their original datasets. See [standalone inference](ARCH.md#standalone-inference-interface) for the authoritative behavior.

## Balanced metrics and offline HTML reports

Use `config_version: 2` and set `training.selection_metric` to `accuracy` (default), `macro_f1`, `mcc` or `balanced_accuracy`. Version 2 records MCC, balanced accuracy, adjusted balanced accuracy and the number of gold-supported classes in machine-readable metric reports. Adjusted balanced accuracy is unavailable with fewer than two supported classes. Old version-1 configurations and frozen runs keep their canonical identities and selection behavior; their human reports derive the additional metrics from saved counts.

The CLI generates a fresh offline Ukrainian HTML snapshot after successful development/evaluation and prints `report_path`. Reporting failures return nonzero with `status: complete` and `report_status: failed` for the already completed experiment. Retry report generation with the command below. Direct library `develop`/`evaluate` APIs retain their existing artifact contracts.

```sh
uv run python scripts/run_pipeline.py report --run-id RUN_ID --stage development
uv run python scripts/run_pipeline.py report --run-id RUN_ID --stage evaluation
```

Each command writes a distinct `reports/RUN_ID/human/REPORT_ID/` containing `index.uk.html`, `summary.json`, `calibration.json` and `manifest.json`. Open the HTML directly in a browser. All assets and numerical data are embedded. The manifest binds source and output checksums. Evaluation reporting requires a completed evaluation and validates its cache. Development reporting uses validation labels only; it reruns the saved gate once for selected-tag confidence diagnostics.

Charts cover per-tag calibration, confidence counts, precision/coverage, regularization grids and confusion matrices. Exact counts accompany curves, and supports below 30 are marked limited. Calibration and alternative metric winners are descriptive development evidence; changing the selection metric requires a fresh experiment.

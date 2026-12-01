# Frozen CRF–Flair Comparison Conditions

Prepared 2026-11-23. Stage 1 is complete. This record freezes the comparison inputs and initial environment candidate; it does not claim installation, checkpoint loading, or Flair inference. Technical contracts: [ARCH.md](../ARCH.md#external-pretrained-pos-comparison). Execution stages: [comparison plan](crf-flair-comparison.md).

Stage-2 update (2026-11-23): the candidate versions below were installed unchanged in an isolated CPython 3.12.13 environment. The pinned checkpoint is now downloaded and locally checksum-verified, and synthetic CPU inference passed. The stage-1 observations below remain historical; see [current setup](../../tools/flair/README.md) and [stage-2 evidence](../HISTORY.md#crfflair-stage-2--environment-and-smoke-inference). The persisted lockfile is `tools/flair/uv.lock`; the main environment and core lockfile are unchanged.

Stage-3 update (2026-11-23): full-test predictions are saved under `reports/comparison-flair-test-20261123/`. Use `flair.jsonl` for aligned native/mapped predictions and `completion.json` for source/output hashes and identities. All 898 sentences/17,217 tokens are present, with no exclusions or retokenization; no comparative metrics have been computed. See [stage-3 evidence](../HISTORY.md#crfflair-stage-3--full-test-predictions). These artifacts are the input for stage 4; do not rerun inference merely to calculate metrics or generate HTML.

Stage-4 update (2026-11-23): cached metrics, document-bootstrap comparison, exhaustive token categories and the offline Ukrainian report are saved in `reports/comparison-flair-analysis-20261123/`. See [stage-4 evidence](../HISTORY.md#crfflair-stage-4--metrics-and-shared-html-analysis) for actual results and verification. The previous stage-3 status above is historical. No model inference, annotation changes or timing benchmark occurred during analysis.

## Model and input identities

| Item | Frozen value |
|---|---|
| CRF run | `f6a1051790d049d2abae160dc882489e` |
| CRF candidate | `final_000_001` |
| CRF model SHA-256 | `55dc03ffb68e3753b3dd1a28b37812ad85cc22991e038abdd741566e6c9da5e8` |
| CRF metadata SHA-256 | `df8fa14a9f30a71a852a16a06bd7e80f07d39db35862966b5d7c68871f279a6b` |
| CRF prediction SHA-256 | `0c094700cdb93ee6c89ea6472143f5ebc4c78bd83d28912de40a5b56ac204e0a` |
| Gold revision | `bcb3e6bd53a68cf1c680528ee86f0f6102d5085e` (`r2.17-1-gbcb3e6b`) |
| Test SHA-256 | `5538dec31c89b0cd0e5141d8a9c6bdc0099103eab3c5c6b9078ab95e67be1286` |
| Flair repository | `lang-uk/flair-uk-pos` |
| Flair revision | `ae81f190427c6b667a1c6ea86353349f971d50e6` |
| Flair file | `pytorch_model.bin` |
| Flair expected SHA-256 | `8ebf1aeeb3957e24f390117523558e844c91a135514586d641069554a19f5e54` |
| Flair expected bytes | `81324806` |

The Flair checksum/size above come from the Hugging Face API's LFS metadata, not a locally downloaded binary. Stage 2 must download the revision-pinned file and verify its bytes before loading. CRF files are under `models/<run>/candidates/final_000_001/`; existing predictions are under `reports/<run>/evaluation/final.jsonl`. Original datasets and prior outputs remain immutable.

## Frozen preprocessing and scoring choices

- Use all 898 gold sentences and 17,217 integer-word tokens, in official order; exclude multiword range rows and empty-node rows only. No length-based drops, retokenization, label corrections, or model-specific sentence splitting.
- Feed Flair the same normalizer-v1 forms used by the CRF; retain original forms for report display. Verify the boundary and normalization contract during stage 2.
- Map `ADP`, `CCONJ`, `SCONJ`, and `PART` to `FUNC` in gold and Flair outputs. Fixed alphabetical inventory: `ADJ ADV AUX DET FUNC INTJ NOUN NUM PRON PROPN PUNCT SYM VERB X`.
- Use pooled token accuracy, fixed-inventory macro-F1 with zero division set to zero, per-tag metrics, confusion counts, gold-defined punctuation diagnostics, and the same CRF-training-vocabulary OOV mask. OOV here is relative to CRF training, not Flair's unknown embedding corpus.
- Report signed `100 * (Flair accuracy - CRF accuracy)` percentage points. Use the verified 95-document partition, 2,000 paired PCG64 resamples, seed 42, percentile interval with linear interpolation at 2.5% and 97.5%. Verify the partition against gold provenance before reuse; disclose sentence fallback if invalid.
- Use cached CRF predictions for accuracy comparison. Timing requires fresh inference by both systems, not timing cache reads. CPU is the shared baseline; timing repetitions, batch sizes and thread counts must be frozen before stage 6 measurements. Confidence timings, if desired, are a separate consistently defined mode.
- No training or metric-based reselection; no acceptance target assumes either model wins. No comparison to Flair's published percentage as if it were measured on our snapshot.

## Provenance findings and interpretation limits

[Flair's pinned training log](https://huggingface.co/lang-uk/flair-uk-pos/blob/ae81f190427c6b667a1c6ea86353349f971d50e6/training.log) records 5,496 train, 672 development and 892 test sentences, `train_with_dev=True`, and repeated test evaluation during the 2022 run. Its [test output](https://huggingface.co/lang-uk/flair-uk-pos/blob/ae81f190427c6b667a1c6ea86353349f971d50e6/test.tsv) contains 17,116 tokens. There are 863 distinct exact sentence token-form sequences shared with our current test. This is overlap with the published test output, not evidence that those examples were training targets.

The linked [training source](https://github.com/lang-uk/flair-pos/tree/c9b203631bf2753d164d90128d1d9b9828d35f9c) fetches unpinned UD `master` files and enables development-data training and test monitoring. The exact UD commit used for the published checkpoint and full embedding-training provenance remain unresolved. Repeated test visibility and different training budgets limit independent-generalization and controlled-training claims. We can compare these frozen systems' observed behavior, but cannot attribute differences solely to model architecture or self-training.

Our CRF retains its existing limitations: UberText source independence is unverified, the bounded subset is not representative, training metadata records an iteration-limit stop, and the original run records a dirty source tree. Artifact hashes establish identity, not absence of these limitations.

## Environment candidate and stage 2 handoff

Current CRF: CPython 3.14.6 on macOS 27.2 arm64. Observed installed packages match the saved evaluation environment: conllu 6.0.0; joblib 1.6.0; numpy 2.5.4; pandas 3.1.0; psutil 7.2.2; python-crfsuite 0.9.12; PyYAML 6.0.3; scikit-learn 1.9.1; scipy 1.18.1; sklearn-crfsuite 0.5.0; tokenize-uk 2.0.0. Core `uv.lock` SHA-256: `c6ec959c3b6c3137ebecfb74e25df5162bd876c1be8b40d6c579606989b319bb`.

Flair candidate: CPython 3.12, macOS arm64, Flair 0.15.1 in a separate environment. The [release metadata](https://pypi.org/pypi/flair/0.15.1/json) requires conllu below 5, conflicting with the core dependency. Do not install it into the core environment.

uv resolved 81 packages for that target without installing them. The exact resolved versions are below; the hashed resolver output remains a temporary preparation file (`/private/tmp/postag-flair-stage1-20261123-resolved.txt`), so stage 2 must persist a proper project-local lockfile before installation. Resolve using these pins, not an unconstrained latest version. Record the selected Python 3.12 patch and actual installed versions after installation. Python 3.12 was not installed during this step; uv used the available 3.14.6 interpreter for metadata work. Source builds are required for some dependencies (the wheels-only attempt failed on langdetect); installation and old-checkpoint compatibility are unverified. If setup fails, document any pin revisions before full-test inference.

| Package | Resolved version |
|---|---|
| `accelerate` | `1.16.0` |
| `anyio` | `4.16.0` |
| `attrs` | `26.1.0` |
| `beautifulsoup4` | `4.15.0` |
| `bioc` | `2.1` |
| `boto3` | `1.44.9` |
| `botocore` | `1.44.9` |
| `certifi` | `2026.11.20` |
| `charset-normalizer` | `3.5.3` |
| `click` | `8.5.0` |
| `cloudpickle` | `3.1.3` |
| `conllu` | `4.5.3` |
| `contourpy` | `1.4.0` |
| `cycler` | `0.12.1` |
| `deprecated` | `3.0.1` |
| `docopt` | `0.6.2` |
| `filelock` | `4.3.0` |
| `flair` | `0.15.1` |
| `fonttools` | `4.68.0` |
| `fsspec` | `2026.9.0` |
| `ftfy` | `6.3.1` |
| `gdown` | `6.5.2` |
| `h11` | `0.16.0` |
| `hf-xet` | `1.8.0` |
| `httpcore` | `1.0.9` |
| `httpx` | `0.28.1` |
| `huggingface-hub` | `0.36.2` |
| `idna` | `3.20` |
| `intervaltree` | `3.2.1` |
| `jinja2` | `3.1.6` |
| `jmespath` | `1.1.0` |
| `joblib` | `1.6.0` |
| `jsonlines` | `4.0.0` |
| `kiwisolver` | `1.5.1` |
| `langdetect` | `1.0.9` |
| `lxml` | `6.1.3` |
| `markupsafe` | `3.0.4` |
| `matplotlib` | `3.11.2` |
| `more-itertools` | `11.2.1` |
| `mpld3` | `0.5.12` |
| `mpmath` | `1.3.0` |
| `narwhals` | `2.29.0` |
| `networkx` | `3.7` |
| `numpy` | `2.5.5` |
| `packaging` | `26.3` |
| `pillow` | `13.0.0` |
| `pptree` | `3.1` |
| `protobuf` | `7.36.2` |
| `psutil` | `7.2.2` |
| `pyparsing` | `3.3.3` |
| `pysocks` | `1.7.1` |
| `python-dateutil` | `2.9.0.post0` |
| `pytorch-revgrad` | `0.2.0` |
| `pyyaml` | `6.0.4` |
| `regex` | `2026.11.19` |
| `requests` | `2.34.2` |
| `s3transfer` | `0.19.3` |
| `safetensors` | `0.8.0` |
| `scikit-learn` | `1.9.1` |
| `scipy` | `1.18.1` |
| `segtok` | `1.5.11` |
| `sentencepiece` | `0.2.3` |
| `setuptools` | `81.0.0` |
| `six` | `1.17.0` |
| `sortedcontainers` | `2.4.0` |
| `soupsieve` | `4.1.3` |
| `sqlitedict` | `2.1.0` |
| `sympy` | `1.14.0` |
| `tabulate` | `0.10.0` |
| `tenacity` | `9.1.4` |
| `threadpoolctl` | `3.8.0` |
| `tokenizers` | `0.22.2` |
| `torch` | `2.11.0` |
| `tqdm` | `4.70.1` |
| `transformer-smaller-training-vocab` | `0.4.2` |
| `transformers` | `4.57.6` |
| `typing-extensions` | `4.16.0` |
| `urllib3` | `2.8.0` |
| `wcwidth` | `0.9.5` |
| `wikipedia-api` | `0.16.0` |
| `wrapt` | `2.5.2` |

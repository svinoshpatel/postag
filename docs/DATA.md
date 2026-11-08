# Gold corpus: provenance and split statistics

## Dataset and revision

The project uses [UD Ukrainian-IU](https://github.com/UniversalDependencies/UD_Ukrainian-IU), developed by the Institute for Ukrainian. The files were imported on **2026-11-07** from the existing local checkout `UD_Ukrainian-IU`.

- Exact commit: [`bcb3e6bd53a68cf1c680528ee86f0f6102d5085e`](https://github.com/UniversalDependencies/UD_Ukrainian-IU/commit/bcb3e6bd53a68cf1c680528ee86f0f6102d5085e).
- Git description: `r2.17-1-gbcb3e6b` (one commit after tag `r2.17`, not the exact tagged release).
- Commit subject: `Fixed obl-should-be-nmod.`
- License: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Retain attribution to the corpus creators and observe its non-commercial/share-alike terms when distributing data or derivatives. See upstream README and license for details.

All three source files matched their committed Git blobs before import. At the user's explicit request, the files were moved out of that checkout and renamed in this project. Only paths changed: bytes, annotations, sentence order and official split membership were preserved. The sibling checkout consequently shows the source files as deleted; its Git history remains available.

## Split and overall statistics

The upstream README describes a manual, approximately **75% training / 10% development / 15% test** split, balancing genre and complexity. Unequal sizes are intentional. Its summary table is older than this snapshot; the counts below were measured from the imported bytes.

| Project file | Upstream file | Sentences | Integer-word tokens | Token share | Bytes |
|---|---|---:|---:|---:|---:|
| `data/raw/gold/train_gold.conllu` | `uk_iu-ud-train.conllu` | 5,521 | 92,927 | 75.70% | 13,165,577 |
| `data/raw/gold/val_gold.conllu` | `uk_iu-ud-dev.conllu` | 673 | 12,606 | 10.27% | 1,815,776 |
| `data/raw/gold/test_gold.conllu` | `uk_iu-ud-test.conllu` | 898 | 17,217 | 14.03% | 2,506,721 |
| **Total** | | **7,092** | **122,750** | **100%** | **17,488,074** |

Sentences were counted from `# sent_id =` comments. Tokens count positive integer-ID syntactic-word rows, including punctuation; multiword-token range rows and decimal empty nodes are excluded. These are structural counts, not label-distribution analysis or model evaluation.

Use training to teach the model, validation to select settings, and test only for the frozen final comparison. **Do not merge and randomly repartition these files.** The upstream README notes that some large documents span splits: this benchmark is not a guarantee of entirely unseen documents/authors. Literature source separation and tokenizer compatibility remain separate checks; import alone does not complete corpus readiness. See [PLAN.md](../PLAN.md#corpus-readiness-and-experiment-gate) and the authoritative [gold contract](ARCH.md#gold-conll-u-input-contract).

## Content checksums

SHA-256 was checked before and after relocation. Preserve these original files unchanged.

| Project filename | SHA-256 |
|---|---|
| `train_gold.conllu` | `ded6560c066765e3d8b7aad5f3e5bfd63494b6fb26f521c0019cae56bbecdab4` |
| `val_gold.conllu` | `fc68644aeb86766935f1c3aa0e8baf42cc6325690803631e81e17ed8db79f436` |
| `test_gold.conllu` | `5538dec31c89b0cd0e5141d8a9c6bdc0099103eab3c5c6b9078ab95e67be1286` |

## Configuration

Use these paths in the `data` section of your experiment YAML (see [README](../README.md#create-experimentyml) for the other settings):

```yaml
data:
  train_gold: data/raw/gold/train_gold.conllu
  val_gold: data/raw/gold/val_gold.conllu
  test_gold: data/raw/gold/test_gold.conllu
  ud_release: "r2.17-1-gbcb3e6b"
  literature_dir: data/raw/literature
  source_encoding: utf-8
```

The release string identifies this snapshot; exact commit and file checksums above disambiguate it. The pipeline also records input checksums automatically for each run. Gold is UTF-8; `source_encoding` controls literature decoding and must match the prepared books.

## Readiness findings (2026-11-07)

This inspection used the existing `experiment.yml` without changing it. It enables the 14-category `FUNC` mapping, not the default 17-category task. No fitting, prediction scoring, or test-label interpretation was performed.

### Input integrity and decoding

All three gold checksums still match the import table. The production label-free gold parser consumed all 5,521 training, 673 validation and 898 test sentences. The labeled record parser also consumed all training and validation records with the configured mapping; test annotations remain reserved for final evaluation.

All **200 literature files (97,125,325 bytes)** passed complete strict UTF-8 decoding. Header samples show readable Ukrainian despite garbled filenames; no encoding conversion is needed on this evidence. This is not a complete language/content-quality or rights audit.

### Training-only tokenizer compatibility

Reconstructed all 5,521 training sentences from surface rows and spacing metadata, then applied the production adapter (version 1, tokenize-uk 2.0.0). Reconstructed text matched the supplied training text in every case. Comparing flattened adapter forms against integer-word gold forms:

- 4,997 sentences have identical word sequences (90.51%).
- 524 differ (9.49%); 45 training sentences contain multiword-token rows, whose surface forms are not expanded by the adapter.
- 45 sentences are split into a number of raw sentences other than one. This count is separate from word-sequence agreement and must not be added to the mismatch count.
- Examples include gold `все-таки`, `по-моєму`, and `З-під` versus separate hyphen tokens; gold `?!` or `!..` versus separate punctuation tokens.

These are measured preprocessing differences, not tagging errors. Gold evaluation retains official gold boundaries; pseudo-labeling and raw inference use the adapter. The architectural policy deliberately splits hyphens and does not expand multiword tokens, so fixture success never implied exact official-tokenizer compatibility. Record this limitation in any experiment interpretation; no tokenizer changes were made or tuned using held-out data.

### Confirmed held-out source conflict — blocks current CLI experiment

The test file's label-free document metadata identifies **Микола Хвильовий, “Камо грядеши?”**. The literature file **`data/raw/literature/ä†¨Æ £‡Ô§•Ë®.txt`** starts with the same author and the title “Камо грядеши”. This is positive whole-source evidence, not an inference from its filename.

Exclude that entire literature source from pseudo-labeling. Automatic exact-sentence overlap filtering is insufficient: other sentences from the same work would still enter training. The current CLI does not accept known-source rules in YAML; the library supports `KnownSourceExclusion` through `develop(..., known_source_exclusions=...)`. Alternatively, preserve old inputs separately and install the prepared eligible inputs at `data/raw/literature/`; the current loader requires that exact configured directory. No files were excluded or copied during this inspection.

A normalized title search across all 200 sampled headers found this one match; absence of other matches does not establish source separation for the other files, incomplete headers, collections, or revised titles. A complete literature provenance inventory remains unresolved. Corpus readiness must remain unchecked until the known conflict is handled and remaining source limitations are resolved or explicitly accepted within the experiment design.

### Complete label-free literature scan

The production contamination reader completed over all 200 files with the current limits and **no explicit source-exclusion rules**. Its provisional eligible pool contains **502,137 sentences / 6,651,749 tokens**, before confidence filtering or sampling. This pool is not training-approved because the source conflict above was not excluded.

| Exclusion reason | Events |
|---|---:|
| Exact gold-text overlap (all splits combined) | 2,164 |
| Known training multiword-token patterns | 5,418 |
| Duplicate literature sentences | 20,257 |
| Paragraph character limit | 61 |
| Sentence character limit | 3 |
| Sentence token limit | 20 |

The scan reports **20,612,669 excluded characters** across its exclusion accounting. Large, poorly paragraph-separated books can lose substantial text under the 65,536-character paragraph limit; valid UTF-8 alone does not mean every book contributes usable sentences. Do not silently remove size safeguards or assume all input text will be used. Review text formatting in separate derived copies before deciding whether to change preparation or limits.

Machine-readable audit evidence is in the local generated directory `reports/readiness-cdc7797129f242ed91588ac755847715/`; its fresh SQLite index is under the matching `data/interim/` directory. These are inspection artifacts, not completed development/evaluation outputs. The scan used unmonitored library APIs and therefore does not validate peak memory or production monitoring. All 203 input checksums were rechecked after the inspection and remained unchanged.


## UberText 2.0 replacement (2026-11-07)

The user clarified that the goal is general semi-supervised POS tagging, not a fiction-only study, and requested replacement with untagged UberText. The active `data/raw/literature/` now holds **1,487 untagged UTF-8 text blocks (14,744,217 bytes)**: **496 news, 492 Wikipedia, 499 court**. The historical config field name does not restrict text genre. Existing `experiment.yml` still uses the required `data/raw/literature` path and retains all other settings, including FUNC mapping.

The old 200 books were moved, with before/after checksum verification, to `data/raw/literature_original_20261107/`. Neither old book bytes nor gold bytes were modified. The old book-specific source conflict is no longer in the active pool. Earlier readiness findings above describe the historical book input, not this replacement.

### Download and preparation provenance

Source: [UberText 2.0 official downloads](https://lang.org.ua/en/ubertext/), **cleansed, untagged, untokenized text-only** exports. No upstream POS labels, lemmas, or tagger predictions are consumed. Citation: Dmytro Chaplynskyi (2023), [Introducing UberText 2.0: A Corpus of Modern Ukrainian at Scale](https://aclanthology.org/2023.unlp-1.1/).

For each genre, downloaded the first **8,388,608 compressed bytes** from:

```text
https://lang.org.ua/static/downloads/ubertext2.0/news/cleansed/ubertext.news.filter_rus_gcld+short.text_only.txt.bz2
https://lang.org.ua/static/downloads/ubertext2.0/wikipedia/cleansed/ubertext.wikipedia.filter_rus_gcld+short.text_only.txt.bz2
https://lang.org.ua/static/downloads/ubertext2.0/court/cleansed/ubertext.court.filter_rus_gcld+short.text_only.txt.bz2
```

These saved files are explicitly **compressed prefixes, not complete archives**. Partial BZip2 decompression checks decoded blocks, but does not verify the full archive trailer/checksum. Selected from the first 500 separator-delimited blocks per prefix, discarded the incomplete final block and empty/star-only blocks, and preserved retained text/paragraphs as UTF-8. This is a bounded convenience subset in source order, not a random or representative sample of all UberText. Genres have similar block counts, not equal token counts.

Important correction from initial inspection: four-newline export separators can occur inside a document. A block is therefore **not guaranteed to be a complete article, Wikipedia page or court decision**. Numeric filenames identify genre and export block index, not author/work identity. Claims of complete-document sampling or complete source metadata in intermediate preparation manifests must not be inferred from their field names.

Saved evidence under ignored `data/raw/ubertext_downloads/`:

- Three `*.cleansed.prefix-8MiB.bz2` compressed prefixes, with source URLs and hashes in `mixed_20261107_v2_manifest.json`.
- `mixed_20261107_v2_manifest.json`: selected block indices, first-line titles where present, exclusions and exact prepared hashes. Its historical `document` terminology means export blocks, as corrected above.
- `verified_subset_manifest.json`: final retained-file SHA-256/byte inventory and conservative overlap-check policy.

Prepared copies are under ignored `data/processed/ubertext2_mixed_20261107_verified/`; identical contents were installed at the required raw input path. Incomplete exploratory preparation directories are not active input or completed pipeline runs. Downloaded text rights and reuse conditions remain those of UberText and its underlying sources; the paper's publication license is not a blanket license for every source text.

### Verification and limits

All retained files passed strict UTF-8 decoding and exact SHA-256 checks. Preparation excluded 8 candidate blocks with held-out title or exact adapter-sentence matches (news 1, Wikipedia 6, court 1). A second conservative check searched all remaining blocks for any contiguous sequence of 12 lowercase words shared with validation/test surface text, ignoring punctuation; no additional matches were found. Only label-free held-out text/metadata was used.

These checks reduce known overlap, but do **not** prove whole-source independence: the text-only export lacks original URLs/author/date metadata, and retained fragments can belong to an excluded source. This is a remaining experimental limitation/blocker under the strict source-readiness gate, not a certified clean benchmark pool. Changing corpus does not repair the previously measured tokenizer differences. No model was trained or evaluated during replacement.

The final active-path production-reader audit completed: **41,968 eligible sentences / 1,174,733 tokens** before confidence/sampling. It excluded 8,402 duplicate sentences, 76 training-derived MWT matches, one exact gold overlap, 3 oversized paragraphs and 97 oversized-token sentences (no sentence-character exclusions). This includes gold-training overlaps, not only held-out text. Excluded characters total 1,272,636 across reasons. Evidence: local `reports/ubertext-final-readiness-3433c6b560914a83bdca2639b05977da/contamination.json`; fresh index under the same `data/interim/` ID. Final hashes of all active inputs were reverified. This unmonitored reader audit does not certify production RSS monitoring or source independence.

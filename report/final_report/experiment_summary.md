# Experiment inventory and evidence guide

[Paper](final_report.pdf) · [Source](main.tex) · [Revision and verification](REPORT_ENHANCEMENT_SUMMARY.md) · [Reproduction guide](../../README.md)

All paths below start at the repository root. M denotes movies, H hotels. Arrows point from the training source to the test domain. Scores are test Macro F1 on a 0–1 scale unless labeled validation. Differences in percentage points (pp) use unrounded scores.

## What ran

| Stage | Unit counted | Primary evidence |
|---|---|---|
| Data | 65,000 raw rows, 64,383 retained, six partitions | `results/eda/tables/word_statistics.csv`, `results/preprocessing/data_removal_summary.csv`, `split_summary.csv` and `saved_dataset_leakage_validation.csv` in the preprocessing directory |
| LR | Two initial validation references, 30 grid + 3 refinement settings per source, two selected models tested on both domains | `results/baseline/tables/complete_hyperparameter_search.csv`, `initial_vs_optimized_validation.csv`, `final_baseline_test_results.csv` |
| Initial LSTM | Two fitted source classifiers, four evaluations | `results/lstm/tables/all_lstm_test_results.csv` and `results/lstm/predictions/` |
| Tuning | 37 trial records per source, including finalist seed runs. Two selected checkpoints, four test evaluations | `results/lstm_tuning/{movie,hotel}/metadata/` under `trials/` and `selection.json`, plus `tables/test.csv` |
| Adaptation | 50 trial histories per direction including screening, 42 selected runs per direction evaluated on source and target | `results/domain_adaptation/{movie_to_hotel,hotel_to_movie}/` under `histories/`, `metadata/trial_*.json`, `tables/stage_*.csv`, `tables/evaluation.csv` and `predictions/` |
| Synthesis | 168 adaptation prediction files + 12 direct evaluations = 180 evaluation rows. Four recovered LR prediction sets are external | `results/comprehensive_analysis/tables/model_comparison.csv`, `metadata/lr_recovery.json` and `metadata/comparisons.csv` |
| Qualitative | 60 unique direction/ID pairs, 30 in each direction | `results/comprehensive_analysis/error_analysis/sampling_counts.csv` and `results/qualitative_analysis/qualitative_annotations_no_text.csv` |

The 42 runs per direction comprise 18 full, 18 scratch, three head-only and three partial runs. The 10% trials recur across stages. Summing stage table lengths double-counts reused trials. Each evaluated run contributed two prediction files. The target-only reference comes from the other domain’s independently selected in-domain model.

**Planned only.** No equal-size source control, additional review domains, independent double annotation or agreement estimate was found. Supervised fine-tuning, tentative in the progress report, was completed.

## Data and settings

| Domain | Raw | Train | Validation | Test | Processed negative / positive |
|---|---:|---:|---:|---:|---:|
| Movie | 53,400 | 42,576 | 5,322 | 5,323 | 26,633 / 26,588 |
| Hotel | 11,600 | 8,929 | 1,116 | 1,117 | 5,639 / 5,523 |

`src/preprocessing.py`, `data_quality.py` and `data_splitting.py` implement Turkish casing, masking, ordered filtering and label-stratified splitting. The preparatory 256-token value in `configs/preprocessing_config.json` differs from both actual training lengths below. See `configs/*lstm*config.json`, `src/models.py` and `src/lstm_tuning.py`.

| LSTM | Vocabulary | Length | Embedding | Units | Dropout | Adam rate | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial, either | 50,000 | 128 | 128 | 64 | 0.3 | 0.001 | 6,449,473 |
| Movie tuned | 50,000 | 512 | 128 | 64 | 0.2 | 0.0005 | 6,449,473 |
| Hotel tuned | 30,000 | 512 | 64 | 32 | 0.5 | 0.001 | 1,932,449 |

Batch 64, maximum 15 epochs, validation-loss patience three, binary cross-entropy and a strict positive decision at sigmoid probability > 0.5. A tie is negative. LR used the classifier’s predictions, verified against the same strict comparison during recovery. Three finalists used mean validation Macro F1 across seeds 42, 123 and 2026. Selected seed-42 IDs were `83b5a3094ae3d753d762-42` and `eba492d6bb1d7c86bf89-42`.

LR used whitespace TF-IDF, minimum document frequency 2, sublinear TF, smoothed IDF, L2 normalization and L-BFGS. Initial C = 1 with 50k unigram/bigram features. Selected C = 10 for both. Movie retained those features and Hotel used 20k unigrams. **Validation** Macro F1 changed from 0.896646 to 0.905669 and 0.956978 to 0.963255, respectively. See `configs/baseline*json` and `src/model_selection.py`.

## Direct test scores and gaps

| Scenario | Initial LSTM | Tuned LSTM | Tuned LR |
|---|---:|---:|---:|
| M → M | 0.896005 | 0.898522 | 0.902685 |
| M → H | 0.869616 | 0.854065 | 0.871104 |
| H → M | 0.656589 | 0.701849 | 0.718176 |
| H → H | 0.943553 | 0.949859 | 0.952542 |
| M → H gap (pp) | 2.64 | 4.45 | 3.16 |
| H → M gap (pp) | 28.70 | 24.80 | 23.44 |

Unless otherwise stated, the remaining CSV names refer to [the comprehensive tables](../../results/comprehensive_analysis/tables/). `transfer_gaps.csv` subtracts zero-shot from in-domain performance for each source. `tuning_changes.csv` subtracts initial from optimized scores. The smaller hotel model gained 4.53 pp on movies. Movie tuning lost 1.56 pp on hotels.

## Supervised target performance

Each run restarted independently. `src/domain_adaptation.py` and `configs/domain_adaptation_config.json` define the nested subsets and fixed validation protocol. The 10% selected rates for head, partial, full and scratch were 0.0005 throughout M → H and 0.00001, 0.0005, 0.0005 and 0.001 for H → M. See `tables/stage_B.csv` and `tables/stage_D.csv` in each direction. Head-only and partial target means at 10% were 0.860395 and 0.894214 on hotels, 0.701476 and 0.718496 on movies.

| Fraction | H train | M → H full | Scratch | M train | H → M full | Scratch |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 89 | 0.884288 | 0.631066 | 426 | 0.736535 | 0.688224 |
| 5% | 446 | 0.910120 | 0.896669 | 2,129 | 0.797532 | 0.781455 |
| 10% | 893 | 0.917472 | 0.909276 | 4,258 | 0.820505 | 0.823127 |
| 25% | 2,232 | 0.925627 | 0.927450 | 10,644 | 0.843339 | 0.847948 |
| 50% | 4,465 | 0.940268 | 0.933452 | 21,288 | 0.857973 | 0.861120 |
| 100% | 8,929 | 0.941176 | 0.940009 | 42,576 | 0.867309 | 0.870703 |

`adaptation_summary.csv` gives three-seed means and SDs by test domain. Fixed validation adds 1,116 hotel or 5,322 movie labels. Matched scratch used random weights with source token IDs and architecture. At 1%, full minus scratch averaged +25.32 and +4.83 pp.

| Full updates | M → H | H → M |
|---|---:|---:|
| 10% adaptation gain, adapted target minus zero-shot (pp) | +6.34 | +11.87 |
| 10% transfer gain, adapted target minus scratch (pp) | +0.82 | −0.26 |
| 10% forgetting, original minus adapted source (pp) | 1.44 | 1.53 |
| 10% retention, adapted / original source | 98.40% | 98.39% |
| 100% retention | 97.13% | 95.58% |

See `transfer_and_retention.csv` for each seed and `gain_summary.csv` for means. In `training_efficiency.csv` select the target domain and average the three 10% rows per method. Incremental full versus scratch seconds were 11.90 versus 25.33 on hotels and 24.37 versus 24.32 on movies. Adding the selected source fit yields 64.25 and 43.09 seconds for transfer. Search and end-to-end costs are excluded.

## Diagnostics and inference

- `verified_oov.csv` counts unknown tokens over eligible nonpadding tokens after truncation. Test rates were 25.26% and 34.19%. In `associations.csv` the zero-shot Spearman correlations of errors with OOV were 0.023 and 0.046, with pre-truncation length −0.110 and −0.002.
- `confidence.csv` and `calibration_bins.csv` report mean squared positive-probability error (Brier) and bin-weighted absolute top-confidence versus accuracy differences (ECE). At seed 42, 10% full updates reduced ECE from 0.0348 to 0.0278 and 0.1218 to 0.0310.
- [Paired tests](../../results/comprehensive_analysis/tables/agreement_mcnemar_bootstrap_holm.csv) use A minus B. Exact two-sided McNemar tests use discordant correctness. Holm rejected 10 of 26 at 0.05. The remaining 16 provide no equivalence guarantee. Seed-42 results favored full over zero-shot at 10% (C05, C18, B wins), full over scratch at 1% (D06, D19), and full over head and partial at 10% (E12, E13, E25, E26). H → M favored tuned over initial LSTM (B17, B wins) and tuned LR over tuned LSTM (A16).
- Individual 95% percentile intervals from 5,000 label-stratified paired resamples describe Macro F1, without multiple-comparison or training-variability adjustment. D06 and D19 were +24.05 [21.14, 27.03] and +7.02 [5.55, 8.51] pp. These are seed-42 effects.
- [Category counts](../../results/qualitative_analysis/qualitative_category_counts.csv) give 18 mixed sentiment cases and six possible label ambiguities. Each direction contributed ten fixed, ten new and ten persistent errors. The CSV retains the initial AI-assisted draft status. The researcher separately confirmed the six possible ambiguities. The other 54 lack systematic human verification. Labels were preserved. Frequencies cannot establish causes or population rates.

## Limits on interpretation

Results are exploratory and post hoc on previously inspected tests. Two domains, unequal source sizes, different capacities, frozen source vocabularies, full labeled validation and three adaptation seeds limit generalization. Runtime versions differ across stages. Saved LR artifacts reproduced aggregate classification metrics. Missing Day 4 hashes prevent verification of historical per-review identity. Initial LSTM checkpoint provenance is also limited. See [recorded limitations](../../results/comprehensive_analysis/metadata/limitations.json) and Sections VII–IX of the paper.

**Recovery environment.** The exact verification dictionary matched with pandas 2.2.3. With pandas 3.1.2 the in-domain historical scores differed at the last decimal place (maximum absolute difference 1.11 × 10⁻¹⁶). Both environments reproduced all confusion counts and passed the seven-metric tolerance checks. Only the former passed strict saved LR reuse. No historical artifact was edited.

## Evidence for the expanded paper

### Dataset and representation

[Raw EDA](../../results/eda/tables/) includes missing fields, class counts in the plots, word lengths, vocabulary sizes and overlap. The raw counts of duplicate rows beyond the first were 128 for movies and 411 for hotels. After cleaning these became 170 and 433 within domains. [Sequential removals](../../results/preprocessing/data_removal_summary.csv) were 0 empty or placeholder-only, 27 conflicting, 15 overlapping and 575 remaining duplicate rows. Overlap and conflict removal precede deduplication, so the earlier duplicate totals cannot be subtracted again. The [15 partition comparisons](../../results/preprocessing/saved_dataset_leakage_validation.csv) found zero shared IDs and zero exact cleaned reviews. Near matches remain possible.

The [coverage table](../../results/preprocessing/training_sequence_coverage.csv) gives truncation at 128 and 512 tokens. Movie rates fell from 2.33% to 0.08% and hotel rates from 17.66% to 0.64%. These are cleaned training lengths. The EDA word counts describe unfiltered text. The initial and selected LSTMs reached their configured caps. Subtract padding ID 0 and unknown ID 1 to obtain 49,998 lexical entries at 50k and 29,998 at 30k. A 100k hotel candidate used 87,697 total indices. Model vocabularies use training text only.

[Movie selection](../../results/lstm_tuning/movie/metadata/selection.json) and [hotel selection](../../results/lstm_tuning/hotel/metadata/selection.json) aggregate the three finalists. Each source has 31 distinct trials at seed 42 and three each at 123 and 2026. The hotel single-seed stage selected dropout 0.3 before the three-seed comparison chose 0.5. The validation winners averaged 0.896763 on movies and 0.954897 on hotels. See Tables V–VI. For Table IX, the four recovered LR rows use archived classification metrics and prediction-derived weighted F1 and ROC-AUC. The [per-class scores](../../results/comprehensive_analysis/tables/per_class.csv) complement the positive-class columns.

### Fine-tuning and labeled data

| Strategy | Trainable movie / hotel parameters | M → H validation | M → H test ± SD | H → M validation | H → M test ± SD |
|---|---:|---:|---:|---:|---:|
| Head only | 65 / 33 | 0.854756 | 0.860395 ± 0.00107 | 0.700612 | 0.701476 ± 0.00019 |
| Partial | 49,473 / 12,449 | 0.889725 | 0.894214 ± 0.00244 | 0.719339 | 0.718496 ± 0.00181 |
| Full | 6,449,473 / 1,932,449 | 0.914503 | 0.917472 ± 0.00945 | 0.819146 | 0.820505 ± 0.00130 |
| Matched scratch | 6,449,473 / 1,932,449 | 0.922629 | 0.909276 ± 0.01577 | 0.820371 | 0.823127 ± 0.00716 |

All values use 10% training data and three seeds. Validation comes from `strategies.csv` and the 10% scratch rows in `stage_D.csv` in the [movie-source](../../results/domain_adaptation/movie_to_hotel/tables/) and [hotel-source](../../results/domain_adaptation/hotel_to_movie/tables/) folders. Full led the three fine-tuning strategies. Scratch had its own rate screen. The full and scratch subset fingerprints agreed for all 36 direction, seed and ratio combinations. Both retain source token IDs. Full updates the embedding table and begins with source weights. Scratch begins with random weights. Rates and early stopping can differ. This comparison does not isolate weight initialization perfectly.

For the [summary with SDs](../../results/comprehensive_analysis/tables/adaptation_summary.csv), select the destination domain in each direction. The [efficiency thresholds](../../results/comprehensive_analysis/tables/efficiency_thresholds.csv) use full fine-tuning's own 100% target-training mean as denominator. The first observed fractions achieving 90%, 95%, 99% and 100% were 1%, 5%, 50%, 100% for M → H and 5%, 25%, 100%, 100% for H → M. The independent target-only models instead used their own representation, architecture search and complete target training set.

### Errors and confidence

| Full test transition at seed 42, 10% FT | M → H | H → M |
|---|---:|---:|
| Zero-shot TN, FP, FN, TP | 540, 24, 137, 416 | 1,884, 780, 807, 1,852 |
| Adapted TN, FP, FN, TP | 533, 31, 49, 504 | 2,136, 528, 420, 2,239 |
| Still correct | 938 | 3,545 |
| Fixed / new / persistent | 99 / 18 / 62 | 830 / 191 / 757 |
| Errors before → after | 161 → 80 | 1,587 → 948 |
| Net decrease relative to initial errors | 50.31% | 40.26% |
| Errors at confidence ≥ 0.90 before → after | 37 → 27 | 465 → 214 |

[Transitions](../../results/comprehensive_analysis/error_analysis/transitions.csv) correspond to C05 and C18. The zero-shot model is A, so only B correct means a fix. The [confidence table](../../results/comprehensive_analysis/tables/confidence.csv) and [bins](../../results/comprehensive_analysis/tables/calibration_bins.csv) distinguish Brier score from top-label ECE. Matched scratch attained lower ECE at 10% on both targets. OOV affected 97.14% of hotel reviews and 98.46% of movie reviews even though the fractions of unknown tokens were much smaller. [Error bins](../../results/comprehensive_analysis/tables/error_bins.csv) and [correlations](../../results/comprehensive_analysis/tables/associations.csv) give counts and individual 500-resample intervals for review-level associations.

The [full paired table](../../results/comprehensive_analysis/tables/agreement_mcnemar_bootstrap_holm.csv) contains all 26 effects. Table XV presents the ten adjusted accuracy rejections and three non-rejections. The 60 selected reviews have one primary category each. The six possible label ambiguities are distinct from the six ambiguous sentiment cases. All six possible label ambiguities were persistent errors. No independent second reviewer or agreement measurement was available. Full human verification is reserved for future publication.

### Supplementary figures and reproduction

The report uses original plots in place and editable [vector sources](figures/). Additional views include [length](../../results/comprehensive_analysis/figures/length_bin.png), [paired intervals](../../results/comprehensive_analysis/figures/paired_intervals.png), [timings](../../results/comprehensive_analysis/figures/seconds.png), [hotel confusion matrices](../../results/comprehensive_analysis/figures/confusion_movie_to_hotel.png), [movie confusion matrices](../../results/comprehensive_analysis/figures/confusion_hotel_to_movie.png) and the [original category chart](../../results/qualitative_analysis/qualitative_category_distribution.png).

For analysis with external artifacts, notebook 08 needs the corresponding inputs for the requested mode. The verified vocabulary path uses the six partition files in `data/processed/` and `models/movie_lstm_optimized.keras` plus `models/hotel_lstm_optimized.keras`. LR reuse requires matching local artifacts and a compatible environment. The [README](../../README.md) gives the notebook order, file paths and runtime differences. The PDF can be compiled without these external models or private data. Rebuild with Tectonic from `report/final_report/` inside the repository so relative figure paths resolve.

# Cross-Domain Sentiment Analysis of Turkish Reviews Using LSTM Networks

**Ayla Shamsi and Taha Bugra Kucukenez**

Artificial Intelligence course project · Department of Computer Engineering, Dokuz Eylul University, Izmir, Türkiye

A Turkish sentiment classifier trained on hotels lost far more performance on movies than a movie classifier lost on hotels. Tuned TF-IDF logistic regression (LR) led all four direct comparisons. Reusing LSTM weights helped most when only 1% of the target **training** partition was available.

## Classroom presentation

[Animated PowerPoint with Turkish speaker notes](report/presentation/final_presentation.pptx) · [Slide PDF](report/presentation/final_presentation.pdf) · [Instructor Q&A](report/presentation/instructor_qa.md)

The current presentation has 29 slides. Use the notes embedded in PowerPoint for this version. The [standalone script](report/presentation/speaker_notes.md), [preview](report/presentation/slide_preview.png) and [design review](report/presentation/review.md) cover the earlier 17-slide version.

## Project report

[Final report (PDF)](report/final_report/final_report.pdf) · [Editable LaTeX](report/final_report/main.tex) · [Evidence and experiment inventory](report/final_report/experiment_summary.md) · [Original submission checks](report/FINALIZATION_REPORT.md)

## Research questions

- How much does performance fall across domains, and does direction matter?
- Can a linear classifier compete with an LSTM? How does source tuning change model size and transfer?
- Which layers benefit from target supervision? When do source weights beat matched random initialization, and what happens to source performance?
- How do unfamiliar tokens, length and probability calibration relate to mistakes?

## Data and design

[Humir Sentiment Datasets](https://huggingface.co/datasets/Alaettin/Humir-Sentiment-Datasets) supplied 65,000 Turkish reviews. We preserved the original polarities (negative 0, positive 1). HTML cleanup, NFC normalization, contact masking and Turkish lowercasing preceded filtering. We removed 27 conflicting rows, 15 cross-domain overlaps and 575 duplicates. No exact cleaned text or review ID overlapped between the six new stratified partitions (seed 42).

| Domain | Raw | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Movie | 53,400 | 42,576 | 5,322 | 5,323 |
| Hotel | 11,600 | 8,929 | 1,116 | 1,117 |

Both models learned their vocabularies on source training text. We selected LR and LSTM settings on source validation data, then tested the same fitted classifier in-domain and on the other domain without updates. We subsequently compared head-only, partial and full supervised LSTM updates at 10%. Full updates and matched scratch training used six nested target training fractions per seed. Scratch kept the source architecture and vocabulary with randomly initialized weights. The independently optimized target-only reference learned a separate vocabulary.

## Results

**Test Macro F1 before adaptation** averages the two class F1 scores equally. Higher is better. Each row uses the same test partition across models.

| Training → test | Initial LSTM | Tuned LSTM | Tuned LR |
|---|---:|---:|---:|
| Movie → Movie | 0.896005 | 0.898522 | 0.902685 |
| Movie → Hotel | 0.869616 | 0.854065 | 0.871104 |
| Hotel → Movie | 0.656589 | 0.701849 | 0.718176 |
| Hotel → Hotel | 0.943553 | 0.949859 | 0.952542 |

The tuned LSTM lost **4.45 percentage points (pp)** from movies to hotels and **24.80 pp** in reverse. Tuning cut hotel parameters by 70.04% and improved Hotel → Movie by 4.53 pp. Movie → Hotel fell 1.56 pp.

<img src="results/comprehensive_analysis/figures/transfer_gap.png" width="540" alt="In-domain minus zero-shot Macro F1 by source. Every hotel-trained model lost more than 23 points.">

**Target supervision and weight reuse answer different questions.** At 10%, full updates improved on zero-shot by 6.34 pp on hotels and 11.87 pp on movies. Against matched scratch the same gains were +0.82 and −0.26 pp. Source retention was 98.40% and 98.39%, respectively.

![Three-seed target test curves for full tuning and matched scratch, with zero-shot and target-only references](results/comprehensive_analysis/figures/Macro_F1.png)

The panels use different scales. Error bars are standard deviations over seeds 42, 123 and 2026. At 1%, transfer gained **25.32 pp** with 89 hotel training examples and **4.83 pp** with 426 movie training examples. The full labeled validation sets (1,116 and 5,322) were additional at every ratio. Scratch led on movies from 10% onward.

## Review the evidence without running code

Start with [model comparisons](results/comprehensive_analysis/tables/model_comparison.csv), [three-seed means](results/comprehensive_analysis/tables/adaptation_summary.csv) and [gains and retention](results/comprehensive_analysis/tables/gain_summary.csv). For target scores in the means table, select the `domain` at the **end** of each `direction`. Source rows measure retention. The [executed analysis](notebooks/08_comprehensive_analysis_executed.ipynb) is a historical record.

[Paired results](results/comprehensive_analysis/tables/agreement_mcnemar_bootstrap_holm.csv) use seed 42. Ten of 26 exact two-sided McNemar tests on paired correctness passed Holm correction at 0.05. The other 16 do not demonstrate equivalence. Individual 95% intervals use 5,000 label-stratified paired bootstrap samples for Macro F1 differences, without multiplicity correction or retraining. For Hotel → Movie at 1% training data, full fine-tuning exceeded matched scratch by **7.02 pp** at seed 42 (D19, 95% bootstrap CI **[5.55, 8.51] pp**). The 4.83 pp above is the three-seed mean.

| Location | Contents |
|---|---|
| [configs](configs/) and [src](src/) | Search spaces, selected settings, data checks, model code, evaluation and recovery |
| [notebooks](notebooks/) and [tests](tests/) | Experiment entry points, historical runs and regression checks |
| [EDA](results/eda/), [preprocessing](results/preprocessing/) | Descriptive statistics, filtering and split audits |
| [Baseline](results/baseline/), [LSTM](results/lstm/), [tuning](results/lstm_tuning/) | Validation searches, histories, evaluation and prediction artifacts |
| [Adaptation](results/domain_adaptation/) and [analysis](results/comprehensive_analysis/) | Direction-specific trials, paired predictions, diagnostics and checksums |
| [Qualitative analysis](results/qualitative_analysis/) and [report](report/) | Text-free annotations, figures and submission materials |

## Environment and external files

A clone supports inspection. Raw and processed reviews, trained models, recovered LR prediction bundles and private annotation materials are excluded. No checkpoint download is bundled. Obtain permitted data and trusted matching artifacts separately or reproduce training in a separate workspace. Keep private reviews, credentials, serialized weights and local outputs out of Git.

Use a fresh Python 3.11 environment from the repository root. The baseline notebook recorded Python 3.11.0. [Direct dependencies](requirements.txt) and the [local lock](requirements-lock.txt) target TensorFlow 2.20.0. Colab tuning and adaptation recorded Python 3.13.18, TensorFlow 2.21.0, Keras 3.15.1 and Tesla T4. The lock does not recreate that runtime. LR joblib recovery checks for scikit-learn 1.9.1. The PowerShell example uses the standard per-user Python 3.11 path. Set `$python311` to your installation if different.

```powershell
$python311 = "$HOME\AppData\Local\Programs\Python\Python311\python.exe"
& $python311 --version
& $python311 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip check
python tests/check_environment.py
python -m jupyter lab
```

For **saved LR reuse**, use a separate environment with pandas 2.2.3. The local lock pins pandas 3.1.2, which changed parsed historical scores by up to 1.11 × 10⁻¹⁶ here and failed the exact provenance check. The existing recovery environment validated all four sets with Python 3.11, pandas 2.2.3, NumPy 2.4.6 and scikit-learn 1.9.1. In a fresh copy of the environment above, run `python -m pip install pandas==2.2.3` and `python -m pip check` before launching Jupyter. Keep the historical JSON and checksums intact.

The full synthetic suite (`python -m unittest discover -s tests -v`) includes model fitting. `python tests/verify_research.py` requires local partitions and trains a movie baseline. Neither command is needed to read results.

## Recompute analyses from saved predictions

Use a disposable clean checkout. Keep `results/lstm/`, `results/lstm_tuning/` and `results/domain_adaptation/` intact. Open [08](notebooks/08_comprehensive_analysis.ipynb) in a working copy. Match `BRANCH` and `EXPECTED_COMMIT` to the reviewed checkout. Colab requires a full commit SHA. Run the inventory and catalog checks first. Set `OUTPUT_DIR` to a fresh location such as `root / "results/predictions/day9_repeat"` with no adjacent ZIP. Leave `PRIVATE_TEXT = False`.

- Set `RUN_ANALYSIS` and `RUN_STATISTICS` to `True` for tables and paired tests. Inspect skipped comparisons. The clone alone lacks inputs for the full analysis.
- Point `STORAGE` at a project containing `data/processed/` for `USE_DATA`. For `USE_VOCABULARY`, also supply matching `models/movie_lstm_optimized.keras` and `models/hotel_lstm_optimized.keras`. Fingerprint failures require matching artifacts.
- For all LR pairs, use `USE_SAVED_LR` with matching `models/baseline/` joblib files for checksum verification and validated `results/predictions/day9_lr/` CSV/JSON pairs under `LR_STORAGE`. Alternatively, only for trusted local artifacts, use `RUN_LR_PREFLIGHT` and `TRUST_LR_ARTIFACTS` with the movie and hotel model/vectorizer joblib pairs under `models/baseline/`. After successful checks use `RECOVER_LR_PREDICTIONS` with an unused recovery destination. Keep reuse and recovery mutually exclusive.
- [09](notebooks/09_qualitative_analysis.ipynb) summarizes the existing text-free annotation CSV. Run only on a copy because it writes figures and counts.

## Reproduce experiments separately

Use fresh outputs throughout. The notebooks include checkout guards, Drive paths and historical branch settings. In disposable notebook copies set the reviewed branch and full commit, ensure the checked-out code matches, and keep writes away from the archived results. Colab uses `MyDrive/turkish-cross-domain-sentiment/`. Carry each stage’s matching exports into the corresponding paths consumed by the next stage. New fits can produce different hashes and scores.

1. Optional [00](notebooks/00_lstm_learning.ipynb) illustrates LSTM mechanics. [01](notebooks/01_data_exploration.ipynb) reads `data/raw/humir_sentiment.csv` or fetches the Humir train split if absent. Verify the raw counts and schema.
2. [02](notebooks/02_data_preprocessing.ipynb) defaults to verification. Set `EXPORT_PARTITIONS = True` only when all six output CSVs are absent under `data/processed/`. Check the split and overlap tables.
3. [03](notebooks/03_logistic_regression_baseline.ipynb) runs LR search and evaluation. [04](notebooks/04_lstm_movie.ipynb) and [05](notebooks/05_lstm_hotel.ipynb) run the initial LSTMs. Notebook 04 requires a Colab GPU. Replace the username placeholder in the working copy and check the clone URL and commit. Use Colab Secrets for `GITHUB_TOKEN` when cloning. Place the six CSVs under the Drive project’s `data/processed/`.
4. [06](notebooks/06_lstm_hyperparameter_tuning.ipynb) runs once per `SOURCE` (`Movie`, `Hotel`). Start with `RUN_MODE = 'new'` and `BUDGET = None`. Use `'resume'` only for compatible runs. Enable `EVALUATE_TESTS` after selection. Preserve optimized configs, model files and tuning metadata together.
5. [07](notebooks/07_domain_adaptation.ipynb) defaults to `MODE = 'smoke'`, which runs training tests regardless of the production budget. For verification alone, select `'preflight'`. For reproduction, use `'preflight'` before `'production'` for `movie_to_hotel` and `hotel_to_movie` separately. In production, `BUDGET = 0` prevents new fits. Allow 50 new fits per direction for a complete fresh run. Enable `EVALUATE_TEST` only after selection. Use the numbered source notebooks for reruns and keep `_executed` copies unchanged.
6. Follow the saved-prediction procedure above for 08 and 09. The existing annotations refer to the original prediction transitions only.

To rebuild the paper with Tectonic and its IEEEtran bundle, run from the root. The paper reads the TikZ sources in [figures](report/final_report/figures/) and the original plots in the results tree. The [report verification notes](report/final_report/REPORT_ENHANCEMENT_SUMMARY.md) describe the checks and remaining reference question.

```powershell
Set-Location report/final_report
tectonic main.tex
Copy-Item main.pdf final_report.pdf
```

## Scope and limitations

Two domains, unequal source sizes, different vocabulary caps and capacities prevent a causal attribution to domain alone. Equal-size source experiments and additional domains remain future work. Frozen vocabularies restrict adaptation. Review-level OOV associations were weak. Statistics were exploratory after earlier test inspection. Three adaptation seeds give limited evidence about training variability. Timing excludes full search costs and varies by runtime.

Recovered LR predictions reproduced historical aggregate classification scores, but Day 4 fingerprints are missing. Exact identity with historical per-review predictions cannot be established.

The exploratory analysis used AI-assisted initial annotations for 60 deterministically selected reviews, ten corrected, ten new and ten persistent errors per direction. The researcher checked and confirmed six cases of possible label ambiguity. The other 54 lack systematic human verification. No labels changed. Independent annotation and agreement assessment remain future work. Category counts describe only this sample.

# Cross-Domain Sentiment Analysis of Turkish Reviews Using LSTM Networks

## Project Overview

This project investigates the cross-domain generalization performance of Long Short-Term Memory (LSTM) networks on Turkish sentiment classification. The main objective is to evaluate how sentiment classification performance changes when a model trained on one review domain is tested on another.

The study focuses on Turkish movie and hotel reviews using the Humir Sentiment Datasets.

## Research Objectives

- Evaluate within-domain and cross-domain sentiment classification performance.
- Compare LSTM networks with a TF-IDF-based Logistic Regression baseline.
- Investigate the effect of unequal training dataset sizes.
- Analyze vocabulary differences, out-of-vocabulary rates, and review lengths.
- Evaluate domain generalization without target-domain fine-tuning.

## Dataset

[Humir Sentiment Datasets](https://huggingface.co/datasets/Alaettin/Humir-Sentiment-Datasets)

The initial study focuses on two review domains:

- Movie reviews
- Hotel reviews

Both domains contain positive and negative sentiment labels.

## Experimental Settings

| Experiment | Training Domain | Testing Domain |
|---|---|---|
| A | Movie | Movie |
| B | Movie | Hotel |
| C | Hotel | Hotel |
| D | Hotel | Movie |

## Models

- TF-IDF + Logistic Regression
- Long Short-Term Memory (LSTM)

## Evaluation Metrics

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix

## Technologies

Python, TensorFlow, Keras, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Hugging Face Datasets and Jupyter Notebook.

## Environment and verification

Create a virtual environment with a Python version supported by the pinned
dependencies. In PowerShell, run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python tests/check_environment.py
python -m unittest discover -s tests -v
python tests/verify_research.py
python -m jupyter lab
```

`requirements.txt` lists the direct dependencies. Use the lockfile to reproduce
the recorded experiment. The synthetic tests run without the HUMIR data.
The research verification requires the existing raw CSV and six processed
partitions. It checks filtering counts, exact row order, labels, text and ID
overlap, then trains and evaluates the Movie baseline on training and validation
only. It writes no datasets, models, or figures.

## Project architecture

| Location | Responsibility |
|---|---|
| `notebooks/` | Learning examples, experiment orchestration, interpretation, and plots |
| `configs/` | Preprocessing, split, LSTM preparation, and baseline experiment settings |
| `src/config.py`, `src/utils.py` | Repository paths, dataset identifier, and output directories |
| `src/data_loader.py` | Local CSV and JSON loading, validation, memory measurement, and feature/label selection |
| `src/preprocessing.py`, `src/data_quality.py` | Turkish text cleaning, contact masking, overlap checks, and ordered filtering |
| `src/data_splitting.py` | Label encoding, stratified partitions, and partition export and validation |
| `src/text_analysis.py` | Review lengths, token counts, vocabulary overlap, coverage, and n-grams |
| `src/baseline.py`, `src/evaluation.py` | Sparse TF-IDF, Logistic Regression, coefficients, and binary and macro metrics |
| `src/visualization.py` | Exploratory, coverage, confusion-matrix, and coefficient figures |
| `tests/` | Environment check, synthetic unit tests, and read-only research verification |
| `data/`, `models/`, `results/`, `report/` | Local datasets, optional model artifacts, analysis results, and reporting |

## Notebook workflow

1. `00_lstm_learning.ipynb` demonstrates LSTM mechanics on synthetic reviews.
2. `01_data_exploration.ipynb` reads `data/raw/humir_sentiment.csv`. If missing,
   it fetches the HUMIR training split and creates the local CSV. It outputs
   aggregate descriptive statistics and exploratory figures.
3. `02_data_preprocessing.ipynb` cleans and filters reviews, encodes Negative as 0
   and Positive as 1, and builds deterministic, stratified 80/10/10 partitions
   with seed 42. By default it verifies the existing CSVs. For a fresh local
   dataset, set `EXPORT_PARTITIONS = True` in the export cell when all six
   destinations are absent. The notebook reads settings from
   `configs/preprocessing_config.json`.
4. `03_logistic_regression_baseline.ipynb` starts with synthetic TF-IDF and
   Logistic Regression examples, then runs Movie training, validation, and
   coefficient analysis. The vectorizer fits on Movie training only and
   transforms validation using the fitted vocabulary. Baseline settings are
   in `configs/baseline_config.json`.

Start the notebooks from the repository root or the `notebooks/` directory.
Keep raw and processed reviews local. Committed analysis outputs should contain
aggregate results or synthetic examples.

## Project status and limitations

Day 4, Steps 1–9 are complete through Movie Logistic Regression validation and
coefficient analysis. Hotel Logistic Regression training and validation is the
next experimental step. Cross-domain evaluation and real-data LSTM experiments
are pending.

The experiment covers only movie and hotel reviews, with substantially fewer
hotel reviews. Leakage checks cover exact cleaned text and review IDs. Near
duplicates and paraphrases can still overlap. Contact masking follows the
existing pattern-based rules. Whitespace TF-IDF leaves punctuation and Turkish
word variants in the feature space. Movie validation alone provides no estimate
of Hotel or cross-domain performance.

## Academic Context

Artificial Intelligence Course Project

Department of Computer Engineering

Dokuz Eylül University, Türkiye

## Logistic Regression Baseline

Two independent TF-IDF and Logistic Regression classifiers were developed to investigate in-domain performance and zero-shot cross-domain sentiment classification.

### Experimental Results

| Training Domain | Test Domain | Accuracy | Macro F1 |
|---|---|---:|---:|
| Movie | Movie | 90.27% | 90.27% |
| Movie | Hotel | 87.20% | 87.11% |
| Hotel | Movie | 71.82% | 71.82% |
| Hotel | Hotel | 95.26% | 95.25% |

### Selected Hyperparameters

| Parameter | Movie | Hotel |
|---|---|---|
| C | 10.0 | 10.0 |
| N-gram range | (1, 2) | (1, 1) |
| Maximum features | 50,000 | 20,000 |

A total of 66 hyperparameter configurations were evaluated using source-domain validation partitions.

### Main Findings

- Both classifiers achieved strong in-domain performance.
- Cross-domain performance was asymmetric.
- The movie classifier demonstrated stronger transferability to the hotel domain.
- The hotel classifier experienced a larger performance drop when transferred to movie reviews.
- Vocabulary coverage and dataset size differences require further investigation.

### Development Progress

- [x] Environment setup and LSTM fundamentals
- [x] Dataset acquisition and exploratory analysis
- [x] Text preprocessing and dataset partitioning
- [x] Project modularization
- [x] TF-IDF and Logistic Regression baseline
- [x] Hyperparameter selection
- [x] In-domain and cross-domain baseline evaluation
- [x] Vocabulary and OOV analysis
- [ ] Movie LSTM
- [ ] Hotel LSTM
- [ ] Equal-size experiments
- [ ] Comparative error analysis
- [ ] Final research report

### Baseline Reproduction

Run `notebooks/03_logistic_regression_baseline.ipynb` using the configured Python environment after preparing the dataset partitions.

Experimental configurations are stored in `configs/`, reusable Python implementations in `src/`, and aggregate experimental results in `results/baseline/`.

Run automated tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

Run the original research regression verification:

```bash
python tests/verify_research.py
```
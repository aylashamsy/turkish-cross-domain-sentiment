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

## Installation

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the virtual environment before installing the dependencies.

## Project Status

Under development. Experimental results will be added after model training and evaluation.

## Academic Context

Artificial Intelligence Course Project

Department of Computer Engineering

Dokuz Eylül University, Türkiye
from pathlib import Path

# ==============================
# Project Paths
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
LOGS_DIR = RESULTS_DIR / "logs"

# ==============================
# Dataset Configuration
# ==============================

DATASET_NAME = "Alaettin/Humir-Sentiment-Datasets"

DOMAINS = ["movie", "hotel"]

RANDOM_SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

# ==============================
# Text Preprocessing
# ==============================

VOCAB_SIZE = 20_000
MAX_SEQUENCE_LENGTH = 200

PAD_TOKEN_ID = 0
OOV_TOKEN_ID = 1

# ==============================
# LSTM Hyperparameters
# ==============================

EMBEDDING_DIM = 128
LSTM_UNITS = 64
DROPOUT_RATE = 0.3

LEARNING_RATE = 0.001

BATCH_SIZE = 64
EPOCHS = 15

EARLY_STOPPING_PATIENCE = 3

CLASSIFICATION_THRESHOLD = 0.5

# ==============================
# Logistic Regression
# ==============================

TFIDF_MAX_FEATURES = 20_000
TFIDF_NGRAM_RANGE = (1, 2)

LR_MAX_ITER = 1000
LR_C = 1.0
from pathlib import Path

# ------------------------------------------------------------------
# Paths (relative to the project root, so they work locally and in Docker)
# ------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "SMSSpamCollection"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
VAL_CSV = PROCESSED_DIR / "val.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

# models/: only what is needed to USE a trained model
#   models/<experiment>/model.pt          trained weights
#   models/<experiment>/architecture.txt  layers + parameter counts
#   models/vectorizer.joblib              TF-IDF fitted on the training split
#                                         (needed to turn new text into numbers)
#   models/best_model.json                which experiment won on validation
MODELS_DIR = ROOT_DIR / "models"
VECTORIZER_FILE = MODELS_DIR / "vectorizer.joblib"
BEST_MODEL_FILE = MODELS_DIR / "best_model.json"

# result/: every result, chart and log
#   result/data/          exploration charts (raw and processed data)
#   result/<experiment>/  per-epoch history, loss/accuracy curves, validation metrics
#   result/summary/       comparison of all experiments + experiment log
#   result/test/          final test-set evaluation (Task 5)
RESULT_DIR = ROOT_DIR / "result"
DATA_FIGURES_DIR = RESULT_DIR / "data"
SUMMARY_DIR = RESULT_DIR / "summary"
TEST_RESULT_DIR = RESULT_DIR / "test"
EXPERIMENT_LOG = SUMMARY_DIR / "experiment_log.csv"

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
SEED = 42

# ------------------------------------------------------------------
# Data split: 70% train / 15% validation / 15% test (stratified)
# ------------------------------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

LABEL_MAP = {"ham": 0, "spam": 1}
CLASS_NAMES = ["ham", "spam"]

# ------------------------------------------------------------------
# Text features (TF-IDF). Fitted on the TRAINING split only.
# max_features decides the input size of the network.
# ------------------------------------------------------------------
TFIDF_PARAMS = {
    "lowercase": True,
    "max_features": 5000,
    "ngram_range": (1, 2),
}

# ------------------------------------------------------------------
# Target from Task 1: what we consider a "good" result on the test set
# ------------------------------------------------------------------
TARGET_ACCURACY = 0.95
TARGET_SPAM_F1 = 0.90

# Probability above which a message is classified as spam
THRESHOLD = 0.5

# ------------------------------------------------------------------
# Baseline hyperparameters
# ------------------------------------------------------------------
BASELINE = {
    "description": "Baseline: 2 hidden layers (512, 128), ReLU, dropout 0.5, Adam lr 0.001",
    "hidden_sizes": [512, 128],      # neurons per hidden layer (>= 2 layers)
    "activation": "relu",           # relu | sigmoid | tanh
    "dropout": 0.5,                 # dropout probability after each hidden layer
    "optimizer": "adam",            # adam | sgd
    "learning_rate": 0.001,
    "weight_decay": 0.0,            # L2 regularisation
    "batch_size": 64,
    "epochs": 20,
    "early_stopping_patience": None,  # None = train all epochs
}

# ------------------------------------------------------------------
# Experiments: each one copies the baseline and changes ONE thing.
# Add a new experiment by adding a new entry here; train.py picks it up.
# ------------------------------------------------------------------
EXPERIMENTS = {
    "baseline": BASELINE,

    # Experiment 1 - Regularisation: early stopping on validation loss.
    # Why: the baseline's validation loss rises after a few epochs (overfitting).
    "experiment1": {
        **BASELINE,
        "description": "Experiment 1: baseline + early stopping (patience 3 on validation loss)",
        "early_stopping_patience": 3,
    },

    # Experiment 2 - Model capacity: a smaller network.
    # Why: 2.6M parameters for 3.6k training messages is a lot; fewer
    # neurons may generalise better.
    "experiment2": {
        **BASELINE,
        "description": "Experiment 2: smaller network, hidden layers (128, 32) + early stopping (patience 3 on validation loss)", 
        "hidden_sizes": [128, 32],
        "early_stopping_patience": 3,
    },
}

# The best experiment is chosen on the VALIDATION set (never the test set),
# using this metric; ties are broken by the lower validation loss.
SELECTION_METRIC = "val_f1"

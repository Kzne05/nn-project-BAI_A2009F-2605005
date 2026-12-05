"""
Shared helpers used by train.py, test.py and predict.py.
"""
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config
from model import SpamMLP


def set_seed(seed=config.SEED):
    """Fix every random number generator so results can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def get_device():
    # CPU only keeps results identical between the train and test containers
    return torch.device("cpu")


def load_split(path):
    df = pd.read_csv(path, keep_default_na=False)
    return df["message"].astype(str).tolist(), df["label"].to_numpy(dtype=np.int64)


def to_tensor(sparse_matrix):
    return torch.tensor(sparse_matrix.toarray(), dtype=torch.float32)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


@torch.no_grad()
def predict_proba(model, features, batch_size=512):
    """Spam probability for every row of a (dense) feature tensor."""
    model.eval()
    probabilities = []
    for start in range(0, len(features), batch_size):
        logits = model(features[start:start + batch_size])
        probabilities.append(torch.sigmoid(logits))
    return torch.cat(probabilities).numpy()


def model_dir(name):
    """models/<experiment>/ : model.pt + architecture.txt"""
    return config.MODELS_DIR / name


def result_dir(name):
    """result/<experiment>/ : history, curves, validation metrics"""
    return config.RESULT_DIR / name


def best_experiment_name():
    if not config.BEST_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"{config.BEST_MODEL_FILE} not found. Run the training container first."
        )
    with open(config.BEST_MODEL_FILE) as f:
        return json.load(f)["best_experiment"]


def build_model(name, input_size):
    """Create an (untrained) SpamMLP with the settings of one experiment."""
    params = config.EXPERIMENTS[name]
    return SpamMLP(
        input_size=input_size,
        hidden_sizes=params["hidden_sizes"],
        activation=params["activation"],
        dropout=params["dropout"],
    )


def load_experiment(name):
    """Load the shared TF-IDF vectorizer and the trained model of one experiment.

    The architecture is rebuilt from config.EXPERIMENTS[name]; the input size
    is the vocabulary size of the saved vectorizer.
    """
    if name not in config.EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{name}'. Choose from {list(config.EXPERIMENTS)}")

    vectorizer = joblib.load(config.VECTORIZER_FILE)
    model = build_model(name, input_size=len(vectorizer.vocabulary_))

    state_dict = torch.load(model_dir(name) / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    return model, vectorizer, config.EXPERIMENTS[name]

import argparse
import copy
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import pandas as pd  
import torch  
import torch.nn as nn  
from sklearn.feature_extraction.text import TfidfVectorizer  
from torch.utils.data import DataLoader, TensorDataset  

import config  
from model import describe_model  
from utils import (  
    build_model,
    compute_metrics,
    load_split,
    model_dir,
    predict_proba,
    result_dir,
    set_seed,
    to_tensor,
)


def build_optimizer(name, parameters, learning_rate, weight_decay):
    if name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def run_epoch(model, loader, criterion, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for messages, labels in loader:
            logits = model(messages)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = (torch.sigmoid(logits) >= config.THRESHOLD).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def plot_curves(history, folder, name):
    epochs = history["epoch"]
    for metric, ylabel, filename in [
        ("loss", "Loss (BCE)", "loss_curve.png"),
        ("accuracy", "Accuracy", "accuracy_curve.png"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[f"train_{metric}"], label=f"Training {metric}")
        plt.plot(epochs, history[f"val_{metric}"], label=f"Validation {metric}")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"{name}: training and validation {metric}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(folder / filename, dpi=200)
        plt.close()


def train_experiment(name, params, data):
    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {name}")
    print(params["description"])
    print("=" * 60)

    set_seed(config.SEED)
    models_folder = model_dir(name)
    results_folder = result_dir(name)
    models_folder.mkdir(parents=True, exist_ok=True)
    results_folder.mkdir(parents=True, exist_ok=True)

    X_train, X_val = data["X_train"], data["X_val"]
    y_train = torch.tensor(data["train_y"], dtype=torch.float32)
    y_val = torch.tensor(data["val_y"], dtype=torch.float32)
    input_size = X_train.shape[1]

    generator = torch.Generator().manual_seed(config.SEED)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=params["batch_size"],
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=params["batch_size"])

    # ---- Model, loss, optimiser ----
    model = build_model(name, input_size)
    architecture, n_params = describe_model(model)
    print(architecture)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(
        params["optimizer"], model.parameters(), params["learning_rate"], params["weight_decay"]
    )

    # ---- Training loop (with optional early stopping) ----
    history = {k: [] for k in ["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"]}
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_without_improvement = 0
    patience = params["early_stopping_patience"]

    for epoch in range(1, params["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)

        for key, value in zip(history, [epoch, train_loss, val_loss, train_acc, val_acc]):
            history[key].append(value)

        print(
            f"Epoch {epoch:>2}/{params['epochs']}  "
            f"train loss {train_loss:.4f}  acc {train_acc:.4f}  |  "
            f"val loss {val_loss:.4f}  acc {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            if patience is not None:
                best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_without_improvement += 1

        if patience is not None and epochs_without_improvement >= patience:
            print(f"Early stopping: no improvement for {patience} epochs. "
                  f"Restoring weights from epoch {best_epoch}.")
            break

    # With early stopping keep the best epoch; otherwise keep the last epoch
    if patience is not None:
        model.load_state_dict(best_state)
    saved_epoch = best_epoch if patience is not None else history["epoch"][-1]

    # ---- Validation metrics of the saved model ----
    val_prob = predict_proba(model, X_val)
    val_pred = (val_prob >= config.THRESHOLD).astype(int)
    val_metrics = compute_metrics(data["val_y"], val_pred)
    val_loss_saved, _ = run_epoch(model, val_loader, criterion)
    print(
        f"Saved model (epoch {saved_epoch}) on validation: "
        f"acc {val_metrics['accuracy']:.4f}  precision {val_metrics['precision']:.4f}  "
        f"recall {val_metrics['recall']:.4f}  F1 {val_metrics['f1']:.4f}"
    )

    # ---- Save the model (models/) ----
    torch.save(model.state_dict(), models_folder / "model.pt")
    with open(models_folder / "architecture.txt", "w") as f:
        f.write(f"{name}: {params['description']}\n")
        f.write(f"Input size: {input_size} TF-IDF features\n\n")
        f.write(architecture + "\n")

    # ---- Save the results (result/<experiment>/) ----
    settings = dict(params)
    settings.update({"name": name, "input_size": input_size, "seed": config.SEED,
                     "tfidf": {k: list(v) if isinstance(v, tuple) else v
                               for k, v in config.TFIDF_PARAMS.items()}})
    with open(results_folder / "settings.json", "w") as f:
        json.dump(settings, f, indent=2)

    pd.DataFrame(history).to_csv(results_folder / "history.csv", index=False)
    plot_curves(history, results_folder, name)

    result = {
        "experiment": name,
        "description": params["description"],
        "hidden_sizes": str(params["hidden_sizes"]),
        "activation": params["activation"],
        "dropout": params["dropout"],
        "optimizer": params["optimizer"],
        "learning_rate": params["learning_rate"],
        "weight_decay": params["weight_decay"],
        "batch_size": params["batch_size"],
        "early_stopping_patience": patience,
        "parameters": n_params,
        "epochs_run": history["epoch"][-1],
        "saved_epoch": saved_epoch,
        "best_val_loss_epoch": best_epoch,
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_accuracy"][-1],
        "val_loss": val_loss_saved,
        "val_accuracy": val_metrics["accuracy"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],
    }
    with open(results_folder / "val_metrics.json", "w") as f:
        json.dump({**result, "val_confusion_matrix": val_metrics["confusion_matrix"]}, f, indent=2)

    return result, history


def plot_comparison():
    """result/summary/: one chart per metric with every experiment on it."""
    histories = {}
    for name in config.EXPERIMENTS:
        history_file = result_dir(name) / "history.csv"
        if history_file.exists():
            histories[name] = pd.read_csv(history_file)

    charts = [
        ("train_loss", "Training loss (BCE)", "train_loss_comparison.png"),
        ("val_loss", "Validation loss (BCE)", "val_loss_comparison.png"),
        ("train_accuracy", "Training accuracy", "train_accuracy_comparison.png"),
        ("val_accuracy", "Validation accuracy", "val_accuracy_comparison.png"),
    ]
    for column, ylabel, filename in charts:
        plt.figure(figsize=(8, 5))
        for name, history in histories.items():
            plt.plot(history["epoch"], history[column], label=name)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} per epoch, all experiments")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(config.SUMMARY_DIR / filename, dpi=200)
        plt.close()


def select_best():
    """Choose the best experiment on the validation set from every saved run."""
    results = []
    for name in config.EXPERIMENTS:
        metrics_file = result_dir(name) / "val_metrics.json"
        if metrics_file.exists():
            with open(metrics_file) as f:
                results.append(json.load(f))

    log = pd.DataFrame(results).drop(columns=["val_confusion_matrix"])
    log = log.sort_values(
        by=[config.SELECTION_METRIC, "val_loss"], ascending=[False, True]
    ).reset_index(drop=True)
    log.to_csv(config.EXPERIMENT_LOG, index=False)

    best = log.iloc[0]
    best_info = {
        "best_experiment": best["experiment"],
        "selected_by": f"highest {config.SELECTION_METRIC} on the validation set, "
                       f"ties broken by lower val_loss",
        # Reported during training; test.py re-computes these to prove reproducibility
        "val_accuracy": float(best["val_accuracy"]),
        "val_precision": float(best["val_precision"]),
        "val_recall": float(best["val_recall"]),
        "val_f1": float(best["val_f1"]),
        "val_loss": float(best["val_loss"]),
    }
    with open(config.BEST_MODEL_FILE, "w") as f:
        json.dump(best_info, f, indent=2)
    with open(config.SUMMARY_DIR / "best_model.json", "w") as f:
        json.dump(best_info, f, indent=2)

    print("\n" + "=" * 60)
    print("EXPERIMENT LOG (validation set, best first)")
    print("=" * 60)
    print(log[["experiment", "parameters", "saved_epoch", "val_loss",
               "val_accuracy", "val_precision", "val_recall", "val_f1"]].to_string(index=False))
    print(f"\nBest model: {best['experiment']}  ->  {config.BEST_MODEL_FILE}")


def main():
    parser = argparse.ArgumentParser(description="Train the SMS spam experiments.")
    parser.add_argument("--experiments", nargs="+", default=list(config.EXPERIMENTS),
                        choices=list(config.EXPERIMENTS),
                        help="Which experiments to run (default: all).")
    args = parser.parse_args()

    if not config.TRAIN_CSV.exists():
        raise FileNotFoundError("Processed data not found. Run: python src/prepare_data.py")

    train_text, train_y = load_split(config.TRAIN_CSV)
    val_text, val_y = load_split(config.VAL_CSV)
    print(f"Training samples: {len(train_y)}   Validation samples: {len(val_y)}")
    print("(The test set is not loaded during training.)")

    # TF-IDF: fitted on the training messages only, shared by all experiments
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer = TfidfVectorizer(**config.TFIDF_PARAMS)
    X_train = to_tensor(vectorizer.fit_transform(train_text))
    X_val = to_tensor(vectorizer.transform(val_text))
    joblib.dump(vectorizer, config.VECTORIZER_FILE)
    print(f"TF-IDF features: {X_train.shape[1]}  ->  {config.VECTORIZER_FILE}")

    data = {"X_train": X_train, "train_y": train_y, "X_val": X_val, "val_y": val_y}
    for name in args.experiments:
        train_experiment(name, config.EXPERIMENTS[name], data)

    plot_comparison()
    select_best()


if __name__ == "__main__":
    main()

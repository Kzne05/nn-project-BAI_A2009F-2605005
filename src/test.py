import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np  
import pandas as pd  
from sklearn.metrics import ConfusionMatrixDisplay  

import config  
from utils import (  
    best_experiment_name,
    compute_metrics,
    load_experiment,
    load_split,
    predict_proba,
    result_dir,
    set_seed,
    to_tensor,
)

N_WRONG_TO_SHOW = 5  # the brief asks for at least 5 examples


def top_terms(vectorizer, text, k=5):
    """The k TF-IDF terms with the highest weight in one message."""
    row = vectorizer.transform([text])
    if row.nnz == 0:
        return "(no known words)"
    vocab = vectorizer.get_feature_names_out()
    order = np.argsort(row.data)[::-1][:k]
    return ", ".join(vocab[row.indices[i]] for i in order)


def print_metrics(title, m):
    print(f"\n{title}")
    print(f"  Accuracy:  {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall:    {m['recall']:.4f}")
    print(f"  F1-score:  {m['f1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test set.")
    parser.add_argument("--experiment", default=None,
                        help="Experiment folder to evaluate (default: the best model).")
    args = parser.parse_args()

    set_seed(config.SEED)
    name = args.experiment or best_experiment_name()
    model, vectorizer, settings = load_experiment(name)

    print("=" * 60)
    print(f"EVALUATING: {name}")
    print(settings["description"])
    print("Loaded: models/vectorizer.joblib, models/%s/model.pt" % name)
    print("=" * 60)

    # ---- 1. Reproducibility check on the validation set ----
    val_text, val_y = load_split(config.VAL_CSV)
    val_prob = predict_proba(model, to_tensor(vectorizer.transform(val_text)))
    val_metrics = compute_metrics(val_y, (val_prob >= config.THRESHOLD).astype(int))

    # Metrics reported during training: models/best_model.json for the best model
    # (available in the test container), otherwise result/<experiment>/val_metrics.json
    if name == best_experiment_name():
        with open(config.BEST_MODEL_FILE) as f:
            reported = json.load(f)
    else:
        with open(result_dir(name) / "val_metrics.json") as f:
            reported = json.load(f)
    matches = all(
        abs(val_metrics[k] - reported[f"val_{k}"]) < 1e-9
        for k in ["accuracy", "precision", "recall", "f1"]
    )
    print_metrics("Validation metrics (re-computed in this environment)", val_metrics)
    print(f"  Match the metrics reported during training: {'YES' if matches else 'NO'}")

    # ---- 2. Test set: used once, here ----
    test_text, test_y = load_split(config.TEST_CSV)
    test_prob = predict_proba(model, to_tensor(vectorizer.transform(test_text)))
    test_pred = (test_prob >= config.THRESHOLD).astype(int)
    test_metrics = compute_metrics(test_y, test_pred)

    print_metrics(f"TEST metrics ({len(test_y)} messages)", test_metrics)

    # Test metrics in two columns (spam = positive class for precision / recall / F1)
    report = pd.DataFrame({
        "metric": ["accuracy", "precision", "recall", "f1_score"],
        "value": [round(test_metrics[k], 4) for k in ["accuracy", "precision", "recall", "f1"]],
    })
    print("\nClassification report (spam = positive class)")
    print(report.to_string(index=False))

    cm = np.array(test_metrics["confusion_matrix"])
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(pd.DataFrame(cm, index=["actual ham", "actual spam"],
                       columns=["pred ham", "pred spam"]).to_string())

    # ---- 3. Compare with the target and a majority-class baseline ----
    majority_pred = np.zeros_like(test_y)  # "ham" is the most common class
    majority = compute_metrics(test_y, majority_pred)

    comparison = pd.DataFrame({
        "metric": ["accuracy", "precision", "recall", "f1"],
        "majority_class_baseline": [majority[k] for k in ["accuracy", "precision", "recall", "f1"]],
        name: [test_metrics[k] for k in ["accuracy", "precision", "recall", "f1"]],
        "target": [config.TARGET_ACCURACY, None, None, config.TARGET_SPAM_F1],
    })
    print("\nComparison with the majority-class baseline and the Task 1 target")
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    meets_target = (test_metrics["accuracy"] >= config.TARGET_ACCURACY
                    and test_metrics["f1"] >= config.TARGET_SPAM_F1)
    print(f"Target met (accuracy >= {config.TARGET_ACCURACY}, spam F1 >= "
          f"{config.TARGET_SPAM_F1}): {'YES' if meets_target else 'NO'}")

    # ---- 4. Wrong predictions with the original text ----
    wrong = np.where(test_pred != test_y)[0]
    wrong_df = pd.DataFrame({
        "test_row": wrong,
        "message": [test_text[i] for i in wrong],
        "actual_label": [config.CLASS_NAMES[test_y[i]] for i in wrong],
        "predicted_label": [config.CLASS_NAMES[test_pred[i]] for i in wrong],
        "spam_probability": np.round(test_prob[wrong], 4),
        "error_type": ["false negative (spam missed)" if test_y[i] == 1
                       else "false positive (ham flagged)" for i in wrong],
        "message_length": [len(test_text[i]) for i in wrong],
        "top_tfidf_terms": [top_terms(vectorizer, test_text[i]) for i in wrong],
    })
    # Most confident mistakes first: they are the most informative
    wrong_df["confidence_in_wrong_answer"] = np.where(
        wrong_df["predicted_label"] == "spam",
        wrong_df["spam_probability"], 1 - wrong_df["spam_probability"])
    wrong_df = wrong_df.sort_values("confidence_in_wrong_answer", ascending=False)

    print(f"\nWrong predictions: {len(wrong_df)} of {len(test_y)}")
    for _, r in wrong_df.head(N_WRONG_TO_SHOW).iterrows():
        print("-" * 60)
        print(f"Message:    {r['message']}")
        print(f"Actual:     {r['actual_label']}   Predicted: {r['predicted_label']}   "
              f"P(spam) = {r['spam_probability']:.4f}")
        print(f"Error type: {r['error_type']}   Top terms: {r['top_tfidf_terms']}")

    # ---- Save outputs ----
    out = config.TEST_RESULT_DIR
    out.mkdir(parents=True, exist_ok=True)
    wrong_df.to_csv(out / "wrong_predictions_all.csv", index=False)

    # The examples for the report: message, actual and predicted label
    with open(out / "wrong_prediction_examples.txt", "w", encoding="utf-8") as f:
        f.write(f"{N_WRONG_TO_SHOW} most confident wrong predictions of {name} "
                f"on the test set ({len(wrong_df)} wrong of {len(test_y)})\n\n")
        for i, (_, r) in enumerate(wrong_df.head(N_WRONG_TO_SHOW).iterrows(), 1):
            f.write(f"Example {i}\n")
            f.write(f"  Message:         {r['message']}\n")
            f.write(f"  Actual label:    {r['actual_label']}\n")
            f.write(f"  Predicted label: {r['predicted_label']}\n")
            f.write(f"  P(spam):         {r['spam_probability']:.4f}\n")
            f.write(f"  Error type:      {r['error_type']}\n")
            f.write(f"  Top TF-IDF terms: {r['top_tfidf_terms']}\n\n")

    comparison.to_csv(out / "baseline_comparison.csv", index=False)
    report.to_csv(out / "classification_report.csv", index=False)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ham", "Spam"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Test set confusion matrix ({name})")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=200)
    plt.close()

    print("\n" + "=" * 60)
    print(f"Evaluation files saved in {out}")


if __name__ == "__main__":
    main()

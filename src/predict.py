import argparse

import config
from utils import best_experiment_name, load_experiment, predict_proba, to_tensor


def classify(model, vectorizer, messages):
    probabilities = predict_proba(model, to_tensor(vectorizer.transform(messages)))
    for text, p in zip(messages, probabilities):
        label = "SPAM" if p >= config.THRESHOLD else "HAM"
        print(f"[{label:<4}] P(spam) = {p:.4f}  |  {text}")


def main():
    parser = argparse.ArgumentParser(description="Classify new SMS messages as ham or spam.")
    parser.add_argument("messages", nargs="*", help="One or more messages in quotes.")
    parser.add_argument("--file", help="Text file with one message per line.")
    parser.add_argument("--experiment", default=None, help="Experiment to use (default: best).")
    args = parser.parse_args()

    name = args.experiment or best_experiment_name()
    model, vectorizer, _ = load_experiment(name)
    print(f"Using model: {name}")

    messages = list(args.messages)
    if args.file:
        with open(args.file, encoding="utf-8-sig") as f:
            messages += [line.strip() for line in f if line.strip()]

    if messages:
        classify(model, vectorizer, messages)
        return

    # Interactive mode (use: docker run -it ...)
    print("Type a message and press Enter (empty line to quit).")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text:
            break
        classify(model, vectorizer, [text])


if __name__ == "__main__":
    main()

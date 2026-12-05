# SMS Spam Detection with a PyTorch MLP

Classifies SMS messages as **ham** (normal) or **spam** using TF-IDF features and a
multi-layer perceptron (MLP) built in PyTorch. Training and testing run in two separate
Docker containers, so the results can be reproduced on another machine.

## 1. Problem and target

- **Problem:** automatically filter unwanted (spam) SMS messages.
- **Input:** the text of one SMS message, converted to a 5,000-dimensional TF-IDF vector
  (single words and two-word phrases).
- **Output:** spam probability; `>= 0.5` is classified as spam.
- **Type:** binary text classification.
- **Target ("good" result):** test accuracy >= 95% **and** spam F1-score >= 0.90
  (`TARGET_ACCURACY`, `TARGET_SPAM_F1` in `src/config.py`). Spam is only 12.6% of the data,
  so F1 on the spam class matters more than accuracy: a model that always predicts "ham"
  already reaches 87.4% test accuracy.

## 2. Dataset

- **Source:** SMS Spam Collection, UCI Machine Learning Repository
  (Almeida, Hidalgo & Yamakami, 2011)
  - https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Licence:** CC BY 4.0 (academic use permitted).
- **File:** `data/raw/SMSSpamCollection`, one message per line: `label<TAB>message`.
- **Size:** 5,572 messages (4,825 ham, 747 spam), no missing values.
- **Cleaning:** 403 exact duplicate rows removed, leaving 5,169 messages.
  Labels encoded as ham = 0, spam = 1.
- **Split** (stratified by label, seed 42), done by `src/prepare_data.py`:

| Split | Messages | Ham | Spam | Used for |
|-------|---------:|----:|-----:|----------|
| Training (70%) | 3,618 | 3,161 | 457 | fit TF-IDF and train the network |
| Validation (15%) | 775 | 677 | 98 | monitor every epoch, early stopping, choose the best experiment |
| Test (15%) | 776 | 678 | 98 | used **once**, at the end, by `src/test.py` |

- **Features:** `TfidfVectorizer(lowercase=True, max_features=5000, ngram_range=(1, 2))`,
  fitted on the training split only (no data leakage) and saved to `models/vectorizer.joblib`.

## 3. Project structure

```text
SourceCode-V2/
├── data/                         # in the repository; mounted into the containers
│   ├── raw/SMSSpamCollection     # original dataset
│   └── processed/                # train.csv, val.csv, test.csv (text + label), split_summary.json
├── models/                       # in the repository; mounted into the containers
│   ├── baseline/                 # model.pt + architecture.txt
│   ├── experiment1/              # model.pt + architecture.txt
│   ├── experiment2/              # model.pt + architecture.txt
│   ├── vectorizer.joblib         # TF-IDF fitted on the training split
│   └── best_model.json           # best experiment + its validation metrics
├── result/                       # NOT in the repository (.gitignore); created when you run
│   ├── data/raw/                 # src/explore.py: 4 charts of the raw dataset
│   ├── data/processed/           # src/explore.py: 3 charts of the 70/15/15 split
│   ├── baseline/                 # history.csv, loss_curve.png, accuracy_curve.png,
│   ├── experiment1/              #   val_metrics.json, settings.json
│   ├── experiment2/
│   ├── summary/                  # train/val loss and accuracy of all experiments on one chart,
│   │                             #   experiment_log.csv, best_model.json
│   └── test/                     # classification_report.csv, confusion_matrix.png,
│                                 #   baseline_comparison.csv, wrong_prediction_examples.txt,
│                                 #   wrong_predictions_all.csv
├── src/
│   ├── config.py                 # ALL paths and hyperparameters, experiment definitions
│   ├── prepare_data.py           # cleaning, label encoding, 70/15/15 split
│   ├── explore.py                # exploration charts (raw + processed)
│   ├── model.py                  # SpamMLP network
│   ├── utils.py                  # shared helpers (seeds, metrics, loading a model)
│   ├── train.py                  # trains every experiment, selects the best model
│   ├── test.py                   # final test-set evaluation + error analysis
│   └── predict.py                # predicts new messages
├── Dockerfile.train
├── Dockerfile.test
├── requirements-train.txt
├── requirements-test.txt
├── .dockerignore                 # keeps data/, models/, result/ out of the images
├── .gitignore
└── README.md
```

## 4. Network

`SpamMLP` (`src/model.py`) is built from `hidden_sizes`, `activation` and `dropout` in
`src/config.py`. Baseline architecture:

| # | Layer | Input -> Output | Activation | Parameters |
|---|-------|-----------------|------------|-----------:|
| 1 | Linear (hidden 1) | 5000 -> 512 | ReLU + Dropout 0.5 | 2,560,512 |
| 2 | Linear (hidden 2) | 512 -> 128 | ReLU + Dropout 0.5 | 65,664 |
| 3 | Linear (output) | 128 -> 1 | none (logit) | 129 |
|   | **Total** | | | **2,626,305** |

- **Hidden activation:** ReLU.
- **Output:** one logit; `sigmoid` turns it into P(spam).
- **Loss:** `BCEWithLogitsLoss` (binary cross-entropy with a built-in, numerically stable sigmoid).
- **Optimiser:** Adam, learning rate 0.001, batch size 64, up to 20 epochs.
- `models/<experiment>/architecture.txt` lists the exact layers and parameter counts of each experiment.

## 5. Experiments

Each experiment changes **one** setting compared with the baseline (`EXPERIMENTS` in `src/config.py`):

| Name | What changes | Why |
|------|--------------|-----|
| baseline | (512, 128), ReLU, dropout 0.5, Adam 0.001, 20 epochs | reference model |
| experiment1 | + early stopping (patience 3 on validation loss, best weights restored) | baseline validation loss rises after a few epochs (overfitting) |
| experiment2 | smaller network: hidden layers (128, 32) | fewer parameters may generalise better on 3.6k training messages |

The best experiment is the one with the highest **validation** spam F1 (ties: lower validation loss),
saved in `models/best_model.json`. The test set is not used to choose it.

Results of the latest run (validation set, from `result/summary/experiment_log.csv`):

| Experiment | Parameters | Epochs run | Saved epoch | Val loss | Val accuracy | Val precision | Val recall | Val F1 |
|------------|-----------:|-----------:|------------:|---------:|-------------:|--------------:|-----------:|-------:|
| baseline | 2,626,305 | 20 | 20 | 0.1160 | 0.9768 | 0.9255 | 0.8878 | 0.9063 |
| experiment1 | 2,626,305 | 6 | 3 | 0.0761 | 0.9781 | 0.9175 | 0.9082 | 0.9128 |
| **experiment2 (best)** | 644,289 | 20 | 20 | 0.1023 | 0.9806 | 0.9560 | 0.8878 | **0.9206** |

Per-epoch curves are in `result/<experiment>/`; the comparison charts are in `result/summary/`.

To add an experiment, add an entry to `EXPERIMENTS` in `src/config.py`, e.g.
`"experiment3": {**BASELINE, "description": "...", "weight_decay": 1e-4}`.

## 6. Test results (best model: experiment2)

Evaluated once on the 776 test messages (spam = positive class), from `result/test/`:

| Metric | Majority-class baseline (always "ham") | experiment2 | Target |
|--------|---------------------------------------:|------------:|-------:|
| Accuracy | 0.8737 | **0.9897** | 0.95 |
| Precision | 0.0000 | **0.9688** | |
| Recall | 0.0000 | **0.9490** | |
| F1-score | 0.0000 | **0.9588** | 0.90 |

Both targets are met. `result/test/wrong_prediction_examples.txt` lists the most confident
wrong predictions with the original message, actual label, predicted label and spam probability.

## 7. How to run

### Clone the project from GitHub

Clone the complete repository with:

```bash
git clone https://github.com/Kzne05/nn-project-BAI_A2009F-2605005.git
```

**Prerequisite:** install Docker Desktop from https://www.docker.com/products/docker-desktop/
and start it before running the Docker steps. Run every command from the `nn-project_BAI_A2009F-2605005/` folder.

### Step 1 - Prepare and explore the data (optional, local Python)

`data/processed/` (the 70/15/15 split) is already in the repository, so you can skip to Step 2.
Run this step only to re-create the split or the exploration charts:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
python src/prepare_data.py     # -> data/processed/train.csv, val.csv, test.csv
python src/explore.py          # -> result/data/raw/, result/data/processed/
```

### Step 2 - Training container

```bash
docker build -f Dockerfile.train -t nn-train .
docker run --rm -v ./data:/app/data -v ./models:/app/models -v ./result:/app/result nn-train
```

Trains baseline, experiment1 and experiment2 on `data/processed/`, saves `model.pt` and
`architecture.txt` of each experiment plus `vectorizer.joblib` and `best_model.json` into
`models/`, and the curves and logs into `result/`. 


### Step 3 - Testing container (separate, smaller environment)

The trained models are already in `models/`, so this step works right after cloning:

```bash
docker build -f Dockerfile.test -t nn-test .
docker run --rm -v ./data:/app/data -v ./models:/app/models -v ./result:/app/result nn-test
```

The test image contains only the inference code (`config.py`, `model.py`, `utils.py`,
`test.py`, `predict.py`); the model is read from the mounted `models/` folder. It:

1. reads `models/best_model.json` and loads that experiment's `model.pt` and `models/vectorizer.joblib`,
2. re-computes the validation metrics and prints whether they match the ones reported during training,
3. evaluates once on the test set: accuracy, precision, recall, F1 and confusion matrix,
4. compares the result with the majority-class baseline and the target,
5. prints the wrong predictions with the original message, actual label, predicted label and spam probability,
6. saves everything to `result/test/`.

To evaluate another experiment: append `python src/test.py --experiment baseline` to the `docker run` command.

### Step 4 - Predict a new message

```bash
docker run --rm -v ./models:/app/models nn-test python src/predict.py "Congrats u won a RM 10,000! Click the link to claim the free prizes"
```

Re-running any step overwrites the files it writes.

## 8. Requirements files

| File | Used by | Contains |
|------|---------|----------|
| `requirements-train.txt` | `Dockerfile.train` | torch (CPU), numpy, pandas, scikit-learn, scipy, joblib, matplotlib |
| `requirements-test.txt` | `Dockerfile.test` | the same pinned versions as training, so the model loads identically |

Both images use `python:3.11-slim`.

## 9. Reproducibility

- Library versions are pinned in both requirements files (same versions in train and test).
- Seeds are fixed (`SEED = 42`) for the data split, PyTorch, NumPy and the DataLoader shuffle,
  `PYTHONHASHSEED=42` is set in both images, and `torch.use_deterministic_algorithms(True)` is on.
  Everything runs on CPU.
- `src/test.py` re-computes the validation metrics in the test container and prints whether
  they match the ones saved during training.
- `data/` and `models/` are mounted as volumes and never copied into the images (`.dockerignore`).

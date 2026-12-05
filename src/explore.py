import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

import config  # noqa: E402

RAW_FIG_DIR = config.DATA_FIGURES_DIR / "raw"
PROCESSED_FIG_DIR = config.DATA_FIGURES_DIR / "processed"
PALETTE = {"ham": "steelblue", "spam": "tomato"}


def save(fig_dir, filename):
    plt.tight_layout()
    plt.savefig(fig_dir / filename, dpi=200)
    plt.close()


def explore_raw():
    RAW_FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.RAW_DATA_PATH, sep="\t", header=None,
                     names=["label", "message"], encoding="utf-8")

    print("=" * 50)
    print("RAW DATASET")
    print("=" * 50)
    print(df.head())
    print("\nShape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nExact duplicate rows:", df.duplicated().sum())
    print("\nClass distribution:\n", df["label"].value_counts())
    print("\nClass percentages:\n", (df["label"].value_counts(normalize=True) * 100).round(2))

    df["message_length"] = df["message"].str.len()
    df["word_count"] = df["message"].str.split().str.len()
    print("\nMessage length statistics:\n", df["message_length"].describe())
    print("\nAverage message length by class:\n",
          df.groupby("label")["message_length"].mean().round(2))

    sns.set_theme(style="whitegrid")

    # Chart 1: class distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="label", hue="label", order=["ham", "spam"],
                  palette=PALETTE, legend=False)
    plt.title("Raw data: number of ham and spam messages")
    plt.xlabel("Message class")
    plt.ylabel("Number of messages")
    save(RAW_FIG_DIR, "class_distribution.png")

    # Chart 2: message length distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="message_length", bins=40, hue="label",
                 element="step", stat="count", common_norm=False)
    plt.title("Raw data: distribution of message lengths")
    plt.xlabel("Message length (characters)")
    plt.ylabel("Number of messages")
    save(RAW_FIG_DIR, "message_length_distribution.png")

    # Chart 3: message length by class
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="label", y="message_length", hue="label",
                order=["ham", "spam"], palette=PALETTE, legend=False)
    plt.title("Raw data: message length by class")
    plt.xlabel("Message class")
    plt.ylabel("Message length (characters)")
    save(RAW_FIG_DIR, "message_length_by_class.png")

    # Chart 4: word count by class
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="label", y="word_count", hue="label",
                order=["ham", "spam"], palette=PALETTE, showfliers=False, legend=False)
    plt.title("Raw data: word count by class")
    plt.xlabel("Message class")
    plt.ylabel("Number of words")
    save(RAW_FIG_DIR, "word_count_by_class.png")

    print(f"\nRaw data charts saved in {RAW_FIG_DIR}")


def explore_processed():
    if not config.TRAIN_CSV.exists():
        print("\nProcessed data not found, skipping Part 2. Run: python src/prepare_data.py")
        return

    PROCESSED_FIG_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for split, path in [("train", config.TRAIN_CSV), ("val", config.VAL_CSV),
                        ("test", config.TEST_CSV)]:
        part = pd.read_csv(path, keep_default_na=False)
        part["split"] = split
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["class"] = df["label"].map({0: "ham", 1: "spam"})
    df["message_length"] = df["message"].astype(str).str.len()

    print("\n" + "=" * 50)
    print("PROCESSED DATA (after cleaning and 70/15/15 split)")
    print("=" * 50)
    counts = pd.crosstab(df["split"], df["class"]).loc[["train", "val", "test"]]
    counts["total"] = counts.sum(axis=1)
    counts["spam_%"] = (counts["spam"] / counts["total"] * 100).round(2)
    print(counts)

    sns.set_theme(style="whitegrid")

    # Chart 5: samples per split and class
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="split", hue="class", order=["train", "val", "test"],
                  palette=PALETTE)
    plt.title("Processed data: samples per split (70/15/15, stratified)")
    plt.xlabel("Split")
    plt.ylabel("Number of messages")
    save(PROCESSED_FIG_DIR, "split_class_distribution.png")

    # Chart 6: spam share per split (should be the same in every split)
    plt.figure(figsize=(7, 5))
    plt.bar(counts.index, counts["spam_%"], color="tomato")
    for x, v in zip(counts.index, counts["spam_%"]):
        plt.text(x, v + 0.2, f"{v:.2f}%", ha="center")
    plt.title("Processed data: share of spam in each split")
    plt.xlabel("Split")
    plt.ylabel("Spam (%)")
    save(PROCESSED_FIG_DIR, "spam_share_per_split.png")

    # Chart 7: message length per split and class
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="split", y="message_length", hue="class",
                order=["train", "val", "test"], palette=PALETTE, showfliers=False)
    plt.title("Processed data: message length per split")
    plt.xlabel("Split")
    plt.ylabel("Message length (characters)")
    save(PROCESSED_FIG_DIR, "message_length_per_split.png")

    print(f"\nProcessed data charts saved in {PROCESSED_FIG_DIR}")


if __name__ == "__main__":
    explore_raw()
    explore_processed()

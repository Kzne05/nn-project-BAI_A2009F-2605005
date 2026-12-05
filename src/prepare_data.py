import json

import pandas as pd
from sklearn.model_selection import train_test_split

import config


def load_raw_data():
    df = pd.read_csv(
        config.RAW_DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
    )
    return df


def clean_data(df):
    n_raw = len(df)

    # 1. Missing values: a message without text or label cannot be used
    df = df.dropna(subset=["label", "message"])
    n_missing = n_raw - len(df)

    # 2. Exact duplicates: keeping them would let the same message appear
    #    in both training and test sets (leakage) and over-weight it
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_duplicates = n_before - len(df)

    # 3. Encode labels: ham = 0, spam = 1
    df["label"] = df["label"].map(config.LABEL_MAP)
    if df["label"].isnull().any():
        raise ValueError("Unexpected label found in the dataset.")
    df["label"] = df["label"].astype(int)

    stats = {
        "raw_rows": n_raw,
        "missing_removed": n_missing,
        "duplicates_removed": n_duplicates,
        "clean_rows": len(df),
    }
    return df, stats


def split_data(df):
    # First split: 70% train, 30% temporary
    train_df, temp_df = train_test_split(
        df,
        test_size=config.VAL_RATIO + config.TEST_RATIO,
        random_state=config.SEED,
        stratify=df["label"],
    )

    # Second split: the temporary 30% is halved -> 15% validation, 15% test
    relative_test = config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=config.SEED,
        stratify=temp_df["label"],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def main():
    print("=" * 50)
    print("DATA PREPARATION")
    print("=" * 50)

    df = load_raw_data()
    df, stats = clean_data(df)

    print(f"Raw rows:            {stats['raw_rows']}")
    print(f"Missing removed:     {stats['missing_removed']}")
    print(f"Duplicates removed:  {stats['duplicates_removed']}")
    print(f"Clean rows:          {stats['clean_rows']}")

    train_df, val_df, test_df = split_data(df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(config.TRAIN_CSV, index=False)
    val_df.to_csv(config.VAL_CSV, index=False)
    test_df.to_csv(config.TEST_CSV, index=False)

    summary = {"cleaning": stats, "splits": {}}
    print("\nSplit       total   ham   spam")
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n_spam = int(part["label"].sum())
        n_ham = len(part) - n_spam
        summary["splits"][name] = {"total": len(part), "ham": n_ham, "spam": n_spam}
        print(f"{name:<10}{len(part):>6}{n_ham:>6}{n_spam:>7}")

    with open(config.PROCESSED_DIR / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved train/val/test CSV files to {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()

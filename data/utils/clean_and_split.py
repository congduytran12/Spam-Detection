"""Build a clean, leakage-free spam dataset from the 3 raw sources.

Steps
1. Load SMS, Telegram and Enron data and tag each row with its source.
2. Normalize text (collapse whitespace) and drop empty rows.
3. Drop exact duplicates (case-insensitive) and texts that appear with conflicting labels.
4. Split 80/10/10 into train/val/test, stratified by (source, label), with a fixed seed.

Because duplicates are removed BEFORE splitting, no text can appear in more than one split.

Usage (from the repository root):
    python data/utils/clean_and_split.py
    python data/utils/clean_and_split.py --out data/clean --seed 42
"""
import argparse
import os

import pandas as pd

SOURCES = {
    "sms": ("data/sms/sms_spam.csv", "label", "text"),
    "telegram": ("data/telegram/telegram_spam_dataset.csv", "label", "text"),
    "enron": ("data/enron/enron_spam_data.csv", "Spam/Ham", "Message"),
}


def load_sources():
    frames = []
    for name, (path, label_col, text_col) in SOURCES.items():
        df = pd.read_csv(path)[[label_col, text_col]]
        df.columns = ["label", "text"]
        df["source"] = name
        frames.append(df)
        print(f"loaded {name:9s} {len(df):6d} rows")
    return pd.concat(frames, ignore_index=True)


def clean(df):
    n0 = len(df)
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])]
    df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"] != ""]
    n1 = len(df)

    df["key"] = df["text"].str.lower()
    # texts that appear with both labels are ambiguous -> remove all copies
    conflict = df.groupby("key")["label"].nunique()
    conflict = set(conflict[conflict > 1].index)
    df = df[~df["key"].isin(conflict)]
    n2 = len(df)

    df = df.drop_duplicates(subset="key", keep="first").drop(columns="key")
    n3 = len(df)
    print(f"raw {n0} -> non-empty {n1} -> no label conflicts {n2} -> no duplicates {n3}")
    print(f"  removed: {n0 - n1} empty/invalid, {n1 - n2} conflicting-label, {n2 - n3} duplicates")
    return df.reset_index(drop=True)


def split(df, seed, val_frac=0.1, test_frac=0.1):
    df = df.copy()
    df["strata"] = df["source"] + "_" + df["label"]
    parts = {"train": [], "val": [], "test": []}
    for _, g in df.groupby("strata"):
        g = g.sample(frac=1, random_state=seed)
        n_test = round(len(g) * test_frac)
        n_val = round(len(g) * val_frac)
        parts["test"].append(g.iloc[:n_test])
        parts["val"].append(g.iloc[n_test:n_test + n_val])
        parts["train"].append(g.iloc[n_test + n_val:])
    return {k: pd.concat(v).drop(columns="strata").sample(frac=1, random_state=seed).reset_index(drop=True)
            for k, v in parts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/clean")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = clean(load_sources())
    splits = split(df, args.seed)

    os.makedirs(args.out, exist_ok=True)
    for name, d in splits.items():
        d[["label", "text", "source"]].to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        dist = d.groupby(["source", "label"]).size().unstack(fill_value=0)
        print(f"\n{name}: {len(d)} rows\n{dist}")

    # sanity check: no text shared between splits
    keys = {k: set(d["text"].str.lower()) for k, d in splits.items()}
    assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["test"]) and not (keys["val"] & keys["test"])
    print("\nOK: no overlapping texts between train/val/test")


if __name__ == "__main__":
    main()

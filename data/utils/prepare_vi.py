"""Build a Vietnamese spam dataset (train/val/test CSV files) from labelled files that you downloaded yourself.

No data is bundled with this repository, and none of the candidate sources states a licence (see "Vietnamese model" in
the README), so read each source's terms before you use it. Every source is a CSV or TSV file with a text column and a
label column. A JSON config says which columns to read and which label values mean spam and ham
(see data/vietnamese/sources.example.json).

Steps (the same idea as clean_and_split.py, plus what Vietnamese text needs)
1. Read each source and map its label values to "spam" or "ham". A value that you did not list is counted and dropped,
   never guessed.
2. Normalise the text: Unicode NFC (a Vietnamese letter can be stored as one character or as a base letter plus
   combining marks, which would hide duplicates) and collapse whitespace. Tone-mark placement (hoa/hoà) is not unified.
3. Drop empty texts, texts that appear with both labels and exact duplicates (ignoring case), across all sources. When
   the same text has the same label in two sources, the source listed first in the config keeps it.
4. If a source has a carrier_regex, flag the messages that match it in a column `carrier`, so that the easy, tagged spam
   sent by the mobile operators can be reported apart from the rest (train_vi.py does that).
5. Split 80/10/10 into train/val/test, stratified by (source, label), with a fixed seed.

Usage (from the repository root):
    python data/utils/prepare_vi.py --config data/vietnamese/sources.json --out data/clean_vi
"""
import argparse
import json
import os
import re
import unicodedata

import pandas as pd

LABELS = ("spam", "ham")
# Label words that suggest_config() accepts without asking. "no-spam" contains "spam", so values are compared whole.
SPAM_WORDS = {"spam", "1", "true", "yes"}
HAM_WORDS = {"ham", "no-spam", "no_spam", "nospam", "not spam", "not_spam", "non-spam", "legitimate", "0", "false", "no"}


def normalise(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip()


def read_table(path, sep=None):
    """Everything is read as text, so that labels such as 0 and 1 stay strings and the word "NA" stays text."""
    if sep is None:
        sep = "\t" if str(path).lower().endswith((".tsv", ".tab")) else ","
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def label_values(spec):
    spam = {str(v).strip().lower() for v in spec.get("spam", [])}
    ham = {str(v).strip().lower() for v in spec.get("ham", [])}
    if not spam or not ham:
        raise ValueError(f"{spec.get('name', '?')}: give both 'spam' and 'ham' label values in the config")
    both = spam & ham
    if both:
        raise ValueError(f"{spec.get('name', '?')}: {sorted(both)} are listed as both spam and ham")
    return spam, ham


def load_source(spec, table=None):
    """One source as a frame with columns label, text, source, carrier, and a report of what was read and dropped."""
    name = spec["name"]
    df = table if table is not None else read_table(spec["path"], spec.get("sep"))
    for key in ("text", "label"):
        if spec[key] not in df.columns:
            raise ValueError(f"{name}: there is no column {spec[key]!r}; the file has {list(df.columns)}")
    spam, ham = label_values(spec)
    raw_labels = df[spec["label"]].astype(str).str.strip().str.lower()
    label = raw_labels.map(lambda v: "spam" if v in spam else "ham" if v in ham else None)
    unknown = raw_labels[label.isna()].value_counts().to_dict()
    out = pd.DataFrame({"label": label, "text": df[spec["text"]].map(normalise)})
    out = out[out["label"].notna()].copy()
    out["source"] = name
    pattern = re.compile(spec["carrier_regex"]) if spec.get("carrier_regex") else None
    out["carrier"] = out["text"].map(lambda t: bool(pattern.search(t))) if pattern else False
    report = {"rows_in_file": int(len(df)), "unknown_label_values": {str(k): int(v) for k, v in unknown.items()}}
    return out.reset_index(drop=True), report


def clean(df):
    """Drop empty, conflicting and duplicate texts. Returns the frame and how many rows each step removed."""
    n0 = len(df)
    df = df[df["text"] != ""].copy()
    n1 = len(df)
    df["key"] = df["text"].str.casefold()
    labels_per_text = df.groupby("key")["label"].nunique()
    conflicting = set(labels_per_text[labels_per_text > 1].index)
    df = df[~df["key"].isin(conflicting)]
    n2 = len(df)
    df = df.drop_duplicates(subset="key", keep="first").drop(columns="key")
    n3 = len(df)
    removed = {"empty": n0 - n1, "conflicting_label": n1 - n2, "duplicate": n2 - n3}
    return df.reset_index(drop=True), removed


def split(df, seed, val_frac=0.1, test_frac=0.1):
    """Stratified by (source, label), so every source keeps its own spam share in all three splits."""
    df = df.copy()
    df["strata"] = df["source"] + "_" + df["label"]
    parts = {"train": [], "val": [], "test": []}
    for _, group in df.groupby("strata"):
        group = group.sample(frac=1, random_state=seed)
        n_test = round(len(group) * test_frac)
        n_val = round(len(group) * val_frac)
        parts["test"].append(group.iloc[:n_test])
        parts["val"].append(group.iloc[n_test:n_test + n_val])
        parts["train"].append(group.iloc[n_test + n_val:])
    return {k: pd.concat(v).drop(columns="strata").sample(frac=1, random_state=seed).reset_index(drop=True)
            for k, v in parts.items()}


def suggest_config(df, name, path):
    """A config for a file whose columns and label words are unambiguous; otherwise a ValueError that says what to set.

    The text column is the one with the longest texts. The label column must have at most 10 different values, all of
    them known label words (SPAM_WORDS, HAM_WORDS), with at least one for each class. Nothing is guessed beyond that."""
    candidates = []
    for column in df.columns:
        values = {str(v).strip().lower() for v in df[column].unique()}
        if len(values) <= 10 and values <= SPAM_WORDS | HAM_WORDS and values & SPAM_WORDS and values & HAM_WORDS:
            candidates.append(column)
    if len(candidates) != 1:
        raise ValueError(f"Cannot tell which column holds the spam label ({len(candidates)} candidates). Columns: "
                         f"{list(df.columns)}. Set 'label', 'spam' and 'ham' in the config yourself.")
    label = candidates[0]
    others = [c for c in df.columns if c != label]
    if not others:
        raise ValueError("The file has only a label column")
    text = max(others, key=lambda c: df[c].astype(str).str.len().mean())
    values = {str(v).strip().lower() for v in df[label].unique()}
    return {"name": name, "path": path, "text": text, "label": label,
            "spam": sorted(values & SPAM_WORDS), "ham": sorted(values & HAM_WORDS)}


def build(specs, seed=42, tables=None):
    """Read, clean and split the sources. `tables` maps a source name to an already loaded frame (for tests)."""
    frames, reports = [], {}
    for spec in specs:
        frame, report = load_source(spec, (tables or {}).get(spec["name"]))
        frames.append(frame)
        reports[spec["name"]] = report
    df, removed = clean(pd.concat(frames, ignore_index=True))
    splits = split(df, seed)
    keys = {k: set(d["text"].str.casefold()) for k, d in splits.items()}
    assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["test"]) and not (keys["val"] & keys["test"])
    counts = {k: d.groupby(["source", "label"]).size().unstack(fill_value=0).to_dict("index") for k, d in splits.items()}
    stats = {"sources": reports, "removed": removed, "rows": {k: int(len(d)) for k, d in splits.items()},
             "counts": {k: {s: {lab: int(n) for lab, n in v.items()} for s, v in c.items()} for k, c in counts.items()},
             "carrier_flagged": {s: int(n) for s, n in df[df["carrier"]].groupby("source").size().items()}}
    return splits, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help='JSON file with {"sources": [{name, path, text, label, spam, ham}, ...]}')
    ap.add_argument("--out", default="data/clean_vi")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        specs = json.load(f)["sources"]
    splits, stats = build(specs, args.seed)

    os.makedirs(args.out, exist_ok=True)
    for name, d in splits.items():
        d[["label", "text", "source", "carrier"]].to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    for name, report in stats["sources"].items():
        print(f"{name}: {report['rows_in_file']} rows in the file; label values that were dropped: "
              f"{report['unknown_label_values'] or 'none'}")
    print("removed:", stats["removed"], "| rows:", stats["rows"], "| carrier-tagged:", stats["carrier_flagged"] or "none")
    print(f"written to {args.out}/ (train.csv, val.csv, test.csv, stats.json); no text is shared between the splits")


if __name__ == "__main__":
    main()

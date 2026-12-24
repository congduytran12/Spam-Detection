"""Fine-tune an encoder for Vietnamese spam detection and report on the Vietnamese test set.

    python data/utils/prepare_vi.py --config data/vietnamese/sources.json     # writes data/clean_vi/
    python train_vi.py --model xlm-roberta-base --seeds 42,43,44 --loso --out models/vi-xlmr
    python train_vi.py --model vinai/phobert-base-v2 --segmenter vncorenlp --out models/vi-phobert

It follows notebooks/loso_threshold_colab.ipynb (AdamW 2e-5, weight decay 0.01, 6% warm-up, 4 epochs, early stopping on
the validation F1 with patience 2, fp16 on a CUDA GPU, threshold 0.5), so the Vietnamese and English runs are comparable.
The Vietnamese numbers are reported on their own and are never mixed with the English results of the README.

What the report contains
- the test set as a whole and each source, as mean and standard deviation over --seeds;
- for sources with carrier-tagged messages (prepare_vi.py, carrier_regex): the same source without those messages,
  and a rule "tag means spam" for comparison, so the easy operator spam does not hide how the model does on the rest;
- with --loso: each source held out in turn (trained on the others, tested on the held-out source's test split).

PhoBERT needs word-segmented input (--segmenter vncorenlp, which needs Java and py_vncorenlp); XLM-R does not.
torch and transformers are imported only when a model is trained, so the reporting functions work without them.
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd

DEFAULTS = {"max_length": 256, "batch_size": 32, "epochs": 4, "lr": 2e-5, "weight_decay": 0.01, "warmup": 0.06,
            "patience": 2}
METRICS = ("accuracy", "precision", "recall", "f1", "pr_auc")
META_FILE = "vi_spam.json"


# ----------------------------------------------------------------------------- text preparation

def make_segmenter(name, cache_dir="vncorenlp"):
    """None for "none"; for "vncorenlp" the RDRSegmenter that PhoBERT was pre-trained with (needs Java)."""
    if name == "none":
        return lambda text: text
    if name == "vncorenlp":
        import py_vncorenlp
        folder = os.path.abspath(cache_dir)
        if not os.path.isdir(os.path.join(folder, "models")):
            os.makedirs(folder, exist_ok=True)
            py_vncorenlp.download_model(save_dir=folder)
        rdr = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=folder)
        return lambda text: " ".join(rdr.word_segment(text))
    raise ValueError(f"unknown segmenter {name!r} (use none or vncorenlp)")


def prepare_texts(texts, segment):
    return [segment(" ".join(str(t).split())) for t in texts]


def spam_labels(df):
    return (df["label"] == "spam").astype(int).to_numpy()


# ----------------------------------------------------------------------------- metrics and report

def spam_metrics(y, prob, threshold=0.5):
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    pr_auc = None
    if 0 < y.sum() < len(y):  # undefined when a class is missing
        from sklearn.metrics import average_precision_score
        pr_auc = float(average_precision_score(y, prob))
    return {"n": int(len(y)), "spam": int(y.sum()), "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
            "precision": precision, "recall": recall, "f1": f1, "pr_auc": pr_auc, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def evaluation_rows(df, prob, threshold=0.5):
    """Metrics for the whole frame and its parts. Returns a list of (name, metrics).

    Parts: each source (when there are several); for a source with carrier-tagged messages also the source without
    them, and the rule "tagged means spam" on the whole source."""
    prob = np.asarray(prob, dtype=float)
    y = spam_labels(df)
    rows = [("all", spam_metrics(y, prob, threshold))]
    sources = sorted(df["source"].unique())
    carrier = df["carrier"].astype(str).str.lower().eq("true").to_numpy() if "carrier" in df else np.zeros(len(df), bool)
    for source in sources:
        mask = (df["source"] == source).to_numpy()
        if len(sources) > 1:
            rows.append((source, spam_metrics(y[mask], prob[mask], threshold)))
        if carrier[mask].any():
            rows.append((f"{source}, without carrier-tagged messages",
                         spam_metrics(y[mask & ~carrier], prob[mask & ~carrier], threshold)))
            rule = spam_metrics(y[mask], carrier[mask].astype(float), 0.5)
            rule["pr_auc"] = None  # a yes/no rule has no ranking to score
            rows.append((f"{source}, rule: carrier tag means spam", rule))
    return rows


def mean_sd(metric_dicts):
    """Mean and standard deviation of each metric over runs (None when a metric is undefined in any run)."""
    out = {}
    for key in ("n", "spam") + METRICS:
        values = [m[key] for m in metric_dicts]
        if any(v is None for v in values):
            out[key] = {"mean": None, "sd": None}
        else:
            out[key] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
    return out


def aggregate_runs(runs):
    """runs: one evaluation_rows() list per seed -> {row name: mean_sd of its metrics}."""
    names = [name for name, _ in runs[0]]
    return {name: mean_sd([dict(run)[name] for run in runs]) for name in names}


def format_cell(stat):
    if stat["mean"] is None:
        return "n/a"
    if stat["sd"]:
        return f"{stat['mean'] * 100:.2f} ± {stat['sd'] * 100:.2f}%"
    return f"{stat['mean'] * 100:.2f}%"


def markdown_table(aggregated, first_column="Test set"):
    lines = [f"| {first_column} | Messages (spam) | Accuracy | Precision | Recall | F1 | PR-AUC |",
             "|---|---|---|---|---|---|---|"]
    for name, stats in aggregated.items():
        size = f"{stats['n']['mean']:.0f} ({stats['spam']['mean']:.0f})"
        lines.append(f"| {name} | {size} | " + " | ".join(format_cell(stats[m]) for m in METRICS) + " |")
    return "\n".join(lines)


def loso_table(rows):
    """rows: {held-out source: metrics} -> markdown in the layout of the README's English table."""
    lines = ["| Unseen source | Accuracy | Precision | Recall | F1 | PR-AUC |", "|---|---|---|---|---|---|"]
    for source, m in rows.items():
        cells = [f"{m[k] * 100:.2f}%" if m[k] is not None else "n/a" for k in METRICS]
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_loso(train, val, test, fit_predict, threshold=0.5):
    """Leave one source out. fit_predict(train_df, val_df, test_df) -> (probabilities for test_df, validation F1).

    The held-out source is in neither the training nor the validation frame the function receives."""
    sources = sorted(train["source"].unique())
    if len(sources) < 2:
        return None
    rows = {}
    for held_out in sources:
        prob, val_f1 = fit_predict(train[train["source"] != held_out], val[val["source"] != held_out],
                                   test[test["source"] == held_out])
        held_test = test[test["source"] == held_out]
        rows[held_out] = dict(spam_metrics(spam_labels(held_test), prob, threshold), val_f1_seen_sources=float(val_f1))
    return rows


# ----------------------------------------------------------------------------- training

def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(tokenizer, texts, max_length):
    return tokenizer(list(texts), truncation=True, max_length=max_length)["input_ids"]


def pad(batch_ids, pad_id):
    import torch
    width = max(len(ids) for ids in batch_ids)
    input_ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch_ids), width), dtype=torch.long)
    for i, ids in enumerate(batch_ids):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        mask[i, :len(ids)] = 1
    return input_ids, mask


def predict_proba(model, tokenizer, texts, max_length, batch_size, device, amp=False):
    """Spam probability of each text (in the order given)."""
    import torch
    ids = encode(tokenizer, texts, max_length)
    order = np.argsort([len(i) for i in ids])  # similar lengths together: less padding
    out = np.zeros(len(ids))
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            index = order[start:start + batch_size]
            input_ids, mask = pad([ids[i] for i in index], tokenizer.pad_token_id)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
            out[index] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return out


def fit(model_name, train_df, val_df, segment, cfg, seed, device, log=print, tag=""):
    """Fine-tune and return (model with the best validation epoch loaded, tokenizer, best validation F1, history)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    amp = device.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    ids = encode(tokenizer, prepare_texts(train_df["text"], segment), cfg["max_length"])
    labels = spam_labels(train_df)
    val_texts = prepare_texts(val_df["text"], segment)
    val_y = spam_labels(val_df)

    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = max(1, -(-len(ids) // cfg["batch_size"]))
    total = steps_per_epoch * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimiser, int(cfg["warmup"] * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.RandomState(seed)
    best_f1, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = rng.permutation(len(ids))
        losses = []
        for step, start in enumerate(range(0, len(ids), cfg["batch_size"]), 1):
            index = order[start:start + cfg["batch_size"]]
            input_ids, mask = pad([ids[i] for i in index], tokenizer.pad_token_id)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = model(input_ids=input_ids.to(device), attention_mask=mask.to(device),
                             labels=torch.tensor(labels[index]).to(device)).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            if step % 200 == 0:
                log(f"  {tag}epoch {epoch} step {step}/{steps_per_epoch}")
        val_f1 = spam_metrics(val_y, predict_proba(model, tokenizer, val_texts, cfg["max_length"],
                                                   cfg["batch_size"] * 2, device, amp))["f1"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_f1": val_f1})
        log(f"{tag}epoch {epoch}: train loss {history[-1]['train_loss']:.4f}, val F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, bad = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, tokenizer, best_f1, history


def save_model(model, tokenizer, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, META_FILE), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def load_predictor(model_dir, device=None, batch_size=32):
    """A function texts -> spam probabilities for a folder written by this script (the segmenter is read from it)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    with open(os.path.join(model_dir, META_FILE), encoding="utf-8") as f:
        meta = json.load(f)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    segment = make_segmenter(meta.get("segmenter", "none"))

    def probabilities(texts):
        return predict_proba(model, tokenizer, prepare_texts(texts, segment), meta["max_length"], batch_size, device,
                             amp=device.type == "cuda")

    return probabilities


# ----------------------------------------------------------------------------- command line

def read_splits(folder, limit=None, seed=0):
    frames = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(os.path.join(folder, f"{name}.csv"), dtype={"text": str, "label": str, "source": str},
                         keep_default_na=False)
        if limit:
            df = df.sample(n=min(limit, len(df)), random_state=seed)
        frames[name] = df.reset_index(drop=True)
    return frames["train"], frames["val"], frames["test"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/clean_vi", help="folder written by data/utils/prepare_vi.py")
    ap.add_argument("--model", default="xlm-roberta-base", help="Hugging Face model id or a local folder")
    ap.add_argument("--segmenter", choices=["none", "vncorenlp"], default="none",
                    help="word segmentation before tokenising; PhoBERT needs vncorenlp, XLM-R none")
    ap.add_argument("--seeds", default="42", help="comma-separated; the report is the mean and sd over them")
    ap.add_argument("--loso", action="store_true", help="also hold out each source in turn (needs two or more sources)")
    ap.add_argument("--out", help="folder for the model of the seed with the best validation F1")
    ap.add_argument("--report", default="results_vi.json")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, help="use at most this many rows per split (a quick smoke run)")
    for key, value in DEFAULTS.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap.parse_args(argv)


def main(argv=None):
    import torch

    args = parse_args(argv)
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df, val_df, test_df = read_splits(args.data, args.limit)
    segment = make_segmenter(args.segmenter)
    test_texts = prepare_texts(test_df["text"], segment)
    print(f"device {device}; model {args.model}; train {len(train_df)}, val {len(val_df)}, test {len(test_df)} messages; "
          f"sources {sorted(train_df['source'].unique())}")

    runs, histories, best_val = [], {}, -1.0
    for seed in seeds:
        model, tokenizer, val_f1, history = fit(args.model, train_df, val_df, segment, cfg, seed, device,
                                                tag=f"[seed {seed}] ")
        prob = predict_proba(model, tokenizer, test_texts, cfg["max_length"], cfg["batch_size"] * 2, device,
                             amp=device.type == "cuda")
        runs.append(evaluation_rows(test_df, prob, args.threshold))
        histories[seed] = {"best_val_f1": val_f1, "epochs": history}
        if args.out and val_f1 > best_val:
            best_val = val_f1
            save_model(model, tokenizer, args.out, {"model": args.model, "segmenter": args.segmenter, "seed": seed,
                                                    "max_length": cfg["max_length"], "val_f1": val_f1,
                                                    "threshold": args.threshold, "data": args.data})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    aggregated = aggregate_runs(runs)
    print(f"\nTest set, mean and sd over seeds {seeds}, threshold {args.threshold}\n")
    print(markdown_table(aggregated))

    loso = None
    if args.loso:
        def fit_predict(tr, va, te):
            m, t, f1, _ = fit(args.model, tr, va, segment, cfg, seeds[0], device, tag="[held-out run] ")
            p = predict_proba(m, t, prepare_texts(te["text"], segment), cfg["max_length"], cfg["batch_size"] * 2,
                              device, amp=device.type == "cuda")
            return p, f1
        loso = run_loso(train_df, val_df, test_df, fit_predict, args.threshold)
        if loso is None:
            print("\nLeave-one-source-out needs two or more sources; this data has one.")
        else:
            print(f"\nLeave-one-source-out (seed {seeds[0]})\n")
            print(loso_table(loso))

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "config": cfg, "seeds": seeds, "test": aggregated, "histories": histories,
                   "leave_one_source_out": loso}, f, indent=2, ensure_ascii=False)
    print(f"\nreport written to {args.report}")
    return aggregated, loso


if __name__ == "__main__":
    main()

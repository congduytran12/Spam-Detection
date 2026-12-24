"""Fine-tune an encoder for Vietnamese spam detection and report on the Vietnamese test set.

    python data/utils/prepare_vi.py --config data/vietnamese/sources.json     # writes data/clean_vi/
    python train_vi.py --model xlm-roberta-base --seeds 42,43,44 --loso --out models/vi-xlmr
    python train_vi.py --model vinai/phobert-base-v2 --segmenter vncorenlp --out models/vi-phobert

It follows notebooks/loso_threshold_colab.ipynb (AdamW 2e-5, weight decay 0.01, 6% warm-up, 4 epochs, early stopping on
the validation F1 with patience 2, fp16 on a CUDA GPU, threshold 0.5), so the Vietnamese and English runs are comparable.
The Vietnamese numbers are reported on their own and are never mixed with the English results of the README.

What the report contains
- the test set as a whole ("all") and each source (also when there is only one), as mean and standard deviation over
  --seeds;
- for sources with carrier-tagged messages (prepare_vi.py, carrier_regex): the same source without those messages,
  and a rule "tag means spam" for comparison, so the easy operator spam does not hide how the model does on the rest;
- with --loso: each source held out in turn (trained on the others, tested on the held-out source's test split), once
  for every seed, with the same rows for the held-out source (so --loso trains sources x seeds extra models);
- the run_id, the settings and the SHA-256 of the three data files, so that --reuse-report can tell whether a saved
  report is the result of exactly this run.

Everything is written in one step (a stopped run leaves the old file, not half of a new one), and the model folder
carries the run_id of its report and the SHA-256 of its files. Do not start two runs with the same --out or --report.

PhoBERT needs word-segmented input (--segmenter vncorenlp, which needs Java and the package py_vncorenlp: pip install
py_vncorenlp); XLM-R does not. torch and transformers are imported only when a model is trained, so the reporting
functions work without them.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import uuid

import numpy as np
import pandas as pd

DEFAULTS = {"max_length": 256, "batch_size": 32, "epochs": 4, "lr": 2e-5, "weight_decay": 0.01, "warmup": 0.06,
            "patience": 2}
METRICS = ("accuracy", "precision", "recall", "f1", "pr_auc")
META_FILE = "vi_spam.json"
ALL = "all"  # the row of the whole test set; prepare_vi.py does not accept a source of this name
SPLIT_FILES = ("train.csv", "val.csv", "test.csv")
# prepare_vi.py writes a ' in front of a text that a spreadsheet would run as a formula (= + - @); this undoes it exactly
FORMULA_ESCAPED = re.compile(r"^'+[=+\-@\t\r]")


# ----------------------------------------------------------------------------- files

def unescape_formula(text):
    """The text that prepare_vi.escape_formula was given: it took one ' off the front of an escaped text."""
    text = str(text)
    return text[1:] if FORMULA_ESCAPED.match(text) else text


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomically(path, data):
    """Write `data` as JSON in one step: the old file stays until the new one is complete."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def data_fingerprint(folder):
    """SHA-256 of train.csv, val.csv and test.csv: the data that a run was trained and tested on."""
    return {name: sha256_of(os.path.join(folder, name)) for name in SPLIT_FILES}


# ----------------------------------------------------------------------------- text preparation

def make_segmenter(name, cache_dir="vncorenlp"):
    """None for "none"; for "vncorenlp" the RDRSegmenter that PhoBERT was pre-trained with (needs Java)."""
    if name == "none":
        return lambda text: text
    if name == "vncorenlp":
        try:
            import py_vncorenlp
        except ImportError as e:  # it is not in requirements.txt: only PhoBERT needs it
            raise ImportError("--segmenter vncorenlp needs the package py_vncorenlp (pip install py_vncorenlp) and Java "
                              "(for example: apt-get install default-jre); XLM-R does not need either (--segmenter none)"
                              ) from e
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

    Parts: each source (also when there is only one, so that the report says what kind of text the result is about);
    for a source with carrier-tagged messages also the source without them, and the rule "tagged means spam" on the
    whole source. Every name occurs once: a source called like another row would hide that row's numbers."""
    prob = np.asarray(prob, dtype=float)
    y = spam_labels(df)
    rows = [(ALL, spam_metrics(y, prob, threshold))]
    sources = sorted(df["source"].unique())
    carrier = df["carrier"].astype(str).str.lower().eq("true").to_numpy() if "carrier" in df else np.zeros(len(df), bool)
    for source in sources:
        mask = (df["source"] == source).to_numpy()
        rows.append((source, spam_metrics(y[mask], prob[mask], threshold)))
        if carrier[mask].any():
            rows.append((f"{source}, without carrier-tagged messages",
                         spam_metrics(y[mask & ~carrier], prob[mask & ~carrier], threshold)))
            rule = spam_metrics(y[mask], carrier[mask].astype(float), 0.5)
            rule["pr_auc"] = None  # a yes/no rule has no ranking to score
            rows.append((f"{source}, rule: carrier tag means spam", rule))
    names = [name for name, _ in rows]
    clashes = sorted({name for name in names if names.count(name) > 1})
    if clashes:
        raise ValueError(f"two rows of the report are both called {clashes}: a source cannot be named {ALL!r} (the whole "
                         "test set) or like one of the derived rows")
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
    """rows: run_loso() -> markdown in the layout of the README's English table (mean and sd over the seeds).

    A held-out source with carrier-tagged messages has two more lines: the source without those messages, and the
    rule "tag means spam" (so the tagged operator spam does not hide how the model does on the rest)."""
    lines = ["| Unseen source | Accuracy | Precision | Recall | F1 | PR-AUC |", "|---|---|---|---|---|---|"]
    for held_out, entry in rows.items():
        for name, stats in entry["rows"].items():
            lines.append(f"| {name} | " + " | ".join(format_cell(stats[m]) for m in METRICS) + " |")
    return "\n".join(lines)


def run_loso(train, val, test, fit_predict, threshold=0.5, seeds=(0,)):
    """Leave one source out, once for every seed.

    fit_predict(train_df, val_df, test_df, seed) -> (probabilities for test_df, validation F1). The held-out source is in
    neither the training nor the validation frame that the function receives.

    Returns None when there are fewer than two sources; otherwise {held-out source: {"rows": {row name: mean and sd of
    each metric over the seeds}, "val_f1_seen_sources": mean and sd}}. The rows are those of evaluation_rows for the
    held-out source's test split, without "all" (it would repeat the row of the source)."""
    sources = sorted(train["source"].unique())
    if len(sources) < 2:
        return None
    result = {}
    for held_out in sources:
        held_test = test[test["source"] == held_out]
        runs, val_f1s = [], []
        for seed in seeds:
            prob, val_f1 = fit_predict(train[train["source"] != held_out], val[val["source"] != held_out], held_test, seed)
            runs.append([row for row in evaluation_rows(held_test, prob, threshold) if row[0] != ALL])
            val_f1s.append(float(val_f1))
        result[held_out] = {"rows": aggregate_runs(runs),
                            "val_f1_seen_sources": {"mean": float(np.mean(val_f1s)),
                                                    "sd": float(np.std(val_f1s, ddof=1)) if len(val_f1s) > 1 else 0.0}}
    return result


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


def read_meta(model_dir):
    with open(os.path.join(model_dir, META_FILE), encoding="utf-8") as f:
        return json.load(f)


def model_files(folder):
    """Relative paths (with /) of the files under `folder`."""
    return sorted(os.path.relpath(os.path.join(root, name), folder).replace(os.sep, "/")
                  for root, _, names in os.walk(folder) for name in names)


def save_model(model, tokenizer, out_dir, meta):
    """Put the model, the tokenizer and the metadata in out_dir without ever leaving a half-written file there.

    The files are first written to a temporary folder inside out_dir (so on the same disk) and then moved to their place one
    by one (each move is one step), and the metadata comes last. It holds the SHA-256 of the other files, so load_predictor
    can tell a complete set from a mix of two runs (two runs must still not use one out_dir at the same time: the last one
    to finish is what is left). Files that an earlier call of this function put there and that this one does not write any
    more are removed, so that an old weights file cannot be loaded in place of the new one. Other files in out_dir are
    never touched."""
    os.makedirs(out_dir, exist_ok=True)
    stage = tempfile.mkdtemp(dir=out_dir, prefix=".staging-")
    try:
        model.save_pretrained(stage)
        tokenizer.save_pretrained(stage)
        names = model_files(stage)
        hashes = {name: sha256_of(os.path.join(stage, *name.split("/"))) for name in names}
        try:
            earlier = set(read_meta(out_dir).get("files_sha256") or {})
        except (OSError, ValueError):
            earlier = set()
        for name in names:
            target = os.path.join(out_dir, *name.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(os.path.join(stage, *name.split("/")), target)
        write_json_atomically(os.path.join(out_dir, META_FILE), dict(meta, files_sha256=hashes))
        for name in sorted(earlier - set(names) - {META_FILE}):
            try:
                os.remove(os.path.join(out_dir, *name.split("/")))
            except OSError:
                pass
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def verify_model_dir(model_dir, check_hashes=True):
    """The metadata of a folder written by save_model, after checking that each file it lists is there and unchanged. A folder
    with files of two runs, or with a file that was cut short or replaced, is refused. A folder without the list of hashes
    (written by an earlier version of this script) is not checked. With check_hashes=False the files are only looked for
    (reading a large model once more just to decide whether to train takes a while)."""
    meta = read_meta(model_dir)
    for name, expected in (meta.get("files_sha256") or {}).items():
        path = os.path.join(model_dir, *name.split("/"))
        if not os.path.isfile(path) or (check_hashes and sha256_of(path) != expected):
            raise ValueError(f"{model_dir}: {name} is missing, or is not the file that {META_FILE} was written for (the "
                             "folder holds files of two runs, or a file was changed). Train again, or restore the folder.")
    return meta


def load_predictor(model_dir, device=None, batch_size=32):
    """A function texts -> spam probabilities for a folder written by this script (the segmenter is read from it)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    meta = verify_model_dir(model_dir)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    segment = make_segmenter(meta.get("segmenter", "none"))

    def probabilities(texts):
        return predict_proba(model, tokenizer, prepare_texts(texts, segment), meta["max_length"], batch_size, device,
                             amp=device.type == "cuda")

    return probabilities


# ----------------------------------------------------------------------------- command line

def read_stats(folder):
    """stats.json of a folder written by prepare_vi.py, or None for a folder without one (made by hand)."""
    path = os.path.join(folder, "stats.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            stats = json.load(f)
    except ValueError as e:
        raise ValueError(f"{path} is not valid JSON ({e}): the preparation did not finish; run prepare_vi.py again") from e
    if not isinstance(stats, dict):
        raise ValueError(f"{path} does not hold a JSON object: run prepare_vi.py again")
    return stats


def read_splits(folder, limit=None, seed=0):
    """train, val and test as frames.

    When stats.json has the SHA-256 of the files (prepare_vi.py writes it last), the three files must be the ones it lists:
    files of two preparations, or of a preparation that did not finish, are refused. A folder without stats.json is read
    as it is. The texts that prepare_vi.py escaped (a ' in front of those that start with = + - or @, against spreadsheet
    formulas) are given back as they were."""
    stats = read_stats(folder) or {}
    expected = stats.get("files_sha256") or {}
    for name in SPLIT_FILES:
        if name in expected and sha256_of(os.path.join(folder, name)) != expected[name]:
            raise ValueError(f"{os.path.join(folder, name)} is not the file that stats.json was written for (the folder holds "
                             "files of two preparations, or a file was changed); run data/utils/prepare_vi.py again")
    frames = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(os.path.join(folder, f"{name}.csv"), dtype={"text": str, "label": str, "source": str},
                         keep_default_na=False)
        if stats.get("formula_escaped"):
            df["text"] = df["text"].map(unescape_formula)
            df["source"] = df["source"].map(unescape_formula)
        if limit:
            df = df.sample(n=min(limit, len(df)), random_state=seed)
        frames[name] = df.reset_index(drop=True)
    return frames["train"], frames["val"], frames["test"]


def run_settings(args):
    """The settings of a run as they are written in the report (without --reuse-report, which does not change the result)."""
    return json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "reuse_report"}))


def report_is_current(report_path, args):
    """True when report_path is the complete report of exactly this run: it is valid JSON, it was written with the same
    settings and on the same data files, and (with --out) the model folder holds the model of that run. A report cut
    short by an interruption, or left from other settings or other data, is not current."""
    try:
        with open(report_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("args") != run_settings(args) or not saved.get("run_id"):
            return False
        if saved.get("data_sha256") != data_fingerprint(args.data):
            return False
        if args.out:
            meta = verify_model_dir(args.out, check_hashes=False)
            if meta.get("run_id") != saved["run_id"]:
                return False
        return True
    except (OSError, ValueError, AttributeError, TypeError):
        return False


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/clean_vi", help="folder written by data/utils/prepare_vi.py")
    ap.add_argument("--model", default="xlm-roberta-base", help="Hugging Face model id or a local folder")
    ap.add_argument("--segmenter", choices=["none", "vncorenlp"], default="none",
                    help="word segmentation before tokenising; PhoBERT needs vncorenlp, XLM-R none")
    ap.add_argument("--seeds", default="42", help="comma-separated; the report is the mean and sd over them")
    ap.add_argument("--loso", action="store_true",
                    help="also hold out each source in turn, once for every seed (needs two or more sources)")
    ap.add_argument("--out", help="folder for the model of the seed with the best validation F1")
    ap.add_argument("--report", default="results_vi.json")
    ap.add_argument("--reuse-report", action="store_true",
                    help="do nothing when --report already is the complete result of exactly this run (same settings, "
                         "same data files, and the model in --out is the one of that report); otherwise train as usual")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, help="use at most this many rows per split (a quick smoke run)")
    for key, value in DEFAULTS.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.reuse_report and report_is_current(args.report, args):
        with open(args.report, encoding="utf-8") as f:
            saved = json.load(f)
        print(f"{args.report} is the complete result of this run already (run {saved['run_id']}); nothing to train.")
        return saved["test"], saved["leave_one_source_out"]

    import torch

    cfg = {k: getattr(args, k) for k in DEFAULTS}
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_id = uuid.uuid4().hex
    data_sha256 = data_fingerprint(args.data)  # before the data are read: the report names what was read
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df, val_df, test_df = read_splits(args.data, args.limit)
    evaluation_rows(test_df, np.zeros(len(test_df)), args.threshold)  # two rows with one name stop the run now, not after the training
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
                                                    "threshold": args.threshold, "data": args.data, "run_id": run_id})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    aggregated = aggregate_runs(runs)
    print(f"\nTest set, mean and sd over seeds {seeds}, threshold {args.threshold}\n")
    print(markdown_table(aggregated))

    loso = None
    if args.loso:
        def fit_predict(tr, va, te, seed):
            m, t, f1, _ = fit(args.model, tr, va, segment, cfg, seed, device, tag=f"[held-out run, seed {seed}] ")
            p = predict_proba(m, t, prepare_texts(te["text"], segment), cfg["max_length"], cfg["batch_size"] * 2,
                              device, amp=device.type == "cuda")
            return p, f1
        loso = run_loso(train_df, val_df, test_df, fit_predict, args.threshold, seeds)
        if loso is None:
            print("\nLeave-one-source-out needs two or more sources; this data has one.")
        else:
            print(f"\nLeave-one-source-out, mean and sd over seeds {seeds}\n")
            print(loso_table(loso))

    # last, in one step: a report that exists is complete, and its run_id is the one of the model that was saved above
    write_json_atomically(args.report, {"run_id": run_id, "args": run_settings(args), "data_sha256": data_sha256,
                                        "config": cfg, "seeds": seeds, "test": aggregated, "histories": histories,
                                        "leave_one_source_out": loso})
    print(f"\nreport written to {args.report}")
    return aggregated, loso


if __name__ == "__main__":
    main()

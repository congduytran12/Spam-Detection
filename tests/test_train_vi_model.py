import json
import os
import sys

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_vi  # noqa: E402

# Training on a tiny randomly initialised model: it needs no download. These tests run where torch and transformers are
# installed (not in the CI workflow, which only has the light dependencies); the reporting code is tested in test_train_vi.py.

SPAM_WORDS = ["khuyen", "mai", "trung", "thuong", "click", "link", "mien", "phi"]
HAM_WORDS = ["hop", "luc", "an", "trua", "tai", "lieu", "ngay", "mai_sau"]
FILLER = ["toi", "ban", "nha", "da", "va", "la", "cua", "co"]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A 2-layer random RoBERTa with a word-level tokenizer: it needs no download and trains in seconds."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<s>", "</s>"] + SPAM_WORDS + HAM_WORDS + FILLER)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>",
                                                cls_token="<s>", sep_token="</s>")
    cfg = transformers.RobertaConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                     intermediate_size=64, max_position_embeddings=64, pad_token_id=0, num_labels=2)
    folder = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    transformers.RobertaForSequenceClassification(cfg).save_pretrained(folder)
    fast.save_pretrained(folder)
    return str(folder)


def toy(n_per_class, sources=("a",), seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for source in sources:
        for label, words in (("spam", SPAM_WORDS), ("ham", HAM_WORDS)):
            for _ in range(n_per_class):
                text = " ".join(list(rng.choice(words, 2)) + list(rng.choice(FILLER, 3)))
                rows.append({"label": label, "text": text, "source": source, "carrier": False})
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


CFG = dict(train_vi.DEFAULTS, max_length=16, batch_size=16, epochs=6, lr=3e-3, patience=6)


def test_fine_tuning_learns_an_easy_task_and_prediction_order_does_not_depend_on_batching(tiny_model):
    device = torch.device("cpu")
    train, val = toy(80), toy(20, seed=1)
    model, tok, best_f1, history = train_vi.fit(tiny_model, train, val, lambda t: t, CFG, 0, device, log=lambda *_: None)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert best_f1 >= 0.9 and best_f1 == max(h["val_f1"] for h in history)
    texts = val["text"].tolist()
    one = train_vi.predict_proba(model, tok, texts, 16, 1, device)
    many = train_vi.predict_proba(model, tok, texts, 16, 7, device)
    assert one.shape == (len(texts),) and np.allclose(one, many, atol=1e-5)
    assert ((one >= 0) & (one <= 1)).all()
    assert train_vi.spam_metrics(train_vi.spam_labels(val), many)["f1"] >= 0.9


def test_early_stopping_ends_training_after_patience_epochs_without_improvement(tiny_model):
    train, val = toy(20), toy(10, seed=1)
    cfg = dict(CFG, lr=0.0, epochs=6, patience=2)  # lr 0: the validation F1 never improves after the first epoch
    _, _, _, history = train_vi.fit(tiny_model, train, val, lambda t: t, cfg, 0, torch.device("cpu"), log=lambda *_: None)
    assert len(history) == 3


def test_the_segmenter_is_applied_before_tokenising(tiny_model):
    seen = []

    def spy(text):
        seen.append(text)
        return text

    train_vi.fit(tiny_model, toy(4), toy(2, seed=1), spy, dict(CFG, epochs=1), 0, torch.device("cpu"), log=lambda *_: None)
    assert len(seen) == 8 + 4 and all(isinstance(t, str) for t in seen)


def test_command_line_end_to_end_saves_a_model_that_load_predictor_reads_back(tiny_model, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    for name, n in (("train", 40), ("val", 12), ("test", 12)):
        toy(n, sources=("sms", "reviews"), seed=len(name)).to_csv(data / f"{name}.csv", index=False)
    out, report = tmp_path / "model", tmp_path / "report.json"
    train_vi.main(["--data", str(data), "--model", tiny_model, "--seeds", "1,2", "--loso", "--out", str(out),
                   "--report", str(report), "--max-length", "16", "--batch-size", "16", "--epochs", "4", "--lr", "3e-3"])
    shown = capsys.readouterr().out
    assert "Leave-one-source-out" in shown and "| all |" in shown and "| Unseen source |" in shown
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["seeds"] == [1, 2] and set(saved["leave_one_source_out"]) == {"reviews", "sms"}
    assert saved["test"]["all"]["f1"]["mean"] is not None
    meta = json.loads((out / train_vi.META_FILE).read_text(encoding="utf-8"))
    assert meta["segmenter"] == "none" and meta["max_length"] == 16
    predict = train_vi.load_predictor(str(out))
    probs = predict(["khuyen mai click link", "hop luc an trua"])
    assert probs.shape == (2,) and probs[0] > probs[1]


def test_loso_with_a_single_source_says_so(tiny_model, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    for name, n in (("train", 20), ("val", 8), ("test", 8)):
        toy(n).to_csv(data / f"{name}.csv", index=False)
    _, loso = train_vi.main(["--data", str(data), "--model", tiny_model, "--loso", "--report", str(tmp_path / "r.json"),
                             "--max-length", "16", "--epochs", "1"])
    assert loso is None and "needs two or more sources" in capsys.readouterr().out

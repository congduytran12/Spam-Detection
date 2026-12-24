import os
import sys

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_vi  # noqa: E402


def frame(rows):
    """rows: (source, label, carrier)"""
    return pd.DataFrame({"source": [r[0] for r in rows], "label": [r[1] for r in rows],
                         "carrier": [r[2] for r in rows], "text": [f"message {i}" for i in range(len(rows))]})


# ----------------------------------------------------------------------------- metrics

def test_metrics_match_a_hand_count_and_scikit_learn():
    y = [1, 1, 1, 0, 0, 0, 0, 1]
    p = [0.9, 0.8, 0.2, 0.6, 0.1, 0.1, 0.3, 0.5]  # threshold 0.5: predicted 1 1 0 1 0 0 0 1
    m = train_vi.spam_metrics(y, p)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 3)
    assert m["precision"] == 0.75 and m["recall"] == 0.75 and m["f1"] == 0.75 and m["accuracy"] == 0.75
    from sklearn.metrics import average_precision_score
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert (m["n"], m["spam"]) == (8, 4)


def test_a_missing_class_gives_no_pr_auc_and_no_division_error():
    only_ham = train_vi.spam_metrics([0, 0, 0], [0.1, 0.7, 0.2])
    assert only_ham["pr_auc"] is None and only_ham["recall"] == 0.0 and only_ham["precision"] == 0.0
    only_spam = train_vi.spam_metrics([1, 1], [0.9, 0.2])
    assert only_spam["pr_auc"] is None and only_spam["recall"] == 0.5


def test_the_threshold_decides_the_label():
    y, p = [1, 0, 1, 0], [0.4, 0.4, 0.6, 0.6]
    assert train_vi.spam_metrics(y, p, 0.5)["tp"] == 1
    assert train_vi.spam_metrics(y, p, 0.3)["tp"] == 2 and train_vi.spam_metrics(y, p, 0.3)["fp"] == 2


# ----------------------------------------------------------------------------- report

def test_rows_for_one_source_without_carrier_tags_are_just_the_whole_set():
    df = frame([("reviews", "spam", False), ("reviews", "ham", False)] * 3)
    rows = train_vi.evaluation_rows(df, [0.9, 0.1] * 3)
    assert [name for name, _ in rows] == ["all"]


def test_rows_split_by_source_and_report_the_untagged_part_and_the_rule_for_a_source_with_tags():
    rows = [("sms", "spam", True)] * 7 + [("sms", "spam", False)] * 3 + [("sms", "ham", False)] * 10 \
        + [("reviews", "spam", False)] * 4 + [("reviews", "ham", False)] * 6
    df = frame(rows)
    prob = np.array([0.99] * 7 + [0.9, 0.2, 0.2] + [0.1] * 9 + [0.8] + [0.9, 0.9, 0.3, 0.3] + [0.1] * 6)
    named = dict(train_vi.evaluation_rows(df, prob))
    assert list(named) == ["all", "reviews", "sms", "sms, without carrier-tagged messages",
                           "sms, rule: carrier tag means spam"]
    untagged = named["sms, without carrier-tagged messages"]
    assert (untagged["n"], untagged["spam"]) == (13, 3)  # the 7 tagged spam messages are gone
    assert (untagged["tp"], untagged["fn"], untagged["fp"]) == (1, 2, 1)
    rule = named["sms, rule: carrier tag means spam"]
    assert (rule["tp"], rule["fn"], rule["fp"]) == (7, 3, 0)  # catches the tagged spam, nothing else
    assert rule["pr_auc"] is None
    assert named["sms"]["n"] == 20 and named["reviews"]["n"] == 10


def test_a_carrier_column_read_back_from_csv_works():
    df = frame([("sms", "spam", "True"), ("sms", "ham", "False"), ("sms", "ham", "False")])
    named = dict(train_vi.evaluation_rows(df, [0.9, 0.1, 0.2]))
    assert named["sms, rule: carrier tag means spam"]["tp"] == 1


def test_mean_and_sd_over_runs_and_the_table():
    runs = []
    for f1_shift in (0.0, 0.02):
        df = frame([("a", "spam", False), ("a", "ham", False)] * 5)
        runs.append(train_vi.evaluation_rows(df, [0.9 - f1_shift if i == 0 else 0.1 for i in range(10)]))
    agg = train_vi.aggregate_runs(runs)
    assert agg["all"]["f1"]["sd"] == 0.0  # the same decisions in both runs
    table = train_vi.markdown_table(agg)
    assert table.splitlines()[0].startswith("| Test set | Messages (spam) |")
    assert "| all | 10 (5) |" in table
    two = train_vi.mean_sd([{"n": 1, "spam": 1, "accuracy": 0.8, "precision": 1.0, "recall": 0.5, "f1": 0.6, "pr_auc": None},
                            {"n": 1, "spam": 1, "accuracy": 1.0, "precision": 1.0, "recall": 0.7, "f1": 0.8, "pr_auc": None}])
    assert two["accuracy"]["mean"] == pytest.approx(0.9) and two["accuracy"]["sd"] == pytest.approx(0.1414, abs=1e-4)
    assert two["pr_auc"] == {"mean": None, "sd": None}
    assert train_vi.format_cell(two["pr_auc"]) == "n/a"
    assert train_vi.format_cell(two["accuracy"]) == "90.00 ± 14.14%"


def test_loso_never_shows_the_held_out_source_to_training_or_validation_and_tests_only_on_it():
    def make(n):
        rows = [(s, lab, False) for s in ("sms", "email", "reviews") for lab in ("spam", "ham") for _ in range(n)]
        df = frame(rows)
        df["text"] = [f"{s} {i} {n}" for i, s in enumerate(df["source"])]
        return df

    train, val, test = make(6), make(2), make(3)
    seen = []

    def fit_predict(tr, va, te):
        held = set(te["source"])
        assert len(held) == 1
        assert held.isdisjoint(tr["source"]) and held.isdisjoint(va["source"])
        assert set(tr["source"]) == set(va["source"]) == {"sms", "email", "reviews"} - held
        seen.append(held.pop())
        return np.where(te["label"] == "spam", 0.9, 0.1), 0.77

    rows = train_vi.run_loso(train, val, test, fit_predict)
    assert seen == ["email", "reviews", "sms"] and list(rows) == seen
    assert rows["sms"]["f1"] == 1.0 and rows["sms"]["n"] == 6 and rows["sms"]["val_f1_seen_sources"] == 0.77
    table = train_vi.loso_table(rows)
    assert table.splitlines()[0] == "| Unseen source | Accuracy | Precision | Recall | F1 | PR-AUC |"
    assert "| sms | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |" in table


def test_loso_needs_two_sources():
    df = frame([("only", "spam", False), ("only", "ham", False)])
    assert train_vi.run_loso(df, df, df, lambda *a: None) is None


# ----------------------------------------------------------------------------- text

def test_segmenters():
    assert train_vi.make_segmenter("none")("xin chao") == "xin chao"
    with pytest.raises(ValueError, match="unknown segmenter"):
        train_vi.make_segmenter("jieba")
    assert train_vi.prepare_texts(["  a \n b ", 5], lambda t: t.replace(" ", "_")) == ["a_b", "5"]


def test_read_splits_keeps_text_as_text_and_the_carrier_flag(tmp_path):
    for name in ("train", "val", "test"):
        pd.DataFrame({"label": ["spam", "ham"], "text": ["007", "NA"], "source": ["s", "s"], "carrier": [True, False]}
                     ).to_csv(tmp_path / f"{name}.csv", index=False)
    train, _, _ = train_vi.read_splits(str(tmp_path))
    assert train["text"].tolist() == ["007", "NA"] and train["carrier"].tolist() == [True, False]

import hashlib
import json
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

def test_a_single_source_still_gets_a_row_with_its_name_so_the_report_says_what_the_result_is_about():
    df = frame([("reviews", "spam", False), ("reviews", "ham", False)] * 3)
    rows = dict(train_vi.evaluation_rows(df, [0.9, 0.1] * 3))
    assert list(rows) == ["all", "reviews"]
    assert rows["reviews"] == rows["all"] and rows["reviews"]["n"] == 6


@pytest.mark.parametrize("sources", [["all", "sms"], ["all"]])
def test_a_source_called_all_is_refused_instead_of_replacing_the_row_of_the_whole_test_set(sources):
    # once the rows are put in a dict, a source row named "all" would take the place of the whole-test-set row
    df = frame([(s, lab, False) for s in sources for lab in ("spam", "ham")])
    with pytest.raises(ValueError, match="both called"):
        train_vi.evaluation_rows(df, [0.9, 0.1] * len(sources))


def test_a_source_named_like_a_derived_row_is_refused_too():
    df = frame([("sms", "spam", True), ("sms", "ham", False), ("sms, rule: carrier tag means spam", "ham", False)])
    with pytest.raises(ValueError, match="both called"):
        train_vi.evaluation_rows(df, [0.9, 0.1, 0.1])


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
    # the csv gives the strings "True" and "False": the untagged hams must not be taken for tagged (a non-empty string is truthy)
    df = frame([("sms", "spam", "True"), ("sms", "ham", "False"), ("sms", "ham", "False")])
    named = dict(train_vi.evaluation_rows(df, [0.9, 0.1, 0.2]))
    rule = named["sms, rule: carrier tag means spam"]
    assert (rule["tp"], rule["fp"], rule["fn"], rule["tn"]) == (1, 0, 0, 2)
    assert rule["precision"] == 1.0 and rule["recall"] == 1.0 and rule["accuracy"] == 1.0
    untagged = named["sms, without carrier-tagged messages"]
    assert (untagged["n"], untagged["spam"], untagged["tn"]) == (2, 0, 2)
    # the same result when the column was read by pandas from a file (it turns True/False into booleans)
    as_bool = frame([("sms", "spam", True), ("sms", "ham", False), ("sms", "ham", False)])
    assert dict(train_vi.evaluation_rows(as_bool, [0.9, 0.1, 0.2]))["sms, rule: carrier tag means spam"] == rule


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


def loso_frames(n):
    """n messages of each label for each of three sources; the first two spam messages of the sms source carry a tag."""
    df = frame([(s, lab, False) for s in ("sms", "email", "reviews") for lab in ("spam", "ham") for _ in range(n)])
    df["text"] = [f"{s} {i} {n}" for i, s in enumerate(df["source"])]
    tagged = df.index[(df["source"] == "sms") & (df["label"] == "spam")][:2]
    df.loc[tagged, "carrier"] = True
    return df


def test_loso_never_shows_the_held_out_source_to_training_or_validation_and_tests_only_on_it():
    train, val, test = loso_frames(6), loso_frames(2), loso_frames(3)
    seen = []

    def fit_predict(tr, va, te, seed):
        held = set(te["source"])
        assert len(held) == 1
        assert held.isdisjoint(tr["source"]) and held.isdisjoint(va["source"])
        assert set(tr["source"]) == set(va["source"]) == {"sms", "email", "reviews"} - held
        seen.append((held.pop(), seed))
        return np.where(te["label"] == "spam", 0.9, 0.1), 0.77

    result = train_vi.run_loso(train, val, test, fit_predict)
    assert seen == [("email", 0), ("reviews", 0), ("sms", 0)] and list(result) == ["email", "reviews", "sms"]
    assert result["email"]["rows"]["email"]["f1"] == {"mean": 1.0, "sd": 0.0} and result["email"]["rows"]["email"]["n"]["mean"] == 6
    assert result["email"]["val_f1_seen_sources"] == {"mean": 0.77, "sd": 0.0}
    table = train_vi.loso_table(result)
    assert table.splitlines()[0] == "| Unseen source | Accuracy | Precision | Recall | F1 | PR-AUC |"
    assert "| email | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |" in table


def test_loso_runs_every_seed_and_reports_the_mean_and_sd_with_the_untagged_part_and_the_rule():
    train, val, test = loso_frames(6), loso_frames(2), loso_frames(3)  # held-out sms test: 3 spam (2 tagged), 3 ham
    calls = []

    def fit_predict(tr, va, te, seed):
        calls.append((te["source"].iloc[0], seed))
        prob = np.where(te["label"] == "spam", 0.9, 0.1)
        if seed == 2:  # the second seed misses the one spam message that has no operator tag
            prob = np.where((te["label"] == "spam") & ~te["carrier"], 0.1, prob)
        return prob, 0.70 + seed / 100

    result = train_vi.run_loso(train, val, test, fit_predict, seeds=(1, 2))
    assert calls == [(s, seed) for s in ("email", "reviews", "sms") for seed in (1, 2)]  # not just seeds[0]
    assert list(result["sms"]["rows"]) == ["sms", "sms, without carrier-tagged messages",
                                           "sms, rule: carrier tag means spam"]  # no repeated "all" row
    assert list(result["email"]["rows"]) == ["email"]
    whole = result["sms"]["rows"]["sms"]["f1"]
    assert whole["mean"] == pytest.approx(0.9) and whole["sd"] == pytest.approx(0.1414, abs=1e-4)  # 1.0 and 0.8
    untagged = result["sms"]["rows"]["sms, without carrier-tagged messages"]
    assert (untagged["n"]["mean"], untagged["spam"]["mean"]) == (4, 1)
    assert untagged["f1"]["mean"] == pytest.approx(0.5) and untagged["f1"]["sd"] == pytest.approx(0.7071, abs=1e-4)
    rule = result["sms"]["rows"]["sms, rule: carrier tag means spam"]
    assert rule["f1"]["mean"] == pytest.approx(0.8) and rule["f1"]["sd"] == 0.0 and rule["pr_auc"]["mean"] is None
    assert result["sms"]["val_f1_seen_sources"]["mean"] == pytest.approx(0.715)
    assert result["sms"]["val_f1_seen_sources"]["sd"] == pytest.approx(0.00707, abs=1e-5)
    lines = train_vi.loso_table(result).splitlines()
    untagged_line = next(line for line in lines if line.startswith("| sms, without carrier-tagged messages |"))
    assert "87.50 ± 17.68%" in untagged_line and "50.00 ± 70.71%" in untagged_line  # accuracy and F1 as mean ± sd
    rule_line = next(line for line in lines if line.startswith("| sms, rule: carrier tag means spam |"))
    assert rule_line.endswith("| n/a |")  # a yes/no rule has no PR-AUC


def test_loso_needs_two_sources():
    df = frame([("only", "spam", False), ("only", "ham", False)])
    assert train_vi.run_loso(df, df, df, lambda *a: None) is None


# ----------------------------------------------------------------------------- text

def test_segmenters():
    assert train_vi.make_segmenter("none")("xin chao") == "xin chao"
    with pytest.raises(ValueError, match="unknown segmenter"):
        train_vi.make_segmenter("jieba")
    assert train_vi.prepare_texts(["  a \n b ", 5], lambda t: t.replace(" ", "_")) == ["a_b", "5"]


def test_the_phobert_segmenter_says_what_to_install_when_the_package_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "py_vncorenlp", None)  # an import of it now fails, installed or not
    with pytest.raises(ImportError, match=r"pip install py_vncorenlp.*Java"):
        train_vi.make_segmenter("vncorenlp")


def test_read_splits_keeps_text_as_text_and_the_carrier_flag(tmp_path):
    for name in ("train", "val", "test"):
        pd.DataFrame({"label": ["spam", "ham"], "text": ["007", "NA"], "source": ["s", "s"], "carrier": [True, False]}
                     ).to_csv(tmp_path / f"{name}.csv", index=False)
    train, _, _ = train_vi.read_splits(str(tmp_path))
    assert train["text"].tolist() == ["007", "NA"] and train["carrier"].tolist() == [True, False]


# ----------------------------------------------------------------------------- a report that can be trusted

def make_data(folder):
    folder.mkdir()
    for name in ("train", "val", "test"):
        pd.DataFrame({"label": ["spam", "ham"], "text": [f"{name} a", f"{name} b"], "source": ["s", "s"],
                      "carrier": [False, False]}).to_csv(folder / f"{name}.csv", index=False)
    return str(folder)


def save_report(args, run_id="run-1", **extra):
    """What main() writes, without training anything."""
    train_vi.write_json_atomically(args.report, dict({"run_id": run_id, "args": train_vi.run_settings(args),
                                                      "data_sha256": train_vi.data_fingerprint(args.data),
                                                      "test": {"all": "result"}, "leave_one_source_out": None}, **extra))


def test_a_report_is_current_only_for_the_same_settings_and_the_same_data(tmp_path):
    data, report = make_data(tmp_path / "data"), str(tmp_path / "report.json")
    argv = ["--data", data, "--report", report, "--seeds", "1,2"]
    args = train_vi.parse_args(argv)
    assert not train_vi.report_is_current(report, args)  # no report yet
    save_report(args)
    assert train_vi.report_is_current(report, args)
    assert train_vi.report_is_current(report, train_vi.parse_args(argv + ["--reuse-report"]))  # the flag changes nothing
    for change in (["--seeds", "1"], ["--epochs", "9"], ["--loso"], ["--model", "other"], ["--threshold", "0.4"],
                   ["--limit", "5"], ["--segmenter", "vncorenlp"]):
        assert not train_vi.report_is_current(report, train_vi.parse_args(argv + change)), change
    (tmp_path / "data" / "val.csv").write_text("label,text,source,carrier\nspam,something else,s,False\n", encoding="utf-8")
    assert not train_vi.report_is_current(report, args)  # same settings, but the data are not the ones of the report


@pytest.mark.parametrize("content", ['{"run_id": "run-1", "args": {"da', "", "[]", "null", '{"args": {}}'])
def test_a_report_that_is_cut_short_or_has_no_run_id_is_not_current(tmp_path, content):
    data, report = make_data(tmp_path / "data"), str(tmp_path / "report.json")
    args = train_vi.parse_args(["--data", data, "--report", report])
    with open(report, "w", encoding="utf-8") as f:
        f.write(content)
    assert train_vi.report_is_current(report, args) is False  # and no exception


class Saver:
    """Stands in for a model or a tokenizer: save_pretrained writes the given files (and can fail after some of them)."""

    def __init__(self, files, fail_after=None):
        self.files, self.fail_after = files, fail_after

    def save_pretrained(self, folder):
        for i, (name, content) in enumerate(self.files.items(), 1):
            path = os.path.join(folder, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(content)
            if self.fail_after == i:
                raise OSError("disk full")


def sha(content):
    return hashlib.sha256(content).hexdigest()


def test_with_a_model_folder_the_report_must_belong_to_the_model_in_it(tmp_path):
    data, report, out = make_data(tmp_path / "data"), str(tmp_path / "report.json"), tmp_path / "model"
    args = train_vi.parse_args(["--data", data, "--report", report, "--out", str(out)])
    save_report(args, run_id="run-1")
    assert not train_vi.report_is_current(report, args)  # the model of the report is not there
    train_vi.save_model(Saver({"model.safetensors": b"w1"}), Saver({"tokenizer.json": b"t"}), str(out), {"run_id": "run-1"})
    assert train_vi.report_is_current(report, args)
    train_vi.save_model(Saver({"model.safetensors": b"w2"}), Saver({"tokenizer.json": b"t"}), str(out), {"run_id": "run-2"})
    assert not train_vi.report_is_current(report, args)  # a later, unfinished run replaced the model: train again
    train_vi.save_model(Saver({"model.safetensors": b"w1"}), Saver({"tokenizer.json": b"t"}), str(out), {"run_id": "run-1"})
    assert train_vi.report_is_current(report, args)
    os.remove(out / "model.safetensors")  # the weights were deleted from the drive
    assert not train_vi.report_is_current(report, args)


def test_main_with_reuse_report_trains_nothing_when_the_report_is_current(tmp_path, capsys):
    data, report = make_data(tmp_path / "data"), str(tmp_path / "report.json")
    argv = ["--data", data, "--report", report]
    save_report(train_vi.parse_args(argv))
    # no torch is needed for this: the answer is given before anything is loaded
    assert train_vi.main(argv + ["--reuse-report"]) == ({"all": "result"}, None)
    assert "nothing to train" in capsys.readouterr().out


# ----------------------------------------------------------------------------- the model folder

def test_save_model_moves_complete_files_in_and_writes_their_hashes_last(tmp_path):
    out = tmp_path / "model"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    train_vi.save_model(Saver({"model.safetensors": b"weights"}), Saver({"tokenizer.json": b"tok", "sub/vocab.txt": b"v"}),
                        str(out), {"run_id": "r1", "seed": 3})
    meta = train_vi.read_meta(str(out))
    assert meta["run_id"] == "r1" and meta["seed"] == 3
    assert meta["files_sha256"] == {"model.safetensors": sha(b"weights"), "sub/vocab.txt": sha(b"v"),
                                    "tokenizer.json": sha(b"tok")}
    assert (out / "notes.txt").read_text(encoding="utf-8") == "mine"  # what is not the model's is not touched
    assert sorted(os.listdir(out)) == ["model.safetensors", "notes.txt", "sub", "tokenizer.json", "vi_spam.json"]
    assert train_vi.verify_model_dir(str(out))["run_id"] == "r1"


def test_a_save_that_fails_leaves_the_earlier_model_as_it_was(tmp_path):
    out = tmp_path / "model"
    train_vi.save_model(Saver({"model.safetensors": b"old weights"}), Saver({"tokenizer.json": b"old tok"}), str(out),
                        {"run_id": "r1"})
    with pytest.raises(OSError, match="disk full"):
        train_vi.save_model(Saver({"model.safetensors": b"new weights"}), Saver({"tokenizer.json": b"new tok"}, fail_after=1),
                            str(out), {"run_id": "r2"})
    assert train_vi.verify_model_dir(str(out))["run_id"] == "r1"  # the first set is still complete and agrees with its hashes
    assert (out / "model.safetensors").read_bytes() == b"old weights"
    assert sorted(os.listdir(out)) == ["model.safetensors", "tokenizer.json", "vi_spam.json"]  # no staging folder left


def test_save_model_removes_what_its_earlier_save_wrote_and_it_no_longer_writes(tmp_path):
    out = tmp_path / "model"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    train_vi.save_model(Saver({"pytorch_model.bin": b"old"}), Saver({"tokenizer.json": b"t"}), str(out), {"run_id": "r1"})
    train_vi.save_model(Saver({"model.safetensors": b"new"}), Saver({"tokenizer.json": b"t"}), str(out), {"run_id": "r2"})
    # the old weights file cannot be loaded in place of the new one; the user's own file stays
    assert sorted(os.listdir(out)) == ["model.safetensors", "notes.txt", "tokenizer.json", "vi_spam.json"]


def test_a_model_folder_with_a_file_of_another_run_is_refused(tmp_path):
    out = tmp_path / "model"
    train_vi.save_model(Saver({"model.safetensors": b"weights of run 1"}), Saver({"tokenizer.json": b"t"}), str(out),
                        {"run_id": "r1"})
    assert train_vi.verify_model_dir(str(out))["run_id"] == "r1"
    (out / "model.safetensors").write_bytes(b"weights of run 2")  # a second run finished its file after the first one
    with pytest.raises(ValueError, match="model.safetensors is missing, or is not the file"):
        train_vi.verify_model_dir(str(out))
    train_vi.verify_model_dir(str(out), check_hashes=False)  # looking for the files is not reading them
    os.remove(out / "model.safetensors")
    with pytest.raises(ValueError, match="is missing"):
        train_vi.verify_model_dir(str(out), check_hashes=False)
    (out / "vi_spam.json").write_text(json.dumps({"model": "x"}), encoding="utf-8")  # written by an earlier version
    assert train_vi.verify_model_dir(str(out)) == {"model": "x"}

import json
import os
import re
import sys

import pytest

pd = pytest.importorskip("pandas")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data", "utils"))
sys.path.insert(0, ROOT)
import prepare_vi  # noqa: E402
import train_vi  # noqa: E402  (reads what prepare_vi writes: the two have to agree)

SMS = {"name": "sms", "path": "unused", "text": "text", "label": "label", "spam": ["spam"], "ham": ["ham"],
       "carrier_regex": "[\\[(](?:QC|TB)[^\\])]*[\\])]"}
REVIEWS = {"name": "reviews", "path": "unused", "text": "comment", "label": "tag", "spam": ["SPAM", "1"],
           "ham": ["NO-SPAM", "0"]}


def table(**columns):
    return pd.DataFrame(columns, dtype=str)


def test_normalise_composes_vietnamese_letters_and_collapses_whitespace():
    decomposed = "Ngo\u0323\u0302 nha\u0300 "  # base letters followed by combining marks
    assert prepare_vi.normalise(decomposed) == "Ng\u1ed9 nh\u00e0"
    assert prepare_vi.normalise("a \n\t b") == "a b"


def test_labels_are_mapped_ignoring_case_and_unknown_values_are_counted_not_guessed():
    t = table(text=["a", "b", "c", "d"], label=[" SPAM", "Ham", "maybe", "maybe"])
    frame, report = prepare_vi.load_source(SMS, t)
    assert frame["label"].tolist() == ["spam", "ham"]
    assert report == {"rows_in_file": 4, "unknown_label_values": {"maybe": 2}}


def test_numbers_and_the_word_no_spam_are_whole_values():
    t = table(comment=["x", "y", "z"], tag=["NO-SPAM", "1", "0"])
    frame, _ = prepare_vi.load_source(REVIEWS, t)
    assert dict(zip(frame["text"], frame["label"])) == {"x": "ham", "y": "spam", "z": "ham"}


def test_a_value_listed_as_both_classes_or_a_missing_list_is_an_error():
    t = table(text=["a"], label=["spam"])
    with pytest.raises(ValueError, match="both spam and ham"):
        prepare_vi.load_source(dict(SMS, ham=["Spam"]), t)
    with pytest.raises(ValueError, match="both 'spam' and 'ham'"):
        prepare_vi.load_source(dict(SMS, ham=[]), t)


def test_a_missing_column_error_lists_the_columns_of_the_file():
    with pytest.raises(ValueError, match=r"no column 'text'.*\['message', 'label'\]"):
        prepare_vi.load_source(SMS, table(message=["a"], label=["spam"]))


def test_carrier_regex_flags_operator_tags_and_the_example_config_is_valid():
    with open(os.path.join(ROOT, "data", "vietnamese", "sources.example.json"), encoding="utf-8") as f:
        example = json.load(f)["sources"]
    sms = next(s for s in example if s["name"] == "sms")
    t = table(text=["[QC] Khuyen mai 50%", "(TB) Tai khoan cua ban", "[QC", "Chieu nay hop luc 3h", "Goi [TBD] sau"],
              label=["spam"] * 5)
    frame, _ = prepare_vi.load_source(sms, t)
    assert frame["carrier"].tolist() == [True, True, False, False, True]
    # every source of the example config can be read once the columns exist
    for spec in example:
        prepare_vi.label_values(spec)


def test_clean_drops_empty_conflicting_and_duplicate_texts_across_equivalent_encodings():
    composed, decomposed = "Ch\u00e0o b\u1ea1n", "Cha\u0300o ba\u0323n"
    df = pd.DataFrame({
        "label": ["ham", "ham", "spam", "spam", "ham", "spam", "ham"],
        "text": [composed, prepare_vi.normalise(decomposed), "Win now", "win NOW", "", "same", "same"],
        "source": ["a"] * 7, "carrier": [False] * 7})
    cleaned, removed = prepare_vi.clean(df)
    assert sorted(cleaned["text"]) == sorted([composed, "Win now"])
    assert removed == {"empty": 1, "conflicting_label": 2, "duplicate": 2}


def test_split_is_stratified_by_source_and_label_deterministic_and_disjoint():
    rows = [("sms", lab, f"{lab} sms {i}") for lab, n in (("spam", 40), ("ham", 160)) for i in range(n)]
    rows += [("reviews", lab, f"{lab} review {i}") for lab, n in (("spam", 50), ("ham", 50)) for i in range(n)]
    df = pd.DataFrame(rows, columns=["source", "label", "text"])
    df["carrier"] = False
    a, b = prepare_vi.split(df, seed=1), prepare_vi.split(df, seed=1)
    assert all(a[k].equals(b[k]) for k in a)
    assert {k: len(v) for k, v in a.items()} == {"train": 240, "val": 30, "test": 30}
    test = a["test"].groupby(["source", "label"]).size().to_dict()
    assert test == {("reviews", "ham"): 5, ("reviews", "spam"): 5, ("sms", "ham"): 16, ("sms", "spam"): 4}
    texts = [set(v["text"]) for v in a.values()]
    assert not (texts[0] & texts[1]) and not (texts[0] & texts[2]) and not (texts[1] & texts[2])


def test_build_reports_what_was_dropped_and_flagged():
    sms = table(text=["[QC] Khuyen mai"] + [f"tin spam khac {i}" for i in range(9)] + [f"tin thuong {i}" for i in range(40)]
                + ["tin thuong 0"],
                label=["spam"] * 10 + ["ham"] * 41)
    reviews = table(comment=[f"san pham tot {i}" for i in range(20)] + [f"mua ngay {i}" for i in range(20)] + ["lạ"],
                    tag=["0"] * 20 + ["1"] * 20 + ["2"])
    splits, stats = prepare_vi.build([SMS, REVIEWS], seed=3, tables={"sms": sms, "reviews": reviews})
    assert stats["removed"]["duplicate"] == 1
    assert stats["sources"]["reviews"]["unknown_label_values"] == {"2": 1}
    assert stats["carrier_flagged"] == {"sms": 1}
    assert stats["rows"] == {k: len(v) for k, v in splits.items()}
    assert sum(stats["rows"].values()) == 10 + 40 + 40
    for part in splits.values():
        assert set(part["source"]) == {"sms", "reviews"}


def test_suggest_config_picks_the_label_and_text_columns_when_they_are_unambiguous():
    df = pd.DataFrame({"id": ["1", "2", "3", "4"], "comment": ["rat tot, giao hang nhanh", "mua di", "ok", "xau qua nha"],
                       "label": ["NO-SPAM", "SPAM", "NO-SPAM", "SPAM"]})
    spec = prepare_vi.suggest_config(df, "reviews", "x.csv")
    assert (spec["text"], spec["label"]) == ("comment", "label")
    assert spec["spam"] == ["spam"] and spec["ham"] == ["no-spam"]  # NO-SPAM is not mistaken for spam


def test_suggest_config_refuses_to_guess_when_it_is_not_clear():
    two = pd.DataFrame({"text": ["aaa", "bbb"], "a": ["0", "1"], "b": ["1", "0"]})
    with pytest.raises(ValueError, match="2 candidates"):
        prepare_vi.suggest_config(two, "s", "p")
    types = pd.DataFrame({"text": ["aaa", "bbb", "ccc", "ddd"], "kind": ["0", "1", "2", "3"]})
    with pytest.raises(ValueError, match="0 candidates"):
        prepare_vi.suggest_config(types, "s", "p")


def test_command_line_writes_the_splits_and_the_statistics(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw.csv"
    rows = ["text,label"] + [f"khuyen mai so {i},spam" for i in range(30)] + [f"hop luc {i} gio,ham" for i in range(30)]
    raw.write_text("\n".join(rows), encoding="utf-8")
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"sources": [{"name": "sms", "path": str(raw), "text": "text", "label": "label",
                                               "spam": ["spam"], "ham": ["ham"]}]}), encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["prepare_vi.py", "--config", str(config), "--out", str(out), "--seed", "5"])
    prepare_vi.main()
    train = pd.read_csv(out / "train.csv")
    assert list(train.columns) == ["label", "text", "source", "carrier"]
    assert sum(len(pd.read_csv(out / f"{k}.csv")) for k in ("train", "val", "test")) == 60
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["rows"]["train"] == len(train) and stats["carrier_flagged"] == {}
    assert "no text is shared" in capsys.readouterr().out
    # stats.json also says which files it belongs to, and that the texts were escaped
    assert stats["formula_escaped"] is True
    assert stats["files_sha256"] == {f"{k}.csv": prepare_vi.sha256_of(str(out / f"{k}.csv")) for k in ("train", "val", "test")}
    assert [p for p in os.listdir(out) if p.endswith(".tmp")] == []


# ----------------------------------------------------------------------------- spreadsheet formulas

TEXTS_AT_RISK = ["=1+1", "+84 912 345 678", "-5% hom nay", "@home", "\t=cmd", "\r=cmd", "'=quoted", "''+x", "'-", "=", "+"]
TEXTS_NOT_AT_RISK = ["'", "'abc", "hello =1", "Khuyến mãi 50%", "5 + 5 = 10", "", "(+84) 912"]
TRIGGER = re.compile(r"^[=+\-@\t\r]")


def test_texts_that_a_spreadsheet_would_run_get_a_quote_and_get_it_taken_off_exactly():
    for text in TEXTS_AT_RISK:
        escaped = prepare_vi.escape_formula(text)
        assert escaped == "'" + text and not TRIGGER.match(escaped), text
        assert train_vi.unescape_formula(escaped) == text, text
    for text in TEXTS_NOT_AT_RISK:
        assert prepare_vi.escape_formula(text) == text and train_vi.unescape_formula(text) == text, text


def splits_with(texts):
    """A tiny train/val/test set whose texts are the given ones (one source, alternating labels)."""
    def part(chunk):
        return pd.DataFrame({"label": ["spam" if i % 2 else "ham" for i in range(len(chunk))], "text": chunk,
                             "source": "=sms", "carrier": [False] * len(chunk)})
    return {"train": part(texts[:6]), "val": part(texts[6:9]), "test": part(texts[9:])}


def test_the_csv_files_hold_no_formula_and_training_reads_the_original_texts_back(tmp_path):
    texts = TEXTS_AT_RISK + ["Khuyến mãi 50%", "xin chao"]
    splits = splits_with(texts)
    stats = prepare_vi.write_splits(splits, {"rows": {k: len(v) for k, v in splits.items()}}, str(tmp_path / "out"))
    for name in ("train", "val", "test"):
        raw = pd.read_csv(tmp_path / "out" / f"{name}.csv", dtype=str, keep_default_na=False)
        assert not any(TRIGGER.match(cell) for cell in list(raw["text"]) + list(raw["source"]) if cell)
    train, val, test = train_vi.read_splits(str(tmp_path / "out"))
    assert train["text"].tolist() + val["text"].tolist() + test["text"].tolist() == texts
    assert set(train["source"]) == {"=sms"}
    assert stats["formula_escaped"] is True and set(stats["files_sha256"]) == {"train.csv", "val.csv", "test.csv"}


def test_a_folder_made_by_hand_is_read_as_it_is(tmp_path):
    for name in ("train", "val", "test"):
        pd.DataFrame({"label": ["spam", "ham"], "text": ["'=a", "'-b"], "source": ["s", "s"], "carrier": [True, False]}
                     ).to_csv(tmp_path / f"{name}.csv", index=False)
    train, _, _ = train_vi.read_splits(str(tmp_path))  # no stats.json: nothing was escaped, nothing is undone
    assert train["text"].tolist() == ["'=a", "'-b"]


# ----------------------------------------------------------------------------- one complete set of files

def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary_file(tmp_path):
    target = tmp_path / "x.csv"
    target.write_text("old", encoding="utf-8")

    def stops_half_way(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("new, cut sh")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        prepare_vi.write_atomically(str(target), stops_half_way)
    assert target.read_text(encoding="utf-8") == "old" and os.listdir(tmp_path) == ["x.csv"]


def test_training_refuses_files_of_two_preparations_and_a_preparation_that_did_not_finish(tmp_path, monkeypatch):
    out = str(tmp_path / "out")
    first = splits_with([f"first {i}" for i in range(12)])
    prepare_vi.write_splits(first, {"rows": {}}, out)
    assert len(train_vi.read_splits(out)[0]) == 6  # the complete set is read

    # a second preparation is stopped while it writes stats.json: the new csv files and the old stats.json are what is left
    second = splits_with([f"second {i}" for i in range(12)])
    real = prepare_vi.write_atomically

    def stop_at_stats(path, write):
        if path.endswith("stats.json"):
            raise KeyboardInterrupt
        return real(path, write)

    monkeypatch.setattr(prepare_vi, "write_atomically", stop_at_stats)
    with pytest.raises(KeyboardInterrupt):
        prepare_vi.write_splits(second, {"rows": {}}, out)
    with pytest.raises(ValueError, match="not the file that stats.json was written for"):
        train_vi.read_splits(out)

    monkeypatch.setattr(prepare_vi, "write_atomically", real)  # run again: a complete set again
    prepare_vi.write_splits(second, {"rows": {}}, out)
    assert train_vi.read_splits(out)[0]["text"].tolist()[0].startswith("second")

    (tmp_path / "out" / "stats.json").write_text('{"rows": {"train": 6, "va', encoding="utf-8")  # cut short
    with pytest.raises(ValueError, match="did not finish"):
        train_vi.read_splits(out)
    (tmp_path / "out" / "stats.json").write_text("[1, 2]", encoding="utf-8")  # valid JSON, but not what prepare_vi writes
    with pytest.raises(ValueError, match="does not hold a JSON object"):
        train_vi.read_splits(out)


# ----------------------------------------------------------------------------- sources and splits

@pytest.mark.parametrize("name", ["all", "ALL", " All "])
def test_a_source_cannot_be_named_like_the_row_of_the_whole_test_set(name):
    with pytest.raises(ValueError, match="cannot be the name of a source"):
        prepare_vi.validate_specs([dict(SMS, name=name.strip()), REVIEWS])


def test_source_names_must_be_present_and_different_from_each_other():
    with pytest.raises(ValueError, match="two sources are called"):
        prepare_vi.validate_specs([SMS, dict(REVIEWS, name="SMS")])
    for bad in ("", "  ", None, 5):
        with pytest.raises(ValueError, match="needs a name"):
            prepare_vi.validate_specs([dict(SMS, name=bad)])
    prepare_vi.validate_specs([SMS, REVIEWS])  # the usual case is fine
    sms = table(text=["a", "b"], label=["spam", "ham"])
    with pytest.raises(ValueError, match="cannot be the name"):  # and build checks before it reads anything
        prepare_vi.build([dict(SMS, name="all")], tables={"all": sms})


def test_a_carrier_regex_that_is_not_a_regular_expression_names_its_source():
    t = table(text=["a"], label=["spam"])
    for bad in ("([", "*a", 5):
        with pytest.raises(ValueError, match="sms: carrier_regex is not a valid regular expression"):
            prepare_vi.load_source(dict(SMS, carrier_regex=bad), t)


def test_how_many_messages_a_group_gives_to_test_and_validation():
    sizes = {n: prepare_vi.eval_sizes(n, 0.1, 0.1) for n in (1, 2, 3, 4, 5, 10, 15, 20, 40, 160)}
    assert sizes == {1: (0, 0), 2: (1, 0), 3: (1, 1), 4: (1, 1), 5: (1, 1), 10: (1, 1), 15: (2, 2), 20: (2, 2),
                     40: (4, 4), 160: (16, 16)}


def test_small_groups_are_not_missing_from_validation_and_test():
    rows = [("a", "spam", f"a spam {i}") for i in range(3)] + [("a", "ham", f"a ham {i}") for i in range(25)] \
        + [("b", "spam", f"b spam {i}") for i in range(2)] + [("b", "ham", "b ham 0")]
    df = pd.DataFrame(rows, columns=["source", "label", "text"])
    df["carrier"] = False
    parts = prepare_vi.split(df, seed=4)
    count = {k: v.groupby(["source", "label"]).size().to_dict() for k, v in parts.items()}
    assert count["val"][("a", "spam")] == 1 and count["test"][("a", "spam")] == 1 and count["train"][("a", "spam")] == 1
    assert count["test"][("b", "spam")] == 1 and ("b", "spam") not in count["val"] and count["train"][("b", "spam")] == 1
    assert count["train"] == {("a", "ham"): 21, ("a", "spam"): 1, ("b", "ham"): 1, ("b", "spam"): 1}  # 1 alone stays in train
    assert sum(len(v) for v in parts.values()) == len(df)

import json
import os
import sys

import pytest

pd = pytest.importorskip("pandas")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data", "utils"))
import prepare_vi  # noqa: E402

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

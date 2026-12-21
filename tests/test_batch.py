import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import batch  # noqa: E402


def test_csv_with_a_message_column():
    text = 'id,Message\n1,"Win  $1000, now!"\n2,Lunch at 12?\n3,\n'
    assert batch.read_messages(text) == ["Win $1000, now!", "Lunch at 12?"]


def test_other_accepted_column_names_and_a_bom():
    assert batch.read_messages("\ufefftext,label\nhello,ham\n") == ["hello"]


def test_plain_text_is_one_message_per_line():
    assert batch.read_messages("first, with comma\n\n  second \n") == ["first, with comma", "second"]


def test_nothing_to_check_is_an_error():
    for text in ("", "\n\n", "message\n"):
        with pytest.raises(ValueError, match="No messages"):
            batch.read_messages(text)


def test_too_many_messages_is_an_error():
    with pytest.raises(ValueError, match="Too many"):
        batch.read_messages("\n".join("m%d" % i for i in range(batch.MAX_MESSAGES + 1)))


def test_scoring_uses_the_threshold():
    rows = batch.score_messages(["a", "b"], lambda ms: [0.91234567, 0.2], 0.5)
    assert rows == [{"message": "a", "spam_probability": 0.9123, "label": "spam"},
                    {"message": "b", "spam_probability": 0.2, "label": "not spam"}]
    assert batch.score_messages(["a"], lambda ms: [0.5], 0.5)[0]["label"] == "spam"  # equal counts as spam


def test_csv_output_round_trips_and_defuses_formulas():
    rows = [{"message": "=HYPERLINK(\"http://x\")", "spam_probability": 0.9, "label": "spam"},
            {"message": "plain, with comma", "spam_probability": 0.1, "label": "not spam"}]
    out = batch.to_csv(rows)
    assert out.splitlines()[0] == "message,spam_probability,label"
    assert "'=HYPERLINK" in out and '"plain, with comma"' in out


def test_run_file_end_to_end(tmp_path):
    src = tmp_path / "in.csv"
    src.write_text("message\nwin money now\nsee you at lunch\n", encoding="utf-8")
    summary, table, out = batch.run_file(str(src), lambda ms: [0.9 if "win" in m else 0.1 for m in ms], 0.5)
    assert summary == "### 1 of 2 messages flagged as spam"
    assert table == [["win money now", 0.9, "spam"], ["see you at lunch", 0.1, "not spam"]]
    assert open(out, encoding="utf-8").read().splitlines()[1] == "win money now,0.9,spam"


def test_run_file_reports_problems_instead_of_raising(tmp_path):
    assert batch.run_file(None, None, 0.5)[0] == "### Choose a file first"
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    summary, table, out = batch.run_file(str(empty), None, 0.5)
    assert summary.startswith("### No messages found") and table is None and out is None

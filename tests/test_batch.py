import os
import re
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


def test_run_file_warns_about_messages_that_do_not_look_english(tmp_path):
    src = tmp_path / "in.csv"
    src.write_text("message\nwin money now\nChúc mừng bạn đã trúng thưởng một nghìn đô la\nsee you at lunch\n", encoding="utf-8")
    summary, table, out = batch.run_file(str(src), lambda ms: [0.9] * len(ms), 0.5, foreign=lambda m: "Chúc" in m)
    assert summary.startswith("### 3 of 3 messages flagged as spam\n\n")
    assert "1 of 3 messages do not look like English (for example \u201cChúc mừng bạn đã trúng thưởng\u2026\u201d)" in summary
    assert "unreliable" in summary
    assert len(table) == 3 and open(out, encoding="utf-8").read().splitlines()[0] == "message,spam_probability,label"  # the file is unchanged
    summary, _, _ = batch.run_file(str(src), lambda ms: [0.1] * len(ms), 0.5, foreign=lambda m: False)
    assert summary == "### 0 of 3 messages flagged as spam"  # nothing foreign, nothing added


def test_the_note_lists_at_most_three_starts_and_shortens_long_messages():
    note = batch.foreign_note(["a" * 50, "b", "c", "d"], 10)
    assert note.count("\u201c") == 3 and "\u201cd\u201d" not in note and "a" * 30 + "\u2026" in note
    assert note.startswith("\u26a0\ufe0f 4 of 10 messages do not look like English")


def test_the_note_cannot_carry_markdown_from_an_uploaded_message():
    note = batch.foreign_note(["![x](http://example.invalid/a.png) <img src=x> more words here", "line one\n\n# a heading"], 5)
    assert "![" not in note and "](" not in note and "<" not in note.replace("\\<", "") and "\n" not in note
    shown = re.sub(r"\\(.)", r"\1", note)  # what a reader sees once the escapes are rendered
    assert "![x](http://example.invalid/a" in shown and "line one # a heading" in shown

"""Check many messages at once: read a CSV or text file, score every message, write the result as CSV.

No machine-learning imports here, so the logic is tested without the model (tests/test_batch.py).
"""
import csv
import io
import os
import re
import tempfile

MAX_MESSAGES = 500
COLUMNS = ("message", "text", "sms", "body", "content")  # header names accepted for the message column
FIELDS = ("message", "spam_probability", "label")


def read_messages(text):
    """Messages from a CSV with a message/text column, or from a plain text file with one message per line."""
    text = (text or "").lstrip("\ufeff")
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    header = [c.strip().lower() for c in rows[0]] if rows else []
    column = next((header.index(name) for name in COLUMNS if name in header), None)
    if column is not None:
        raw = [r[column] if column < len(r) else "" for r in rows[1:]]
    else:
        raw = text.splitlines()
    messages = [" ".join(m.split()) for m in raw]  # same whitespace cleanup as the training data
    messages = [m for m in messages if m]
    if not messages:
        raise ValueError("No messages found: use a CSV with a 'message' column, or one message per line.")
    if len(messages) > MAX_MESSAGES:
        raise ValueError("Too many messages (%d): the limit is %d per file." % (len(messages), MAX_MESSAGES))
    return messages


def score_messages(messages, probabilities, threshold):
    """One row per message. probabilities(list of str) returns the spam probability of each."""
    probs = probabilities(messages)
    return [{"message": m, "spam_probability": round(p, 4), "label": "spam" if p >= threshold else "not spam"}
            for m, p in zip(messages, probs)]


def safe_cell(value):
    """Spreadsheet programs run a cell that starts with = + - @ as a formula, so such text gets a leading quote."""
    return "'" + value if isinstance(value, str) and value[:1] in ("=", "+", "-", "@") else value


def to_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: safe_cell(v) for k, v in row.items()} for row in rows)
    return out.getvalue()


def excerpt(message, limit=30):
    """The start of a message for the Markdown summary: one line, shortened, with every Markdown character escaped so
    that an uploaded text cannot add an image (which would make the viewer's browser fetch it), a link or a heading."""
    text = " ".join(message.split())
    if len(text) > limit:
        text = text[:limit].rstrip() + "\u2026"
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~&])", r"\\\1", text)


def foreign_note(foreign_messages, total):
    """A warning for the summary: how many messages do not look like English, with the start of the first three."""
    start = ", ".join("\u201c%s\u201d" % excerpt(m) for m in foreign_messages[:3])
    return ("\u26a0\ufe0f %d of %d messages do not look like English (for example %s). The model was trained on English "
            "messages only, so their results are unreliable." % (len(foreign_messages), total, start))


def run_file(path, probabilities, threshold, foreign=None):
    """For the demo's file upload: (summary text, table rows, path of the result CSV).

    foreign(message) -> bool tells which messages do not look like English; the summary then says how many.
    """
    if not path:
        return "### Choose a file first", None, None
    try:
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            messages = read_messages(f.read())
    except ValueError as err:
        return "### %s" % err, None, None
    rows = score_messages(messages, probabilities, threshold)
    out = os.path.join(tempfile.mkdtemp(), "spam_results.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(to_csv(rows))
    flagged = sum(r["label"] == "spam" for r in rows)
    summary = "### %d of %d messages flagged as spam" % (flagged, len(rows))
    odd = [r["message"] for r in rows if foreign and foreign(r["message"])]
    if odd:
        summary += "\n\n" + foreign_note(odd, len(rows))
    return summary, [[r[k] for k in FIELDS] for r in rows], out

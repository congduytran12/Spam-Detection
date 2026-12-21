import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import explain  # noqa: E402


def fake_probabilities(texts):
    """A stand-in model: 'win' adds 0.4, 'free' adds 0.2, 'lunch' takes 0.1 off, starting from 0.2."""
    out = []
    for t in texts:
        words = t.split()
        out.append(min(1.0, max(0.0, 0.2 + 0.4 * ("win" in words) + 0.2 * ("free" in words) - 0.1 * ("lunch" in words))))
    return out


def test_each_word_gets_its_own_impact():
    pairs, truncated = explain.word_impacts("win free lunch now", fake_probabilities)
    assert not truncated
    impacts = dict(pairs)
    odds = explain.log_odds  # the message scores 0.7; without win 0.3, without free 0.5, without lunch 0.8
    assert impacts["win"] == pytest.approx(odds(0.7) - odds(0.3), abs=1e-3)
    assert impacts["free"] == pytest.approx(odds(0.7), abs=1e-3)
    assert impacts["lunch"] == pytest.approx(odds(0.7) - odds(0.8), abs=1e-3) and impacts["lunch"] < 0
    assert impacts["now"] == 0.0


def test_a_saturated_message_still_shows_which_words_matter():
    # 99.995% spam; without "win" 99.9%: the probability moves by 0.001, the log-odds by about 3
    def probs(texts):
        return [0.999 if "win" not in t.split() else 0.99995 for t in texts]

    pairs, _ = explain.word_impacts("you win a prize", probs)
    impacts = dict(pairs)
    assert explain.category(impacts["win"]) == "spam"
    assert explain.category(impacts["prize"]) is None
    assert 0.99995 - 0.999 < 0.02  # the old probability measure would have shown nothing


def test_log_odds_stays_finite_at_the_extremes():
    assert math.isfinite(explain.log_odds(0.0)) and math.isfinite(explain.log_odds(1.0))
    assert explain.log_odds(0.5) == 0 and explain.log_odds(0.9) > 0 > explain.log_odds(0.1)


def test_one_model_call_for_the_message_and_all_variants():
    calls = []

    def probs(texts):
        calls.append(list(texts))
        return [0.5] * len(texts)

    explain.word_impacts("a b c", probs)
    assert calls == [["a b c", "b c", "a c", "a b"]]


def test_one_word_message_cannot_be_scored_without_the_word():
    pairs, _ = explain.word_impacts("win", fake_probabilities)
    assert pairs == [("win", None)]


def test_empty_message():
    assert explain.word_impacts("   ", fake_probabilities) == ([], False)


def test_long_messages_are_cut_after_max_words():
    text = " ".join("w%d" % i for i in range(explain.MAX_WORDS + 5))
    pairs, truncated = explain.word_impacts(text, lambda ts: [0.5] * len(ts))
    assert truncated and len(pairs) == explain.MAX_WORDS + 5
    assert all(i is None for _, i in pairs[explain.MAX_WORDS:]) and pairs[0][1] == 0.0


def test_summary_names_the_strongest_words():
    pairs, _ = explain.word_impacts("win free lunch now", fake_probabilities)
    text = explain.summary(pairs)
    assert text.index("**win**") < text.index("**free**") and "(odds x%.1f)" % math.exp(1.6946) in text
    assert "**lunch** (odds /" in text and "now" not in text


def test_summary_when_nothing_stands_out_and_when_truncated():
    assert "whole" in explain.summary([("a", 0.0), ("b", 0.01)])
    assert "first %d words" % explain.MAX_WORDS in explain.summary([("a", 0.0)], truncated=True)


def test_highlight_adds_spaces_and_groups_by_strength():
    pairs = [("a", 1.5), ("b", 0.5), ("c", 0.0), ("d", -0.5), ("e", -2.0), ("f", None)]
    assert explain.highlight(pairs) == [("a ", "spam"), ("b ", "weak spam"), ("c ", None), ("d ", "weak not spam"),
                                        ("e ", "not spam"), ("f ", None)]
    assert set(explain.COLORS) == {"spam", "weak spam", "not spam", "weak not spam"}

"""Which words make a message look like spam?

Method (occlusion): take every word out in turn and see how much the spam score changes. The score is the
log-odds of spam, not the probability: a message the model is already 99.9% sure about hardly moves in
probability when one word goes, but its log-odds still show which words carry the decision.
A word that lowers the score when it is removed pushes the message towards spam (positive impact),
a word that raises it pushes towards "not spam" (negative impact). An impact of 1.0 means the word
multiplies the odds of spam by about 2.7. It is a hint about what the model reacts to,
not proof of why it was trained that way; words that only work together can look weaker than they are.

No machine-learning imports here, so the logic is tested without the model (tests/test_explain.py).
"""
import math

MAX_WORDS = 60  # one extra model run per word; longer messages are explained for their first words only
MIN_IMPACT = 0.2  # log-odds; smaller changes (odds x1.2) are not worth a mention
CLAMP = 1e-6  # keeps log-odds finite when a probability rounds to 0 or 1


def log_odds(p):
    p = min(max(p, CLAMP), 1 - CLAMP)
    return math.log(p / (1 - p))


def word_impacts(text, probabilities, max_words=MAX_WORDS):
    """([(word, impact)], truncated). probabilities(list of str) returns the spam probability of each text.

    impact = spam log-odds of the whole message minus that of the message without this word. Words after
    max_words and the only word of a one-word message have impact None.
    """
    words = text.split()
    if not words:
        return [], False
    shown = words[:max_words]
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(shown))]
    todo = [i for i, v in enumerate(variants) if v]  # the empty text has nothing to score
    probs = probabilities([" ".join(words)] + [variants[i] for i in todo])
    full = log_odds(probs[0])
    impact = {i: full - log_odds(p) for i, p in zip(todo, probs[1:])}
    pairs = [(w, round(impact[i], 3) if i in impact else None) for i, w in enumerate(shown)]
    pairs += [(w, None) for w in words[max_words:]]
    return pairs, len(words) > max_words


def summary(pairs, truncated=False):
    """One or two sentences naming the strongest words."""
    spammy = sorted((p for p in pairs if p[1] is not None and p[1] >= MIN_IMPACT), key=lambda p: -p[1])[:3]
    safe = sorted((p for p in pairs if p[1] is not None and p[1] <= -MIN_IMPACT), key=lambda p: p[1])[:3]
    parts = []
    if spammy:
        parts.append("Pushing towards spam: " + ", ".join("**%s** (odds x%.1f)" % (w, math.exp(i)) for w, i in spammy) + ".")
    if safe:
        parts.append("Pushing towards not spam: " + ", ".join("**%s** (odds /%.1f)" % (w, math.exp(-i)) for w, i in safe) + ".")
    if not parts:
        parts.append("No single word changes the result much: the decision rests on the message as a whole.")
    if truncated:
        parts.append("Only the first %d words were checked." % MAX_WORDS)
    return " ".join(parts)


STRONG_IMPACT = 1.0  # log-odds; odds x2.7
COLORS = {"spam": "#dc2626", "weak spam": "#fca5a5", "not spam": "#16a34a", "weak not spam": "#86efac"}


def category(impact):
    """The legend entry of a word (None: no highlight)."""
    if impact is None or abs(impact) < MIN_IMPACT:
        return None
    side = "spam" if impact > 0 else "not spam"
    return side if abs(impact) >= STRONG_IMPACT else "weak " + side


def highlight(pairs):
    """Rows for Gradio's HighlightedText: each word followed by a space, with its legend entry."""
    return [(w + " ", category(i)) for w, i in pairs]

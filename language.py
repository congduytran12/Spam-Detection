"""Does a message look like English? The spam model was trained on English messages only, so for another language its
verdict means little (a normal Vietnamese message came out as 61% spam).

A message is reported as not English when it has enough text to judge and either
- most of its letters are not Latin (Chinese, Russian, Arabic, Hindi, ...), or
- two language detectors, langdetect and langid, both name a language other than English with high confidence.

One detector alone is not enough: langdetect called 2.2% of the real English messages in data/sms/ foreign ("Good stuff,
will do." came out as Welsh, "WHO ARE YOU SEEING?" as Somali) and langid 1.9%, but both together only 0.2%.
tests/test_language.py repeats that measurement. It is a hint, not a proof. Slang and messages of fewer than 4 words
are not judged by the detectors (the script rule has its own minimum of 4 letters, because Chinese or Japanese text has
no spaces between words), and a message typed without accents ("ban oi cho minh hoi gia") is often missed.

No machine-learning imports here, so the logic is tested without the model (tests/test_language.py). The two detectors
are optional (pip install langdetect langid); without both of them only the script rule applies.
"""
import logging
import re
import unicodedata
from functools import lru_cache

log = logging.getLogger(__name__)

MIN_WORDS = 4  # fewer words are not judged by the detectors
MIN_LETTERS = 4  # the script rule needs at least this many letters
MIN_CONFIDENCE = 0.9  # each detector must be at least this sure that the message is not English
NON_LATIN_SHARE = 0.5  # share of the letters that are not Latin from which a message counts as foreign
MAX_CHARS = 1000  # only the beginning of a long message is looked at

NAMES = {
    "vi": "Vietnamese", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese",
    "id": "Indonesian", "ms": "Malay", "nl": "Dutch", "pl": "Polish", "tr": "Turkish", "ru": "Russian",
    "uk": "Ukrainian", "ar": "Arabic", "hi": "Hindi", "th": "Thai", "ja": "Japanese", "ko": "Korean",
    "zh": "Chinese", "sv": "Swedish", "da": "Danish", "no": "Norwegian", "fi": "Finnish", "cs": "Czech",
    "ro": "Romanian", "hu": "Hungarian", "el": "Greek", "he": "Hebrew", "tl": "Tagalog",
}


def word_count(text):
    return len(re.findall(r"[^\W\d_]+", text))


def non_latin_share(text):
    """The share of the letters that are not in the Latin script (accented Latin letters such as ạ and ê count as Latin,
    and so do fullwidth ones such as Ａ, which are compared in their normal form)."""
    letters = [c for c in unicodedata.normalize("NFKC", text) if c.isalpha()]
    if not letters:
        return 0.0
    return sum(not unicodedata.name(c, "LATIN").startswith("LATIN") for c in letters) / len(letters)


def langdetect_detector():
    """detect(text) -> (language code, probability) with langdetect, made repeatable with a fixed seed."""
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0

    def detect(text):
        top = detect_langs(text)[0]
        return top.lang, top.prob

    return detect


def langid_detector():
    """detect(text) -> (language code, probability) with langid, probabilities normalised to sum to 1."""
    from langid.langid import LanguageIdentifier, model

    return LanguageIdentifier.from_modelstring(model, norm_probs=True).classify


@lru_cache(maxsize=1)
def default_detectors():
    """The two detectors as a tuple, or () when either library is not installed."""
    try:
        return (langdetect_detector(), langid_detector())
    except ImportError:
        return ()


def no_features(error):
    """True for langdetect's error for a text it has nothing to go on with (only digits, symbols or emoji)."""
    try:
        from langdetect.lang_detect_exception import LangDetectException
    except ImportError:
        return False
    return isinstance(error, LangDetectException)


def base(code):
    return str(code).split("-")[0].lower()  # langdetect says zh-cn and zh-tw where langid says zh


def foreign(text, detectors=None):
    """(True, name) when the message does not look like English, else (False, None).

    name is the language when the detectors agree on it ("Vietnamese"), otherwise None. detectors are functions
    text -> (language code, probability); default_detectors() when None.
    """
    text = " ".join((text or "").split())[:MAX_CHARS]
    letters = sum(c.isalpha() for c in text)
    if letters >= MIN_LETTERS and non_latin_share(text) >= NON_LATIN_SHARE:
        script = True
    elif word_count(text) >= MIN_WORDS:
        script = False
    else:
        return False, None
    if detectors is None:
        detectors = default_detectors()
    votes = []
    for detect in detectors:
        try:
            code, probability = detect(text)
        except Exception as error:
            # No verdict means no warning: this is a hint, so a failing detector must not break the demo. langdetect
            # raises when a text has nothing to go on (only digits); any other failure is logged so it is not hidden.
            if not no_features(error):
                log.warning("language detector failed: %s: %s", type(error).__name__, error)
            return (script, None)
        votes.append((base(code), probability))
    names = {code for code, _ in votes}
    if len(votes) >= 2 and "en" not in names and all(p >= MIN_CONFIDENCE for _, p in votes):
        return True, NAMES.get(names.pop()) if len(names) == 1 else None
    return script, None


def warning(text, detectors=None):
    """The note to show under a verdict (Markdown), or None when the message looks like English."""
    is_foreign, name = foreign(text, detectors)
    if not is_foreign:
        return None
    looks = "looks like %s, not English" % name if name else "does not look like English"
    return ("⚠️ This message %s. The model was trained on English messages only, so its verdict is unreliable." % looks)

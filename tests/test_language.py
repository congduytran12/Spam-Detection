"""language.py: when does a message count as not English? The logic runs with fake detectors; the real ones
(langdetect and langid) are used where they are installed, including on the English messages of data/sms/."""
import csv
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import language  # noqa: E402

VIETNAMESE = "Chúc mừng! Bạn đã trúng thưởng 1000$. Nhấn vào liên kết để nhận quà ngay."


def fake(code, probability=0.99):
    return lambda text: (code, probability)


def test_two_detectors_that_agree_on_another_language_are_believed():
    assert language.foreign(VIETNAMESE, [fake("vi"), fake("vi", 0.95)]) == (True, "Vietnamese")
    assert language.foreign(VIETNAMESE, [fake("zh-cn"), fake("zh")]) == (True, "Chinese")  # langdetect's zh-cn is langid's zh


def test_detectors_that_name_different_languages_still_agree_it_is_not_english():
    assert language.foreign(VIETNAMESE, [fake("it"), fake("fr")]) == (True, None)
    assert language.foreign(VIETNAMESE, [fake("xx"), fake("xx")]) == (True, None)  # a language without a name here


def test_one_detector_is_not_enough_and_neither_is_a_doubt():
    assert language.foreign(VIETNAMESE, [fake("so", 1.0), fake("en", 0.99)]) == (False, None)  # "WHO ARE YOU SEEING?"
    assert language.foreign(VIETNAMESE, [fake("so", 1.0)]) == (False, None)
    assert language.foreign(VIETNAMESE, []) == (False, None)
    assert language.foreign(VIETNAMESE, [fake("vi", 0.6), fake("vi", 0.99)]) == (False, None)
    assert language.foreign(VIETNAMESE, [fake("vi", 0.99), fake("vi", 0.89)]) == (False, None)


def test_a_detector_that_fails_has_no_opinion():
    def broken(text):
        raise ValueError("no features in text")

    assert language.foreign(VIETNAMESE, [fake("vi"), broken]) == (False, None)
    assert language.foreign("12345 67890 11 22 33", [broken, broken]) == (False, None)


def test_a_detector_that_fails_unexpectedly_is_logged_not_hidden(caplog):
    def broken(text):
        raise RuntimeError("model file missing")

    with caplog.at_level("WARNING", logger="language"):
        assert language.foreign(VIETNAMESE, [fake("vi"), broken]) == (False, None)  # still no warning for the user
    assert "RuntimeError" in caplog.text and "model file missing" in caplog.text


def test_a_text_with_nothing_to_go_on_is_not_logged_as_a_failure(caplog):
    errors = pytest.importorskip("langdetect.lang_detect_exception")

    def no_features(text):
        raise errors.LangDetectException(errors.ErrorCode.CantDetectError, "No features in text.")

    with caplog.at_level("WARNING", logger="language"):
        assert language.foreign(VIETNAMESE, [fake("vi"), no_features]) == (False, None)
    assert caplog.text == ""


def test_short_messages_and_empty_ones_are_not_judged():
    sure = [fake("vi"), fake("vi")]
    assert language.foreign("Chào bạn nhé", sure) == (False, None)  # 3 words
    assert language.foreign("", sure) == (False, None) and language.foreign(None, sure) == (False, None)
    assert language.foreign("1000 $ 2024 ?!", sure) == (False, None)
    assert language.foreign("Chào bạn nhé ạ", sure) == (True, "Vietnamese")  # 4 words


def test_a_message_in_another_script_is_foreign_even_without_detectors():
    for text in ("恭喜您中奖了！点击链接立即领取奖金。", "Поздравляем! Вы выиграли подарочную карту.", "تهانينا! لقد ربحت قسيمة", "축하합니다! 상품권에 당첨되셨습니다."):
        assert language.foreign(text, []) == (True, None), text
        assert language.foreign(text, [fake("xx"), fake("yy")]) == (True, None)  # the detectors have nothing to add
    assert language.foreign("恭喜您中奖了！点击链接立即领取奖金。", [fake("zh-cn"), fake("zh")]) == (True, "Chinese")
    assert language.foreign("恭喜", []) == (False, None)  # two letters are too few


def test_accents_and_a_few_foreign_characters_do_not_make_a_message_foreign_by_script():
    assert language.non_latin_share(VIETNAMESE) == 0
    assert language.non_latin_share("Meet me at the café ☕ at noon 日本") < 0.2
    assert language.foreign("Meet me at the café ☕ at noon 日本", []) == (False, None)
    assert language.non_latin_share("123 !?") == 0


def test_only_the_start_of_a_long_message_is_looked_at():
    seen = []

    def spy(text):
        seen.append(text)
        return "vi", 0.99

    message = "start " + "chào bạn " * 500 + "end"
    language.foreign(message, [spy, spy])
    assert seen == [message[: language.MAX_CHARS]] * 2  # the first characters, not the last ones
    assert seen[0].startswith("start") and "end" not in seen[0]


def test_fullwidth_latin_letters_count_as_latin():
    text = "Ｈｅｌｌｏ ｆｒｉｅｎｄ， ｈｏｗ ａｒｅ ｙｏｕ ｔｏｄａｙ"  # English typed with an East Asian input method
    assert language.non_latin_share(text) == 0
    assert language.foreign(text, [fake("en"), fake("en")]) == (False, None)


def test_the_warning_names_the_language_when_it_is_known():
    named = language.warning(VIETNAMESE, [fake("vi"), fake("vi")])
    assert named.startswith("⚠️ This message looks like Vietnamese, not English.") and "unreliable" in named
    unnamed = language.warning(VIETNAMESE, [fake("it"), fake("fr")])
    assert unnamed.startswith("⚠️ This message does not look like English.") and "English messages only" in unnamed
    assert language.warning("Can you send me the slides from this morning's meeting?", [fake("en"), fake("en")]) is None


def test_without_both_libraries_there_are_no_default_detectors(monkeypatch):
    def missing():
        raise ImportError("no langid")

    language.default_detectors.cache_clear()
    monkeypatch.setattr(language, "langid_detector", missing)
    try:
        assert language.default_detectors() == ()
        assert language.foreign(VIETNAMESE) == (False, None)  # nothing to ask
        assert language.foreign("恭喜您中奖了！点击链接立即领取奖金。") == (True, None)  # the script rule needs no library
    finally:
        language.default_detectors.cache_clear()


# ---- the real detectors -----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    pytest.importorskip("langdetect")
    pytest.importorskip("langid")
    language.default_detectors.cache_clear()
    detectors = language.default_detectors()
    assert len(detectors) == 2
    return detectors


ENGLISH = [
    "Congratulations! You have won a $1000 gift card. Click http://bit.ly/claim now to receive your prize.",
    "Hey, are we still meeting for lunch tomorrow at 12?",
    "URGENT: your account has been suspended. Verify your password here to restore access.",
    "Can you send me the slides from this morning's meeting?",
    "Ok lar... Joking wif u oni...",
    "FREE entry in 2 a wkly comp to win FA Cup final tkts 21st May. Text FA to 87121 to receive entry",
]
# written for this test, in the style of spam and everyday messages (not taken from any dataset)
NOT_ENGLISH = {
    "vi": [VIETNAMESE, "Chiều nay bạn có rảnh không? Mình đi ăn trưa nhé.",
           "Tài khoản của bạn đã bị khóa. Vui lòng xác minh mật khẩu tại đây để tiếp tục sử dụng.",
           "Mình đã gửi bài thuyết trình qua email rồi nha, bạn kiểm tra giúp mình.",
           "Hôm nay trời mưa to quá, chắc mình sẽ về muộn một chút."],
    "vi without accents": ["Chuc mung ban da trung thuong 1000$. Bam vao lien ket de nhan qua ngay.",
                           "Chieu nay ban co ranh khong? Minh di an trua nhe.",
                           "Tai khoan cua ban da bi khoa. Vui long xac minh mat khau tai day.",
                           "ban oi cho minh hoi gia san pham nay nhe",
                           "Toi se gui email cho ban vao sang mai, ban nho kiem tra giup toi nhe"],
    "fr": ["Félicitations ! Vous avez gagné un bon d'achat de 1000 €. Cliquez ici pour le recevoir.",
           "Salut, on se retrouve demain à midi pour le déjeuner ?",
           "Votre compte a été suspendu. Veuillez confirmer votre mot de passe pour continuer."],
    "es": ["¡Felicidades! Has ganado un premio de 1000 dólares. Haz clic aquí para reclamarlo.",
           "Hola, ¿nos vemos mañana para almorzar a las doce?",
           "Su cuenta ha sido suspendida. Verifique su contraseña para recuperar el acceso."],
    "de": ["Glückwunsch! Sie haben einen Gutschein über 1000 Euro gewonnen. Jetzt hier klicken.",
           "Hallo, treffen wir uns morgen um zwölf zum Mittagessen?",
           "Ihr Konto wurde gesperrt. Bitte bestätigen Sie Ihr Passwort."],
    "pt": ["Parabéns! Você ganhou um vale de 1000 reais. Clique aqui para resgatar agora.",
           "Oi, vamos almoçar amanhã ao meio-dia?"],
    "id": ["Selamat! Anda memenangkan hadiah 1000 dolar. Klik tautan ini untuk mengambilnya.",
           "Halo, besok kita makan siang bareng jam dua belas ya?"],
    "it": ["Congratulazioni! Hai vinto un buono da 1000 euro. Clicca qui per riceverlo.",
           "Ciao, ci vediamo domani a pranzo alle dodici?"],
    "zh": ["恭喜您中奖了！点击链接立即领取1000元奖金。", "明天中午十二点一起吃饭好吗？"],
    "ja": ["おめでとうございます！1000ドルの商品券が当選しました。こちらをクリックしてください。"],
    "ko": ["축하합니다! 1000달러 상품권에 당첨되셨습니다. 지금 링크를 클릭하세요."],
    "ru": ["Поздравляем! Вы выиграли подарочную карту на 1000 долларов. Нажмите на ссылку.",
           "Привет, встретимся завтра в двенадцать на обед?"],
    "ar": ["تهانينا! لقد ربحت قسيمة بقيمة 1000 دولار. اضغط على الرابط لاستلامها."],
    "hi": ["बधाई हो! आपने 1000 डॉलर का गिफ्ट कार्ड जीता है। अभी लिंक पर क्लिक करें।"],
    "tr": ["Tebrikler! 1000 dolarlık hediye çeki kazandınız. Almak için bağlantıya tıklayın."],
}
NAMED = {"vi": "Vietnamese", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "ru": "Russian", "zh": "Chinese"}


def test_real_detectors_leave_english_alone(real):
    for text in ENGLISH:
        assert language.foreign(text, real) == (False, None), text
        assert language.warning(text, real) is None


def test_real_detectors_recognise_other_languages_and_name_them(real):
    for code, name in NAMED.items():
        text = NOT_ENGLISH[code][0]  # the prize message of each language; the shorter ones are sometimes named differently
        assert language.foreign(text, real) == (True, name), text
        assert language.warning(text, real).startswith("⚠️ This message looks like %s, not English." % name)


def test_real_detectors_find_most_messages_in_other_languages_but_miss_some_typed_without_accents(real):
    """The recall quoted in the README: 28 of these 34 messages (all 5 with Vietnamese accents, 1 of 5 without)."""
    texts = {code: [t for t in messages if language.foreign(t, real)[0]] for code, messages in NOT_ENGLISH.items()}
    total = sum(len(messages) for messages in NOT_ENGLISH.values())
    found = sum(len(messages) for messages in texts.values())
    assert total == 34 and found == 28, (found, total)
    assert len(texts["vi"]) == 5 and len(texts["vi without accents"]) == 1


def test_real_detectors_rarely_call_real_english_messages_foreign(real):
    """The measurement behind the thresholds: the English SMS of the training data."""
    path = os.path.join(ROOT, "data", "sms", "sms_spam.csv")
    if not os.path.exists(path):
        pytest.skip("data/sms/sms_spam.csv is not here")
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        messages = [" ".join(row["text"].split()) for row in csv.DictReader(f)]
    wrong = [m for m in messages if language.foreign(m, real)[0]]
    assert len(messages) > 5000
    assert len(wrong) / len(messages) < 0.005, "%d of %d: %s" % (len(wrong), len(messages), wrong[:5])

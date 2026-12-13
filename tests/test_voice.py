import wave
from io import BytesIO
from types import SimpleNamespace

import pytest

from visual_tutor.voice import NARRATION_RATE, Voice, encode_wav, normalize, pcm_wav


def test_pcm_format_and_bounds():
    result = pcm_wav(b"\0" * 32_000)
    with wave.open(BytesIO(result)) as wa:
        assert (wa.getnchannels(), wa.getsampwidth(), wa.getframerate(), wa.getnframes()) == (
            1,
            2,
            16000,
            16000,
        )
    with pytest.raises(ValueError, match="PCM"):
        pcm_wav(b"\0")


def test_normalize_markdown_keeps_speakable_math():
    assert "пи" in normalize("**Площадь:** $π r^2$.\n```json\nignore\n```")
    assert "ignore" not in normalize("```mermaid\ngraph TD\n```\nВот схема.")


def test_speaks_nested_attention_formula_and_stresses_token_inflections():
    text = normalize(r"Для токенов: \(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}\). Потом softmax.")
    assert "то́кенов" in text
    assert "кэй транспонированная" in text
    assert "делённое на корень из дэ с индексом ка" in text
    assert "софтма́кс" in text
    assert "\\" not in text


def test_math_preserves_inequality_absolute_value_and_root_scope():
    assert normalize(r"$x\neq y$") == "икс не равно игрек"
    assert normalize(r"$|x|=2$", "en") == "absolute value of x equals 2"
    assert normalize(r"$\sqrt{x+y}$") == "корень из икс плюс игрек, конец подкоренного выражения"
    assert normalize(r"$\sqrt{x}+y$") == "корень из икс плюс игрек"


def test_names_initialisms_and_reads_recurrence_in_math_environment():
    spoken = normalize(
        r"RNN и GPT-4. \[\begin{aligned}h_t &= \tanh(W_h h_{t-1} + \hat{x})\end{aligned}\]"
    )
    assert "эр эн эн и джи пи ти́ четыре" in spoken
    assert "гиперболический тангенс" in spoken
    assert "икс с крышкой" in spoken
    assert "формула приведена" not in spoken


@pytest.mark.parametrize(("source", "expected"), [
    ("Такие как Эксперт 1 и Эксперт 2.", "Такие как Эксперт один и Эксперт два."),
    ("Эксперт 12 получает 0,05.", "Эксперт двенадцать получает ноль запятая ноль пять."),
    ("Замеры: 42 и 1024.", "Замеры: сорок два и одна тысяча двадцать четыре."),
    ("Вес g_i.", "Вес джи с индексом ай."),
    (r"Вес \(g_{i+1}\).", "Вес джи с индексом ай плюс один."),
    ("Вес g_{i+1}, затем gᵢ.", "Вес джи с индексом ай плюс один, затем джи с индексом ай."),
    (r"Вес g_2 и прогноз p_{\text{model}}.", "Вес джи с индексом два и прогноз пэ с индексом модели."),
    ("LLM, MoE, GPT-4, RAG и VLM.", "эль эль э́м, мо́ е, джи пи ти́ четыре, ра́г и ви эль э́м."),
    ("Запрос Q, ключ K и значения V.", "Запрос кью, ключ кэй и значения ви."),
    ("Q — запрос. K — ключ. V — значение. A — веса. O — выход.",
     "кью — запрос. кэй — ключ. ви — значение. эй — веса. оу — выход."),
    (r"Берём матрицу **A** и получаем $O=AV$.", "Берём матрицу эй и получаем оу равно эй ви."),
    (r"Из $A_i$ берём строку для Q.", "Из эй с индексом ай берём строку для кью."),
])
def test_speech_normalizer_preserves_numbers_indices_and_technical_names(source, expected):
    assert normalize(source, "ru") == expected


def test_pinned_pronunciations_reach_the_russian_synthesizer(monkeypatch):
    voice = Voice(None, {})
    monkeypatch.setattr(voice, "describe", lambda: {"voices": ["ru", "en"]})

    def render(text, name):
        assert name == "ru"
        assert text == "Эксперт один вычисляет джи с индексом ай. Матрица эй даёт выход оу. Это мо́ е и джи пи ти́."
        return encode_wav(b"\x02\x00" * 100, NARRATION_RATE)

    monkeypatch.setattr(voice, "_synthesize_text", render)
    assert voice.synthesize("Эксперт 1 вычисляет g_i. Матрица A даёт выход O. Это MoE и GPT.", "ru")


def test_mixed_speech_keeps_terms_and_formula_in_one_russian_track(monkeypatch):
    voice = Voice(None, {})
    monkeypatch.setattr(voice, "describe", lambda: {"voices": ["ru", "en"]})
    calls = []

    def render(text, name):
        calls.append((text, name))
        sample = b"\x01\x00" if name == "ru" else b"\x02\x00"
        return encode_wav(sample * 100, NARRATION_RATE)

    monkeypatch.setattr(voice, "_synthesize_text", render, raising=False)
    wav = voice.synthesize(r"Сначала layer normalization, затем \(p_{\text{model}}=\sqrt{x}\).", "ru")
    assert [name for _, name in calls] == ["ru"]
    assert "лэйер нормализ" in calls[0][0]
    assert "с индексом модели" in calls[0][0]
    assert "корень из икс" in calls[0][0]
    with wave.open(BytesIO(wav)) as sound:
        assert sound.readframes(sound.getnframes()) == b"\x01\x00" * 100


def test_whisper_detects_and_decodes_only_selected_languages(tmp_path):
    class Whisper:
        def detect_language(self, **_kwargs):
            return "ko", .52, [("ko", .52), ("en", .33), ("ru", .12)]

        def transcribe(self, _samples, *, language, **_kwargs):
            return [SimpleNamespace(text=language, words=[])], None

    voice = Voice(tmp_path, {})
    voice._stt = Whisper()
    assert voice.recognize(b"\0" * 3200, ("ru", "en")) == ("en", "en")
    assert voice.recognize(b"\0" * 3200, ("ru",)) == ("ru", "ru")


@pytest.mark.parametrize(("confidence", "expected"), [
    (.42, "Объясни mixture of experts, пожалуйста."),
    (.94, "Объясни спектральный миксер, пожалуйста."),
])
def test_mixed_terms_replace_only_aligned_uncertain_words(tmp_path, confidence, expected):
    def word(text, start, end, probability=.96):
        return SimpleNamespace(word=text, start=start, end=end, probability=probability)

    class Whisper:
        def transcribe(self, _samples, *, language, hotwords, **kwargs):
            if language == "ru":
                assert "mixture of experts" in hotwords
                words = [word(" Объясни", .2, .8), word(" спектральный", .9, 1.3, confidence),
                         word(" миксер,", 1.3, 1.8, confidence), word(" пожалуйста.", 1.9, 2.4)]
            else:
                assert hotwords is None
                words = [word(" Explain", .2, .8), word(" mixture", .9, 1.2, .7), word(" of", 1.2, 1.4),
                         word(" experts,", 1.4, 1.8), word(" please.", 1.9, 2.4)]
            return [SimpleNamespace(text="".join(w.word for w in words), words=words)], None

    voice = Voice(tmp_path, {})
    voice._stt = Whisper()
    assert voice.recognize(b"\0" * 32_000, ("ru",)) == (expected, "ru")

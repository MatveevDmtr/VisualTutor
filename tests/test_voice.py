import wave
from io import BytesIO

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
    assert "ка транспонированная" in text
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
    assert "эр эн эн и джи пи ти 4" in spoken
    assert "гиперболический тангенс" in spoken
    assert "икс с крышкой" in spoken
    assert "формула приведена" not in spoken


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
    from types import SimpleNamespace

    class Whisper:
        def detect_language(self, **_kwargs):
            return "ko", .52, [("ko", .52), ("en", .33), ("ru", .12)]

        def transcribe(self, _samples, *, language, **_kwargs):
            return [SimpleNamespace(text=language)], None

    voice = Voice(tmp_path, {})
    voice._stt = Whisper()
    assert voice.recognize(b"\0" * 3200, ("ru", "en")) == ("en", "en")
    assert voice.recognize(b"\0" * 3200, ("ru",)) == ("ru", "ru")

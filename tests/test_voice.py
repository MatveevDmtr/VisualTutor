import wave
from io import BytesIO

import pytest

from visual_tutor.voice import Phrases, normalize, pcm_wav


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


def test_sentence_boundaries_and_markdown():
    phrases = Phrases()
    assert phrases.feed("Площадь круга") == []
    assert phrases.feed(" равна π r². Далее ") == ["Площадь круга равна π r²."]
    assert phrases.finish() == ["Далее"]
    assert "пи" in normalize("**Площадь:** $π r^2$.\n```json\nignore\n```")
    assert "ignore" not in normalize("```mermaid\ngraph TD\n```\nВот схема.")

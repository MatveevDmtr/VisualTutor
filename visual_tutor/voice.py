import logging
import os
import re
import threading
import wave
from io import BytesIO
from pathlib import Path
from typing import Literal

import httpx

from .speech_text import normalize, russian_pronunciation
from .stt_terms import HOTWORDS, has_uncertain_russian_words, restore_english_terms

SAMPLE_RATE = 16_000
NARRATION_RATE = 24_000
MAX_PCM = 2 * SAMPLE_RATE * 90
LOG = logging.getLogger(__name__)
SENTENCE_END = re.compile(r"[.!?…](?=\s)")
Language = Literal["ru", "en"]
LANGUAGES: tuple[Language, ...] = ("ru", "en")
LANGUAGE_NAMES = {"ru": "Russian", "en": "English"}


def text_language(text: str, languages: tuple[Language, ...]) -> Language:
    # Cyrillic in a Russian question often surrounds a longer English technical name.
    if re.search(r"[А-Яа-яЁё]", text) and "ru" in languages:
        return "ru"
    if re.search(r"[A-Za-z]", text) and "en" in languages:
        return "en"
    return languages[0]


def split_spoken_phrases(text: str) -> tuple[list[str], str]:
    """Release complete phrases as model tokens arrive, retaining the unfinished tail."""
    phrases = []
    text = text.lstrip()
    while text:
        boundary = SENTENCE_END.search(text, 20, 320)
        if boundary:
            end = boundary.end()
        elif len(text) > 320:
            end = text.rfind(" ", 0, 300)
            if end <= 0:
                end = 300
        else:
            break
        phrases.append(text[:end])
        text = text[end:].lstrip()
    return phrases, text


def select_voice(requested: str | None, language: Language, available: list[str]) -> str | None:
    return language if requested and language in available else None


def pcm_wav(pcm: bytes) -> bytes:
    if not pcm or len(pcm) % 2 or len(pcm) > MAX_PCM:
        raise ValueError("PCM must be 16-bit mono, 16 kHz, up to 90 seconds")
    return encode_wav(pcm, SAMPLE_RATE)


def encode_wav(pcm: bytes, rate: int) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return buffer.getvalue()


def narration_pcm(wav: bytes) -> bytes:
    with wave.open(BytesIO(wav)) as sound:
        rate = sound.getframerate()
        frames = sound.getnframes()
        if (
            sound.getnchannels() != 1 or sound.getsampwidth() != 2
            or not 8000 <= rate <= 48000 or not 0 < frames <= rate * 55
        ):
            raise ValueError("Invalid narration PCM format or duration")
        pcm = sound.readframes(frames)
    if len(pcm) != 2 * frames:
        raise ValueError("Truncated narration PCM")
    if rate == NARRATION_RATE:
        return pcm
    # Python versions supported by this project include audioop. Only a mixed
    # voice/sample-rate path needs conversion.
    from audioop import ratecv

    return ratecv(pcm, 2, 1, rate, NARRATION_RATE, None)[0]


class Voice:
    def __init__(
        self, stt: Path | None, voices: dict[str, Path], device: str = "cpu", *, silero_url: str | None = None
    ):
        self.stt_path = stt
        self.voices = voices
        self.device = device
        self.silero_url = silero_url
        self._stt = None
        self._phonemizer = None
        self._speakers = {}
        self._speech_lock = threading.Lock()
        self._voice_lock = threading.Lock()

    def describe(self) -> dict:
        available = [name for name in self.voices if self.has_piper_voice(name)]
        if self.silero_url and "ru" not in available:
            available.append("ru")
        return {
            "input": self.stt_path is not None and self.stt_path.is_dir(),
            "voices": available,
        }

    def has_piper_voice(self, name: str) -> bool:
        path = self.voices.get(name)
        return bool(path and path.is_file() and Path(str(path) + ".json").is_file())

    def transcribe(self, pcm: bytes, language: Language | None = None) -> str:
        text, _ = self.recognize(pcm, (language,) if language else LANGUAGES)
        return text

    def recognize(self, pcm: bytes, languages: tuple[Language, ...]) -> tuple[str, Language]:
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_PCM:
            raise ValueError("PCM must be 16-bit mono, 16 kHz, up to 90 seconds")
        if not self.describe()["input"]:
            raise ValueError("Local recognition model is not configured.")
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        with self._speech_lock:
            if self._stt is None:
                from faster_whisper import WhisperModel

                self._stt = WhisperModel(
                    str(self.stt_path),
                    device=self.device,
                    compute_type="int8" if self.device == "cpu" else "float16",
                    local_files_only=True,
                )
            language = languages[0]
            if len(languages) > 1:
                _, _, scores = self._stt.detect_language(audio=samples, vad_filter=True)
                probabilities = dict(scores)
                language = max(languages, key=lambda candidate: probabilities.get(candidate, 0.0))
            def decode(code: Language, *, hints: str | None, timestamps: bool):
                segments, _ = self._stt.transcribe(
                    samples, beam_size=3, vad_filter=True, language=code, hotwords=hints,
                    condition_on_previous_text=False, word_timestamps=timestamps,
                    # Per-segment detection would bypass the selected language list.
                    multilingual=False,
                )
                return list(segments)

            segments = decode(language, hints=HOTWORDS, timestamps=language == "ru")
            text = " ".join(segment.text.strip() for segment in segments).strip()
            if language == "ru":
                primary = [word for segment in segments for word in (segment.words or [])]
                if has_uncertain_russian_words(primary):
                    english = decode("en", hints=None, timestamps=True)
                    alternative = [word for segment in english for word in (segment.words or [])]
                    text = restore_english_terms(primary, alternative)
            return text, language

    def synthesize(self, text: str, name: str) -> bytes:
        available = self.describe()["voices"]
        if name not in available:
            raise ValueError("Selected local voice is unavailable.")
        text = russian_pronunciation(text, self._english_phonemes) if name == "ru" else normalize(text, name)
        if not text:
            return b""
        return self._synthesize_text(text, name)

    @staticmethod
    def _espeak_data() -> Path:
        from piper.phonemize_espeak import ESPEAK_DATA_DIR

        if os.name != "nt":
            return ESPEAK_DATA_DIR
        # The Windows native bridge cannot use a Unicode absolute profile path.
        try:
            data = Path(os.path.relpath(ESPEAK_DATA_DIR))
        except ValueError:
            data = ESPEAK_DATA_DIR
        if not str(data).isascii() or not (data / "phontab").is_file():
            raise RuntimeError("Place the Piper environment under an ASCII path relative to the app")
        return data

    def _english_phonemes(self, word: str) -> str:
        from piper.phonemize_espeak import EspeakPhonemizer

        with self._voice_lock:
            if self._phonemizer is None:
                self._phonemizer = EspeakPhonemizer(self._espeak_data())
            return " ".join("".join(line) for line in self._phonemizer.phonemize("en-us", word))

    def _synthesize_text(self, text: str, name: str) -> bytes:
        if name == "ru" and self.silero_url:
            try:
                with httpx.Client(trust_env=False, timeout=httpx.Timeout(8, connect=1)) as http:
                    response = http.post(self.silero_url, json={"text": text})
                    response.raise_for_status()
                wav = response.content
                with wave.open(BytesIO(wav)) as sound:
                    if sound.getnchannels() != 1 or sound.getsampwidth() != 2 or not sound.getnframes():
                        raise ValueError("Silero must return mono 16-bit PCM")
                return wav
            except (httpx.HTTPError, wave.Error, ValueError, EOFError) as exc:
                LOG.warning("Silero unavailable, using Piper (%s)", type(exc).__name__)
        if not self.has_piper_voice(name):
            raise ValueError("Piper fallback is unavailable.")
        with self._voice_lock:
            if name not in self._speakers:
                from piper import PiperVoice
                self._speakers[name] = PiperVoice.load(self.voices[name], espeak_data_dir=self._espeak_data())
            output = BytesIO()
            with wave.open(output, "wb") as wav:
                self._speakers[name].synthesize_wav(text, wav)
            return output.getvalue()

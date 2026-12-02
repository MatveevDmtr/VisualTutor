import logging
import os
import re
import threading
import wave
from io import BytesIO
from pathlib import Path

import httpx

from .speech_text import MATH_DELIMITERS, MATH_MARK, MATH_SPAN, normalize

SAMPLE_RATE = 16_000
MAX_PCM = 2 * SAMPLE_RATE * 90
HOTWORDS = "attention self-attention softmax backpropagation PyTorch Qwen LoRA gradient descent flow matching"
LOG = logging.getLogger(__name__)


def select_voice(requested: str | None, text: str, available: list[str]) -> str | None:
    if requested != "auto":
        return requested if requested in available else None
    preferred = "ru" if re.search(r"[А-Яа-яЁё]", text) else "en"
    return preferred if preferred in available else next(iter(available), None)


def pcm_wav(pcm: bytes) -> bytes:
    if not pcm or len(pcm) % 2 or len(pcm) > MAX_PCM:
        raise ValueError("PCM must be 16-bit mono, 16 kHz, up to 90 seconds")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return buffer.getvalue()


class Phrases:
    def __init__(self):
        self.tail = ""
        self.fence = None
        self.marker = ""

    def feed(self, text: str) -> list[str]:
        # Retain up to two fence characters when a delimiter crosses stream events.
        text = self.marker + text
        self.marker = ""
        trailing = re.search(r"(?<!\x60)\x60{1,2}$|(?<!~)~{1,2}$", text)
        if trailing:
            self.marker = trailing.group()
            text = text[: trailing.start()]
        for part in re.split(r"(\x60\x60\x60|~~~)", text):
            if part == self.fence:
                self.fence = None
            elif part in ("\x60\x60\x60", "~~~") and self.fence is None:
                self.fence = part
            elif self.fence is None:
                self.tail += part
        result = []
        start = 0
        closing = None
        for match in re.finditer(rf"(?P<math>{MATH_MARK})|[.!?…]\s+(?=\S)|\n[ \t]*(?=\S)", self.tail):
            mark = match["math"]
            if mark:
                if mark == closing:
                    closing = None
                elif closing is None:
                    closing = MATH_DELIMITERS.get(mark)
            elif closing is None:
                phrase = self.tail[start : match.start() + 1].strip()
                if phrase:
                    result.append(phrase)
                start = match.end()
        self.tail = self.tail[start:]
        if len(self.tail) > 320 and closing is None:
            split = self.tail.rfind(" ", 140, 320)
            split = 320 if split < 0 else split
            for formula in MATH_SPAN.finditer(self.tail):
                if formula.start() < split < formula.end():
                    split = formula.end()
                    break
            result.append(self.tail[:split].strip())
            self.tail = self.tail[split:].lstrip()
        return result

    def finish(self) -> list[str]:
        tail, self.tail = self.tail.strip(), ""
        return [tail] if tail else []


class Voice:
    def __init__(
        self, stt: Path | None, voices: dict[str, Path], device: str = "cpu", *, silero_url: str | None = None
    ):
        self.stt_path = stt
        self.voices = voices
        self.device = device
        self.silero_url = silero_url
        self._stt = None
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

    def transcribe(self, pcm: bytes, language: str | None = None) -> str:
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
            segments, _ = self._stt.transcribe(
                samples,
                beam_size=3,
                vad_filter=True,
                language=language,
                hotwords=HOTWORDS,
                condition_on_previous_text=False,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()

    def synthesize(self, text: str, name: str) -> bytes:
        if name not in self.describe()["voices"]:
            raise ValueError("Selected local voice is unavailable.")
        text = normalize(text, name)
        if not text:
            return b""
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
                from piper.phonemize_espeak import ESPEAK_DATA_DIR

                espeak_data = ESPEAK_DATA_DIR
                if os.name == "nt":
                    # The Windows native bridge cannot use a Unicode absolute profile path.
                    try:
                        espeak_data = Path(os.path.relpath(ESPEAK_DATA_DIR))
                    except ValueError:
                        pass  # The Python environment is on a different drive.
                    if not str(espeak_data).isascii() or not (espeak_data / "phontab").is_file():
                        raise RuntimeError(
                            "Place the Piper environment under an ASCII path relative to the app"
                        )
                self._speakers[name] = PiperVoice.load(self.voices[name], espeak_data_dir=espeak_data)
            output = BytesIO()
            with wave.open(output, "wb") as wav:
                self._speakers[name].synthesize_wav(text, wav)
            return output.getvalue()

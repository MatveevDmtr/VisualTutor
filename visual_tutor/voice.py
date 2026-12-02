import os
import re
import threading
import wave
from io import BytesIO
from pathlib import Path

SAMPLE_RATE = 16_000
MAX_PCM = 2 * SAMPLE_RATE * 90
HOTWORDS = "attention self-attention softmax backpropagation PyTorch Qwen LoRA gradient descent flow matching"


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
        self.in_code = False
        self.marker = ""

    def feed(self, text: str) -> list[str]:
        # Retain up to two backticks when a fence is split across stream events.
        text = self.marker + text
        self.marker = ""
        trailing = re.search(r"`{1,2}$", text)
        if trailing and not text.endswith("```"):
            self.marker = trailing.group()
            text = text[: trailing.start()]
        for i, part in enumerate(text.split("```")):
            if i:
                self.in_code = not self.in_code
            if not self.in_code:
                self.tail += part
        result = []
        while match := re.search(r"(?:[.!?…]|\n)\s+(?=\S)", self.tail):
            phrase = self.tail[: match.start() + 1].strip()
            if phrase:
                result.append(phrase)
            self.tail = self.tail[match.end() :]
        if len(self.tail) > 320:
            split = self.tail.rfind(" ", 140, 320)
            split = 320 if split < 0 else split
            result.append(self.tail[:split].strip())
            self.tail = self.tail[split:].lstrip()
        return result

    def finish(self) -> list[str]:
        tail, self.tail = self.tail.strip(), ""
        return [tail] if tail else []


def normalize(text: str, language: str = "ru") -> str:
    text = re.sub(r"```[\s\S]*?(?:```|$)", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    if language == "en":
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1 divided by \2", text)
        text = re.sub(r"\\sqrt\{([^{}]+)\}", r"square root of \1", text)
    else:
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1 делённое на \2", text)
        text = re.sub(r"\\sqrt\{([^{}]+)\}", r"корень из \1", text)
    symbols = {
        "π": " пи ",
        "α": " альфа ",
        "β": " бета ",
        "θ": " тета ",
        "Σ": " сумма ",
        "²": " в квадрате ",
        "³": " в кубе ",
        "^2": " в квадрате ",
        "×": " умножить на ",
        "≤": " меньше или равно ",
        "≥": " больше или равно ",
        "=": " равно ",
        "\\pi": " пи ",
        "\\sum": " сумма ",
        "\\times": " умножить на ",
    }
    if language == "en":
        symbols = dict(
            zip(
                symbols,
                (
                    " pi ",
                    " alpha ",
                    " beta ",
                    " theta ",
                    " sum ",
                    " squared ",
                    " cubed ",
                    " squared ",
                    " times ",
                    " less than or equal to ",
                    " greater than or equal to ",
                    " equals ",
                    " pi ",
                    " sum ",
                    " times ",
                ),
                strict=True,
            )
        )
    for source, spoken in symbols.items():
        text = text.replace(source, spoken)
    return " ".join(re.sub(r"[#`$*{}_|]", " ", text).split())


class Voice:
    def __init__(self, stt: Path | None, voices: dict[str, Path], device: str = "cpu"):
        self.stt_path = stt
        self.voices = voices
        self.device = device
        self._stt = None
        self._speakers = {}
        self._speech_lock = threading.Lock()
        self._voice_lock = threading.Lock()

    def describe(self) -> dict:
        return {
            "input": self.stt_path is not None and self.stt_path.is_dir(),
            "voices": [
                name for name, p in self.voices.items() if p.is_file() and Path(str(p) + ".json").is_file()
            ],
        }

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

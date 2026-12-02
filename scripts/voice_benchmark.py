"""Measure offline voice latency and recognition on a reproducible synthetic corpus."""

import argparse
import json
import re
import statistics
import time
import wave
from array import array
from io import BytesIO
from pathlib import Path

from visual_tutor.config import Settings
from visual_tutor.voice import SAMPLE_RATE, Voice, pcm_wav

CASES = (
    ("ru", "Как работает градиентный спуск в нейронной сети?", ()),
    ("ru", "Чему равна производная от икс в квадрате? Объясни правило.", ()),
    (
        "en",
        "Explain attention, self-attention and cross-attention.",
        ("attention", "self-attention", "cross-attention"),
    ),
    (
        "en",
        "Compare flow matching and a diffusion transformer using conditioning in latent space.",
        ("flow matching", "diffusion transformer", "conditioning", "latent space"),
    ),
    (
        "en",
        "How do denoising, gradient descent, backpropagation and activation patching work?",
        ("denoising", "gradient descent", "backpropagation", "activation patching"),
    ),
    (
        "en",
        "Compare DINO, Qwen, FLUX and LoRA for quantization and pruning in PyTorch.",
        ("DINO", "Qwen", "FLUX", "LoRA", "quantization", "pruning", "PyTorch"),
    ),
    (
        "en",
        "Explain cosine similarity and singular value decomposition.",
        ("cosine similarity", "singular value decomposition"),
    ),
    (
        "ru",
        "Как связаны softmax и attention? Покажи пример self-attention для трёх токенов.",
        ("softmax", "attention", "self-attention"),
    ),
    (
        "ru",
        "Чем отличается backpropagation от gradient descent и как использовать PyTorch?",
        ("backpropagation", "gradient descent", "PyTorch"),
    ),
)


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))


def edits(reference, actual):
    row = list(range(len(actual) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, observed in enumerate(actual, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (expected != observed)))
        row = next_row
    return row[-1]


def percentiles(samples):
    return {
        "p50": round(statistics.median(samples), 3),
        "p95": round(statistics.quantiles(samples, n=20, method="inclusive")[-1], 3),
    }


def pcm_from_wav(wav_bytes):
    with wave.open(BytesIO(wav_bytes)) as wav:
        rate = wav.getframerate()
        source = array("h", wav.readframes(wav.getnframes()))
    samples = array("h", (source[i * rate // SAMPLE_RATE] for i in range(len(source) * SAMPLE_RATE // rate)))
    return samples.tobytes(), len(source) / rate


def main(output: Path):
    settings = Settings()
    voice = Voice(settings.stt_model, {"ru": settings.tts_ru, "en": settings.tts_en}, settings.stt_device)
    if not voice.describe()["input"] or set(voice.describe()["voices"]) != {"ru", "en"}:
        raise SystemExit("Configure local STT and both TTS voices before running the benchmark.")
    output.mkdir(parents=True, exist_ok=True)

    for language, prompt in (("ru", "Привет, это прогрев."), ("en", "Hello, this is a warm-up.")):
        samples, _ = pcm_from_wav(voice.synthesize(prompt, language))
        voice.transcribe(samples, language)

    rows = []
    for index, (language, prompt, terms) in enumerate(CASES, 1):
        now = time.perf_counter()
        audio = voice.synthesize(prompt, language)
        tts_seconds = time.perf_counter() - now
        samples, length = pcm_from_wav(audio)
        now = time.perf_counter()
        recognized = voice.transcribe(samples, language)
        stt_seconds = time.perf_counter() - now

        words, heard = tokens(prompt), tokens(recognized)
        chars, heard_chars = "".join(words), "".join(heard)
        term_text = " " + " ".join(heard) + " "
        recognized_terms = [term for term in terms if " " + " ".join(tokens(term)) + " " in term_text]
        (output / f"{index:02d}-{language}-piper.wav").write_bytes(audio)
        (output / f"{index:02d}-{language}-stt-input.wav").write_bytes(pcm_wav(samples))
        rows.append(
            {
                "language": language,
                "reference": prompt,
                "transcript": recognized,
                "word_edits": edits(words, heard),
                "words": len(words),
                "char_edits": edits(chars, heard_chars),
                "chars": len(chars),
                "terms": terms,
                "recognized_terms": recognized_terms,
                "duration_s": length,
                "stt_s": stt_seconds,
                "stt_rtf": stt_seconds / length,
                "tts_s": tts_seconds,
                "tts_rtf": tts_seconds / length,
            }
        )
        print(
            f"{index:02d} {language}  STT {stt_seconds:.3f}s  TTS {tts_seconds:.3f}s  {recognized}",
            flush=True,
        )

    report = {
        "corpus": "Synthetic Piper speech, Faster Whisper base, warm models, explicit language hint",
        "samples": len(rows),
        "word_error_rate": sum(row["word_edits"] for row in rows) / sum(row["words"] for row in rows),
        "character_error_rate": sum(row["char_edits"] for row in rows) / sum(row["chars"] for row in rows),
        "term_accuracy": sum(len(row["recognized_terms"]) for row in rows)
        / sum(len(row["terms"]) for row in rows),
    }
    for key in ("stt_s", "stt_rtf", "tts_s", "tts_rtf"):
        report[key] = percentiles([row[key] for row in rows])
    (output / "report.json").write_text(
        json.dumps(report | {"cases": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)

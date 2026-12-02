"""Serve the installed Silero Russian voice over a loopback socket."""

import argparse
import hashlib
import json
import logging
import re
import wave
from array import array
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path

RATE = 24_000
MAX_TEXT = 1800
MAX_BODY = 16_384
STRESS = re.compile("([АЕЁИОУЫЭЮЯаеёиоуыэюя])\u0301")
LOG = logging.getLogger(__name__)


def start(model_path: Path, checksum: str, speaker: str, port: int) -> None:
    import torch

    with model_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != checksum.lower():
            raise ValueError("Silero model SHA-256 does not match")
    torch.set_num_threads(4)
    model = torch.package.PackageImporter(str(model_path)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))

    def synthesize(text: str) -> bytes:
        with torch.inference_mode():
            samples = model.apply_tts(
                text=STRESS.sub(r"+\1", text),
                speaker=speaker,
                sample_rate=RATE,
                put_accent=True,
                put_yo=True,
            )
        pcm = array("h", samples.clamp(-1, 1).mul(32767).to(torch.int16).tolist())
        buffer = BytesIO()
        with wave.open(buffer, "wb") as snd:
            snd.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            snd.writeframes(pcm.tobytes())
        return buffer.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def log_message(self, *_args):
            pass

        def allowed(self) -> bool:
            return self.headers.get("Host") == f"127.0.0.1:{port}" and "Origin" not in self.headers

        def reply(self, body: bytes, media_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed():
                self.send_error(403)
            elif self.path == "/health":
                body = json.dumps({"model": "silero-v5_6_ru", "speaker": speaker, "sample_rate": RATE})
                self.reply(body.encode(), "application/json")
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.allowed():
                self.send_error(403)
                return
            if self.path != "/synthesize":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= MAX_BODY:
                    raise ValueError("Invalid request body")
                payload = json.loads(self.rfile.read(size))
                text = payload.get("text") if isinstance(payload, dict) else None
                if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_TEXT:
                    raise ValueError("Invalid input text")
            except (ValueError, OSError):
                self.send_error(400)
                return
            try:
                wav = synthesize(text)
            except (RuntimeError, ValueError, TypeError, KeyError) as exc:
                LOG.warning("Silero synthesis failed (%s)", type(exc).__name__)
                self.send_error(500)
                return
            self.reply(wav, "audio/wav")

    synthesize("Проверяем озвучивание русской речи.")
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Silero v5_6_ru ready on loopback port {port}, speaker {speaker}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--speaker", default="xenia")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    start(args.model, args.sha256, args.speaker, args.port)

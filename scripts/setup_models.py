"""Install the pinned, local inference models and verify every downloaded file."""

import hashlib
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "models"
WHISPER = "Systran/faster-whisper-base/resolve/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
PIPER = "rhasspy/piper-voices/resolve/670c4b326e8dfbdbbe6c14a9c5f56d4bb93dcd05"
E5 = "Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"

FILES = (
    (
        "whisper-base/config.json",
        f"{WHISPER}/config.json",
        "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a",
    ),
    (
        "whisper-base/model.bin",
        f"{WHISPER}/model.bin",
        "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
    ),
    (
        "whisper-base/tokenizer.json",
        f"{WHISPER}/tokenizer.json",
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
    ),
    (
        "whisper-base/vocabulary.txt",
        f"{WHISPER}/vocabulary.txt",
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    ),
    (
        "piper/ru_RU-irina-medium.onnx",
        f"{PIPER}/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx",
        "8ff38212d23da300bbe3705c645e6e5b9475f0bfde01558eb17813e22acaaaaa",
    ),
    (
        "piper/ru_RU-irina-medium.onnx.json",
        f"{PIPER}/ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx.json",
        "c2ec28bb38e2b59e93b959b3e40348c1afebbd272f30fed5d41205d08e98a9d7",
    ),
    (
        "piper/en_US-lessac-medium.onnx",
        f"{PIPER}/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
    ),
    (
        "piper/en_US-lessac-medium.onnx.json",
        f"{PIPER}/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
        "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
    ),
    (
        "e5-small/tokenizer.json",
        f"{E5}/tokenizer.json",
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
    (
        "e5-small/model_quantized.onnx",
        f"{E5}/onnx/model_quantized.onnx",
        "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    ),
)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def install(item: tuple[str, str, str]) -> str:
    target, source, checksum = item
    path = ROOT / target
    if path.is_file() and sha256(path) == checksum:
        return target
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
    try:
        with urlopen(f"https://huggingface.co/{source}", timeout=90) as response, staged.open("wb") as handle:
            shutil.copyfileobj(response, handle, 1024 * 1024)
        if sha256(staged) != checksum:
            raise ValueError(f"Checksum mismatch for {target}")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return target


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        for target in pool.map(install, FILES):
            print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python scripts/setup_models.py")
    main()

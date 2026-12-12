"""Скачивает русскую и английскую модели Vosk (ONNX) с Hugging Face.

Официальный сайт ``alphacephei.com`` может быть недоступен из сети, поэтому
берём зеркала на Hugging Face. Формат — ONNX для ``sherpa-onnx``.

Модели не хранятся в git и кладутся в ``models/vosk/``.

Example:
    python scripts/download_vosk.py
    python scripts/download_vosk.py --lang ru
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download

RU_REPO = "alphacep/vosk-model-small-ru"
RU_DIR = "vosk-model-small-ru"
RU_FILES = [
    "am/encoder.onnx",
    "am/decoder.onnx",
    "am/joiner.onnx",
    "lang/tokens.txt",
    "test.wav",
    "README.md",
]

EN_REPO = "csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26"
EN_DIR = "vosk-model-small-en"
EN_FILES = [
    "encoder-epoch-99-avg-1.onnx",
    "decoder-epoch-99-avg-1.onnx",
    "joiner-epoch-99-avg-1.onnx",
    "tokens.txt",
    "test_wavs/0.wav",
    "test_wavs/trans.txt",
    "README.md",
]


def download(repo: str, destination: Path, files: list[str]) -> None:
    """Скачивает набор файлов модели."""
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Скачивание {repo} -> {destination}")
    snapshot_download(
        repo_id=repo,
        local_dir=destination,
        allow_patterns=files,
    )


def main() -> None:
    """Скачивает выбранные модели в ``models/vosk/``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["all", "ru", "en"], default="all")
    parser.add_argument("--root", default="models/vosk")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1] / args.root
    if args.lang in {"all", "ru"}:
        download(RU_REPO, root / RU_DIR, RU_FILES)
    if args.lang in {"all", "en"}:
        download(EN_REPO, root / EN_DIR, EN_FILES)
    print(f"Готово: {root}")


if __name__ == "__main__":
    main()

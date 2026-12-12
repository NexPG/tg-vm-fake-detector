"""Скачивает русскую модель Vosk (ONNX) с Hugging Face.

Официальный сайт ``alphacephei.com`` может быть недоступен из сети, поэтому
берём ту же модель из зеркала ``alphacep/vosk-model-small-ru`` на Hugging
Face. Формат — ONNX для ``sherpa-onnx``: это та же компактная русская модель
Vosk (Zipformer2), просто не в Kaldi-упаковке.

Модель не хранится в git и кладётся в ``models/vosk/``.

Example:
    python scripts/download_vosk.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download

REPO_ID = "alphacep/vosk-model-small-ru"
DEFAULT_DIR = "models/vosk/vosk-model-small-ru"

FILES = [
    "am/encoder.onnx",
    "am/decoder.onnx",
    "am/joiner.onnx",
    "lang/tokens.txt",
    "test.wav",
    "README.md",
]


def main() -> None:
    """Скачивает файлы модели в ``models/vosk/``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=DEFAULT_DIR)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    destination = root / args.dest
    destination.mkdir(parents=True, exist_ok=True)

    print(f"Скачивание {REPO_ID} -> {destination}")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=destination,
        allow_patterns=FILES,
    )
    print(f"Готово: {destination}")


if __name__ == "__main__":
    main()

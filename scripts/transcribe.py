"""Распознаёт речь в аудиофайле и печатает расшифровку.

Example:
    python scripts/transcribe.py demo/asr_fake.mp3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.audio.asr import VoskTranscriber  # noqa: E402


def main() -> None:
    """Запускает распознавание."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Путь к аудиофайлу")
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()

    transcriber = VoskTranscriber(args.model_dir)
    print(transcriber.transcribe(args.audio))


if __name__ == "__main__":
    main()

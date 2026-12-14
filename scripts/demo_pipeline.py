"""Демонстрация полного пайплайна без Telegram: текст или аудио → ответ.

Example:
    python scripts/demo_pipeline.py --audio demo/asr_fake.mp3
    python scripts/demo_pipeline.py --text "Путин подписал закон"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.audio.asr import VoskTranscriber  # noqa: E402
from fake_detector.gate import SensitiveTopicGate  # noqa: E402
from fake_detector.service import (  # noqa: E402
    ClassifyService,
    SklearnClassifier,
    TransformerClassifier,
    build_service,
)


def main() -> None:
    """Запускает демонстрацию."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--audio")
    group.add_argument("--image")
    parser.add_argument(
        "--model",
        choices=["svc", "transformer"],
        default=None,
        help="svc — быстрый линейный классификатор, transformer — RuBERT",
    )
    args = parser.parse_args()

    if args.model is None:
        service = build_service()
    else:
        classifier = (
            SklearnClassifier() if args.model == "svc" else TransformerClassifier()
        )
        service = ClassifyService(
            classifier,
            gate=SensitiveTopicGate(),
            transcriber=VoskTranscriber(),
        )

    if args.image is not None:
        result = service.classify_image(Path(args.image).read_bytes(), "image/jpeg")
    elif args.text is not None:
        result = service.classify_text(args.text)
    else:
        result = service.classify_audio(Path(args.audio).read_bytes())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

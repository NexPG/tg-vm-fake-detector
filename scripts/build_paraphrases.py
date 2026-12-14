"""Строит парафразы обратным переводом RU→EN→RU для аугментации.

Опора: Sennrich et al. (2016) и SMF из «Truth over Tricks» (2025):
перефразирование заставляет модель опираться на смысл, а не на формулировку.

Перевод идёт в два прохода с чекпоинтами: при падении по памяти скрипт
продолжает с последнего сохранённого батча.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import MarianMTModel, MarianTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("build_paraphrases")

RU_EN = "Helsinki-NLP/opus-mt-ru-en"
EN_RU = "Helsinki-NLP/opus-mt-en-ru"


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10000, help="сколько текстов")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--out",
        default="data/prepared_datasets/paraphrases_train.csv",
        help="куда сохранить парафразы",
    )
    parser.add_argument("--restart", action="store_true", help="начать заново")
    return parser.parse_args()


def translate_stream(
    texts: list[str],
    tokenizer: MarianTokenizer,
    model: MarianMTModel,
    device: str,
    batch_size: int,
    checkpoint: Path,
) -> None:
    """Переводит тексты батчами и дописывает результат в CSV."""
    done = 0
    if checkpoint.exists():
        done = len(pd.read_csv(checkpoint, usecols=["translated"]))
        logger.info("продолжаю с %d / %d", done, len(texts))
    else:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for start in range(done, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_length=128, num_beams=1)
        translated = tokenizer.batch_decode(generated, skip_special_tokens=True)
        pd.DataFrame({"translated": translated}).to_csv(
            checkpoint,
            mode="a",
            header=not checkpoint.exists(),
            index=False,
        )
        if (start // batch_size) % 50 == 0:
            logger.info(
                "переведено %d / %d", min(start + batch_size, len(texts)), len(texts)
            )


def main() -> None:
    """Строит парафразы и сохраняет CSV."""
    args = parse_args()
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "final_train.csv")
    per_group = max(1, args.limit // (2 * train["source"].nunique()))
    parts = [
        group.sample(n=min(len(group), per_group), random_state=SEED)
        for _, group in train.groupby(["source", "label"])
    ]
    sample = pd.concat(parts).reset_index(drop=True)
    logger.info("взято %d текстов", len(sample))

    cache_dir = ROOT / "data" / "prepared_datasets" / "paraphrase_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    english_path = cache_dir / "en.csv"
    russian_path = cache_dir / "ru.csv"
    if args.restart:
        for path in (english_path, russian_path):
            path.unlink(missing_ok=True)

    def rows(path: Path) -> int:
        if not path.exists():
            return 0
        return len(pd.read_csv(path, usecols=["translated"]))

    if rows(english_path) < len(sample):
        forward_tokenizer = MarianTokenizer.from_pretrained(RU_EN)
        forward_model = MarianMTModel.from_pretrained(RU_EN).to(args.device).eval()
        started = time.perf_counter()
        translate_stream(
            sample["text"].tolist(),
            forward_tokenizer,
            forward_model,
            args.device,
            args.batch_size,
            english_path,
        )
        logger.info("RU→EN за %.1f c", time.perf_counter() - started)
        del forward_model, forward_tokenizer
    else:
        logger.info("RU→EN уже готов, пропускаю")

    english = pd.read_csv(english_path)["translated"].astype(str).tolist()
    if rows(russian_path) < len(english):
        backward_tokenizer = MarianTokenizer.from_pretrained(EN_RU)
        backward_model = MarianMTModel.from_pretrained(EN_RU).to(args.device).eval()
        started = time.perf_counter()
        translate_stream(
            english,
            backward_tokenizer,
            backward_model,
            args.device,
            args.batch_size,
            russian_path,
        )
        logger.info("EN→RU за %.1f c", time.perf_counter() - started)
        del backward_model, backward_tokenizer
    else:
        logger.info("EN→RU уже готов, пропускаю")

    result = pd.DataFrame(
        {
            "text": pd.read_csv(russian_path)["translated"]
            .astype(str)
            .iloc[: len(sample)],
            "original": sample["text"].astype(str),
            "label": sample["label"],
            "source": sample["source"],
        }
    )
    result["text"] = result["text"].str.strip()
    result = result[result["text"].str.len() > 10].copy()
    original = result["original"].str.strip().str.lower()
    paraphrase = result["text"].str.lower()
    ratio = paraphrase.str.len() / original.str.len().clip(lower=1)
    keep = (paraphrase != original) & ratio.between(0.5, 2.0)
    result = result[keep].reset_index(drop=True)
    logger.info("осталось %d парафраз", len(result))

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    logger.info("сохранено: %s", path)


if __name__ == "__main__":
    main()

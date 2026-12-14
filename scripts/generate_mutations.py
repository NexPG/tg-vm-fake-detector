"""Генерирует ложные заголовки мутацией чисел в реальных новостях.

Берём реальный заголовок с числом и заменяем число на заведомо нереальное.
Стиль остаётся нативным, метка — фейк. Без LLM.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/prepared_datasets/v7/train.csv")
    parser.add_argument("--test", default="data/prepared_datasets/v7/test.csv")
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument(
        "--out", default="data/prepared_datasets/v8/synthetic_mutation.csv"
    )
    return parser.parse_args()


DATE_WORDS = (
    "январ",
    "феврал",
    "март",
    "апрел",
    "май",
    "мая",
    "июн",
    "июл",
    "август",
    "сентябр",
    "октябр",
    "ноябр",
    "декабр",
    "год",
    "года",
    "году",
    "лет",
    "век",
    "века",
    "веке",
)


def mutate(text: str) -> str | None:
    """Меняет первое число на заведомо нереальное."""
    match = NUMBER_RE.search(text)
    if not match:
        return None
    start, end = match.span()
    previous = text[start - 1] if start > 0 else " "
    following = text[end] if end < len(text) else " "
    if (
        previous.isalpha()
        or following.isalpha()
        or previous in "-/"
        or following in "-/"
    ):
        return None
    context = text[max(0, end - 2) : end + 16].lower()
    if any(word in context for word in DATE_WORDS):
        return None
    raw = match.group(0).replace(",", ".")
    try:
        value = float(raw)
    except ValueError:
        return None
    if value < 3 or value >= 1_000_000:
        return None
    replacement = str(int(value * 10 + 777))
    mutated = text[:start] + replacement + text[end:]
    return mutated if mutated != text else None


def main() -> None:
    """Собирает мутации и сохраняет CSV."""
    args = parse_args()
    frames = [
        pd.read_csv(ROOT / args.train),
        pd.read_csv(ROOT / args.test),
    ]
    real = pd.concat(frames, ignore_index=True)
    real = real[(real["label"] == 0) & real["source"].str.startswith("taiga")]
    rows: list[str] = []
    seen: set[str] = set()
    for text in real["text"].astype(str):
        mutated = mutate(text)
        if not mutated or mutated.lower() in seen:
            continue
        if not (35 <= len(mutated) <= 180):
            continue
        seen.add(mutated.lower())
        rows.append(mutated)
        if len(rows) >= args.limit:
            break
    frame = pd.DataFrame({"text": rows, "label": 1, "source": "synthetic_mutation"})
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print("сохранено", len(frame), "->", path)


if __name__ == "__main__":
    main()

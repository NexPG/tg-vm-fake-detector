"""Генерирует заведомо фейковые новости в стиле задачи.

Темы: кино, знаменитости, техника, гаджеты, наука, космос, животные, еда,
погода. Политика, религия, война и 18+ исключены промптом и фильтром.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402

SYSTEM = (
    "Ты редактор сатирического новостного агентства. Придумываешь заведомо "
    "ложные, но оформленные как настоящие новости заголовки на русском языке. "
    "Строго без политики, религии, войны, насилия, 18+ и оскорблений."
)
USER = (
    "Придумай {count} заведомо фейковых новостей на русском.\n"
    "Темы: съёмки фильмов, знаменитости, техника и гаджеты, наука, космос, "
    "пришельцы и инопланетяне, животные, еда, погода, транспорт.\n"
    "Требования: одно предложение, 6–16 слов, стиль новостной заметки, "
    "без пояснений и без нумерации. Каждая строка — одна новость.\n"
    "Не повторяй уже придуманное. Начни сразу со списка."
)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--model", default="hy4-flash")
    parser.add_argument(
        "--out",
        default="data/prepared_datasets/v2/synthetic_fakes.csv",
    )
    return parser.parse_args()


def generate(client: httpx.Client, key: str, model: str, count: int) -> list[str]:
    """Запрашивает у модели порцию заголовков."""
    response = client.post(
        os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/v1").rstrip(
            "/"
        )
        + "/chat/completions",
        headers={
            "Authorization": f"Bearer {key}",
            "User-Agent": "tg-vm-fake-detector/1.0",
            "x-opencode-session": "synthetic-fakes",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER.format(count=count)},
            ],
            "temperature": 1.0,
            "max_tokens": 12000,
            "reasoning_effort": "high",
        },
        timeout=180,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"].get("content") or ""
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    lines = []
    for line in str(content).splitlines():
        line = re.sub(r"^\s*(?:[-–—*•]|\d+[.)])\s*", "", line).strip()
        if 15 <= len(line) <= 300 and line.count(" ") >= 4:
            lines.append(line)
    return lines


def main() -> None:
    """Генерирует набор и сохраняет CSV."""
    args = parse_args()
    key = os.getenv("OPENCODE_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENCODE_API_KEY не задан")
    collected: list[str] = []
    seen: set[str] = set()
    out_path = ROOT / args.out
    if out_path.exists():
        existing = pd.read_csv(out_path)
        collected = existing["text"].astype(str).tolist()
        seen = {text.lower().strip() for text in collected}
        print(f"продолжаю с {len(collected)}")
    with httpx.Client() as client:
        attempts = 0
        while len(collected) < args.count and attempts < args.count // 5:
            attempts += 1
            try:
                batch = generate(client, key, args.model, args.batch)
            except Exception as error:
                print("ошибка генерации:", error)
                continue
            for line in batch:
                normalized = line.lower().strip()
                if normalized not in seen:
                    seen.add(normalized)
                    collected.append(line)
            print(f"собрано {len(collected)} / {args.count}")

    frame = pd.DataFrame({"text": collected[: args.count]})
    frame["label"] = 1
    frame["source"] = "synthetic_absurd"
    frame = frame.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print("сохранено", path, len(frame))


if __name__ == "__main__":
    main()

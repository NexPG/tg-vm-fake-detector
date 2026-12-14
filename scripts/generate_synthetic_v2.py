"""Профессиональная генерация синтетических абсурдных новостей.

Провайдер: OpenCode, модель `iceman-contributor-free` (reasoning_effort=low).
Подход по мотивам Self-Instruct и «Best Practices on Synthetic Data»:
разнообразие тем, строгий формат, дедупликация, фильтры качества и
политики, кэш с докачкой.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import os
import re
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOPICS = [
    "кино и съёмки фильмов",
    "пришельцы и инопланетяне",
    "техника и гаджеты",
    "наука и открытия",
    "космос и планеты",
    "животные и зоопарки",
    "еда и рестораны",
    "погода и природа",
    "транспорт и метро",
    "медицина и здоровье",
    "архитектура и города",
    "спорт и соревнования",
]
BANNED = re.compile(
    r"путин|трамп|байден|навальн|зеленск|маск|круз|михалков|госдум|кремл|"
    r"войн|теракт|убий|смерт|бог|церков|мечет|синагог|18\+|секс",
    re.IGNORECASE,
)
SYSTEM = (
    "Ты редактор абсурдного новостного агентства. В каждой новости обязан "
    "быть ЯВНО невозможный элемент: говорящие животные, пришельцы, нарушение "
    "физики, техника с невозможной функцией, событие, которого не может быть. "
    "Нельзя делать фейк простой заменой числа, даты или названия — нужен "
    "очевидный абсурд. Без политики, религии, войны, 18+ и реальных людей."
)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--model", default="iceman-contributor-free")
    parser.add_argument("--out", default="data/prepared_datasets/v8/synthetic_llm.csv")
    return parser.parse_args()


def clean_line(value: str) -> str | None:
    """Чистит и валидирует одну новость."""
    line = re.sub(r"^\s*(?:[-–—*•]|\d+[.)])\s*", "", value).strip()
    line = html.unescape(line).strip('"«» ')
    if not (35 <= len(line) <= 180):
        return None
    words = line.split()
    if not (8 <= len(words) <= 18):
        return None
    letters = [char for char in line if char.isalpha()]
    if not letters:
        return None
    cyrillic = sum(
        "а" <= char.lower() <= "я" or char.lower() == "ё" for char in letters
    )
    if cyrillic / len(letters) < 0.85:
        return None
    if BANNED.search(line):
        return None
    if line.count(" ") < 5 or line.endswith((",", "—", ":")):
        return None
    return line


class RateLimitError(RuntimeError):
    """Провайдер упёрся в лимит после нескольких ретраев."""


async def generate(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    key: str,
    base: str,
    model: str,
    topic: str,
    batch: int,
    session: str,
) -> list[str]:
    """Запрашивает порцию новостей по теме, обрабатывая 429 и 5xx."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Придумай {batch} явно абсурдных фейковых новостей на тему "
                    f"«{topic}». В каждой — невозможное событие или существо. "
                    "8–16 слов, одна строка — одна новость, стиль новостной "
                    "заметки, без нумерации и пояснений."
                ),
            },
        ],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 8000,
        "reasoning_effort": "low",
    }
    async with semaphore:
        response = None
        for attempt in range(4):
            try:
                response = await client.post(
                    base + "/chat/completions",
                    headers={
                        "Authorization": f"Bearer {key}",
                        "User-Agent": "tg-vm-fake-detector/1.0",
                        "x-opencode-session": session,
                    },
                    json=payload,
                    timeout=300,
                )
            except Exception as error:
                print("сбой сети:", str(error)[:100])
                await asyncio.sleep(5 * (attempt + 1))
                continue
            if response.status_code == 429:
                await asyncio.sleep(15 * (2**attempt))
                continue
            if response.status_code >= 500:
                await asyncio.sleep(5 * (attempt + 1))
                continue
            break
        if response is None:
            print("нет ответа от провайдера")
            return []
        if response.status_code == 429:
            raise RateLimitError("429 после ретраев")
        if response.status_code != 200:
            print("ошибка", response.status_code, response.text[:120])
            return []
        content = response.json()["choices"][0]["message"].get("content") or ""
    result = []
    for line in str(content).splitlines():
        candidate = clean_line(line)
        if candidate:
            result.append(candidate)
    return result


async def run(args: argparse.Namespace) -> None:
    """Генерирует набор с докачкой."""
    key = os.getenv("OPENCODE_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENCODE_API_KEY не задан")
    base = os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/v1").rstrip(
        "/"
    )
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    if out_path.exists():
        rows = pd.read_csv(out_path)["text"].astype(str).tolist()
        print("продолжаю с", len(rows))
    seen = {row.lower() for row in rows}

    semaphore = asyncio.Semaphore(args.concurrency)
    max_calls = (args.count // args.batch) * 2 + 20
    calls = 0
    limit_streak = 0
    async with httpx.AsyncClient() as client:
        while len(rows) < args.count and calls < max_calls:
            wave = min(args.concurrency, max_calls - calls)
            topics = [TOPICS[(calls + offset) % len(TOPICS)] for offset in range(wave)]
            tasks = [
                generate(
                    client,
                    semaphore,
                    key,
                    base,
                    args.model,
                    topic,
                    args.batch,
                    f"synthetic-{calls + index}",
                )
                for index, topic in enumerate(topics)
            ]
            calls += wave
            results = await asyncio.gather(*tasks, return_exceptions=True)
            added = 0
            for topic, result in zip(topics, results, strict=True):
                if isinstance(result, RateLimitError):
                    limit_streak += 1
                    print(f"лимит: {topic}")
                    continue
                if isinstance(result, Exception):
                    print("сбой:", str(result)[:100])
                    continue
                limit_streak = 0
                for line in result:
                    if line.lower() not in seen:
                        seen.add(line.lower())
                        rows.append(line)
                        added += 1
            print(f"волна +{added}, всего {len(rows)}/{args.count}")
            pd.DataFrame({"text": rows, "label": 1, "source": "synthetic_llm"}).to_csv(
                out_path, index=False
            )
            if limit_streak >= args.concurrency * 2:
                print("похоже, лимит модели — останавливаю генерацию")
                break
    print("готово", len(rows), "->", out_path)


def main() -> None:
    """Точка входа."""
    args = parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

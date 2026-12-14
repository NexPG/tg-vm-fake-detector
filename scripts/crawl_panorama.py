"""Скачивает заголовки сатирических новостей panorama.pub по sitemap.

Нужно для обогащения класса «заведомо фейковая новость» нативными русскими
примерами. Результат кэшируется и дополняется при повторном запуске.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import re
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITEMAP = "https://panorama.pub/sitemap.xml"
TITLE_RE = re.compile(
    r'<meta[^>]+property="og:title"[^>]+content="([^"]+)"', re.IGNORECASE
)
FALLBACK_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="0 — все")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", default="data/raw_datasets/panorama/headlines.csv")
    return parser.parse_args()


def clean(value: str) -> str:
    """Чистит заголовок."""
    text = html.unescape(value)
    text = re.sub(r"\s*[|—-]\s*Панорама\s*$", "", text)
    return " ".join(text.split()).strip()


def load_urls(limit: int) -> list[str]:
    """Читает ссылки из sitemap."""
    xml = httpx.get(SITEMAP, timeout=60).text
    urls = re.findall(r"<loc>([^<]+)</loc>", xml)
    urls = [url.strip() for url in urls if "/news/" in url]
    urls = list(dict.fromkeys(urls))
    return urls[:limit] if limit else urls


async def fetch_one(
    client: httpx.AsyncClient, semaphore: asyncio.Semaphore, url: str
) -> tuple[str, str] | None:
    """Скачивает одну страницу и вытаскивает заголовок."""
    async with semaphore:
        try:
            response = await client.get(url, timeout=25)
            if response.status_code != 200:
                return None
            page = response.text
        except Exception:
            return None
    match = TITLE_RE.search(page) or FALLBACK_RE.search(page)
    if not match:
        return None
    title = clean(match.group(1))
    if 20 <= len(title) <= 200:
        return url, title
    return None


async def crawl(args: argparse.Namespace) -> pd.DataFrame:
    """Качает заголовки с ограничением параллельности."""
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    if out_path.exists():
        existing = pd.read_csv(out_path)
        rows = existing.to_dict("records")
        print("продолжаю с", len(rows))
    seen = {row["url"] for row in rows}

    urls = [url for url in load_urls(args.limit) if url not in seen]
    print("к скачиванию:", len(urls))
    semaphore = asyncio.Semaphore(args.concurrency)
    headers = {"User-Agent": "Mozilla/5.0 (research fake-news corpus)"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        tasks = [fetch_one(client, semaphore, url) for url in urls]
        for index, coroutine in enumerate(asyncio.as_completed(tasks), start=1):
            result = await coroutine
            if result:
                rows.append({"url": result[0], "text": result[1]})
            if index % 500 == 0:
                pd.DataFrame(rows).to_csv(out_path, index=False)
                print(f"обработано {index}, собрано {len(rows)}")
    frame = pd.DataFrame(rows)
    frame.to_csv(out_path, index=False)
    return frame


def main() -> None:
    """Точка входа."""
    args = parse_args()
    frame = asyncio.run(crawl(args))
    print("итого", len(frame), "->", args.out)


if __name__ == "__main__":
    main()

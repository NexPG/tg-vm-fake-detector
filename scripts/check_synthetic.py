"""Контроль качества синтетики: дубликаты, темы, абсурдность, чистка."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "prepared_datasets" / "v8" / "synthetic_llm.csv"
CLEAN = ROOT / "data" / "prepared_datasets" / "v8" / "synthetic_llm_clean.csv"
BANNED = re.compile(
    r"путин|трамп|байден|навальн|зеленск|маск|госдум|кремл|войн|"
    r"теракт|убий|смерт|бог|церков|мечет|18\+",
    re.IGNORECASE,
)
ABSURD = re.compile(
    r"пришел|инопланет|марсиан|говорящ|научил|телепорт|левитир|ожил|"
    r"антигравитац|портал|галактик|невозможн|заговорил|взлетел|"
    r"преврат|исполн|похит|разговар|ожив",
    re.IGNORECASE,
)
TOPICS = {
    "кино": r"фильм|кино|съёмк|режисс|актёр|премьер|блокбастер",
    "пришельцы": r"пришел|инопланет|марсиан|галактик|НЛО",
    "техника": r"смартфон|гаджет|робот|холодильник|пылесос|нейросет|устройств",
    "наука": r"учён|учен|исследован|лаборатор|физик|биолог",
    "космос": r"космос|планет|Луна|Марс|Сатурн|Юпитер|комет|астероид",
    "животные": r"кот|пёс|пес|слон|пингвин|бегемот|животн|зоопарк",
    "еда": r"еда|кафе|ресторан|борщ|пицц|кофе|десерт|хлеб",
    "погода": r"погод|дожд|снег|облак|ветер|шторм",
    "транспорт": r"метро|поезд|трамвай|автобус|самолёт|самолет",
}


def near_dedup(texts: list[str], threshold: float = 0.9) -> list[int]:
    """Возвращает индексы уникальных текстов (жадно по косинусу)."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    matrix = vectorizer.fit_transform(texts)
    kept: list[int] = []
    for index in range(len(texts)):
        if not kept:
            kept.append(index)
            continue
        similarity = cosine_similarity(matrix[index], matrix[kept]).ravel()
        if float(similarity.max()) < threshold:
            kept.append(index)
    return kept


def main() -> None:
    """Считает статистику, чистит и сохраняет отчёт."""
    raw = pd.read_csv(PATH)
    frame = raw.drop_duplicates(subset=["text"]).reset_index(drop=True)
    texts = frame["text"].astype(str).tolist()
    kept = near_dedup(texts)
    clean = frame.iloc[kept].reset_index(drop=True)
    clean.to_csv(CLEAN, index=False)

    words = clean["text"].str.split().str.len()
    topics = {
        name: int(clean["text"].str.contains(pattern, case=False, regex=True).sum())
        for name, pattern in TOPICS.items()
    }
    payload = {
        "generated": len(raw),
        "exact_duplicates": int(len(raw) - len(frame)),
        "near_duplicates": int(len(frame) - len(clean)),
        "clean_rows": len(clean),
        "absurd_marker_share": round(
            float(clean["text"].str.contains(ABSURD, regex=True).mean()), 3
        ),
        "banned_hits": int(clean["text"].str.contains(BANNED).sum()),
        "words": {
            "min": int(words.min()),
            "median": float(words.median()),
            "p90": float(np.percentile(words, 90)),
            "max": int(words.max()),
        },
        "topics": topics,
        "samples": clean["text"]
        .sample(n=min(30, len(clean)), random_state=42)
        .tolist(),
    }
    path = ROOT / "reports" / "synthetic_qc.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "samples"},
            ensure_ascii=False,
            indent=2,
        )
    )
    print("saved", path, "| clean", CLEAN)


if __name__ == "__main__":
    main()

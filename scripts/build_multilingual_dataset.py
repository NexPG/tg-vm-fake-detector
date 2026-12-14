"""Собирает мультиязычный датасет: русские и английские новости + фейки.

Русские источники: Taiga (Lenta/KP/Fontanka/nplus1), Panorama, danya,
synthetic. Английские: Gonzalo fake_news, AG News, LIAR.

Политика и религия фильтруются только для русского (гейт русскоязычный).
Классы балансируются: реальных берём не больше, чем `ratio × фейков`.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.gate import SensitiveTopicGate  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("build_multilingual")

TAIGA = ROOT / "data" / "raw_datasets" / "taiga" / "extracted"
EN = ROOT / "data" / "raw_datasets" / "en"
PANORAMA = ROOT / "data" / "raw_datasets" / "panorama" / "headlines.csv"
TAIGA_SOURCES = {
    "taiga_lenta": ("Lenta.db", 10000),
    "taiga_kp": ("KP.db", 10000),
    "taiga_fontanka": ("Fontanka.db", 10000),
    "taiga_nplus1": ("nplus1.db", 10000),
}
SOURCE_GATE = {"panorama": 0.7}
GATE_SKIP = {"danya", "synthetic"}
LIAR_FAKE = {"false", "pants-fire"}
LIAR_REAL = {"true", "mostly-true"}


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/prepared_datasets/v5")
    parser.add_argument("--ratio", type=float, default=1.2)
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    return parser.parse_args()


def clean_text_value(value: object, limit: int = 180) -> str:
    """Чистит строку и обрезает по границе предложения."""
    text = html.unescape(str(value)).replace("\u00a0", " ")
    text = " ".join(text.split())
    if len(text) > limit:
        cut = text[:limit]
        dot = cut.rfind(". ")
        text = cut[: dot + 1] if dot > 60 else cut
    return text


def read_taiga() -> pd.DataFrame:
    """Заголовки Taiga (реальные)."""
    frames = []
    for source, (db, cap) in TAIGA_SOURCES.items():
        path = TAIGA / db
        if not path.exists():
            continue
        with sqlite3.connect(path) as connection:
            frame = pd.read_sql(
                "SELECT textname FROM meta WHERE textname IS NOT NULL", connection
            )
        frame["text"] = frame["textname"].map(clean_text_value)
        frame = frame[frame["text"].str.len().between(25, 180)]
        frame = frame[frame["text"].str.contains(r"[а-яё]", case=False, regex=True)]
        frame = frame.drop_duplicates(subset=["text"])
        if len(frame) > cap:
            frame = frame.sample(n=cap, random_state=SEED)
        frames.append(frame[["text"]].assign(label=0, source=source, lang="ru"))
        logger.info("%s: %d", source, len(frame))
    return pd.concat(frames, ignore_index=True)


def read_panorama() -> pd.DataFrame:
    """Сатира Panorama (фейк)."""
    frame = pd.read_csv(PANORAMA)
    frame["text"] = frame["text"].map(clean_text_value)
    frame = frame[frame["text"].str.len().between(25, 180)]
    frame = frame.drop_duplicates(subset=["text"])
    logger.info("panorama: %d", len(frame))
    return frame[["text"]].assign(label=1, source="panorama", lang="ru")


def read_ru_extra() -> pd.DataFrame:
    """Danya и синтетика."""
    frames = []
    for split in ("final_train.csv", "final_test.csv"):
        frame = load_dataset(ROOT / "data" / "prepared_datasets" / split)
        frames.append(frame[frame["source"] == "danya_train"])
    danya = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])
    danya = danya[["text", "label"]].assign(source="danya", lang="ru")
    synthetic_path = ROOT / "data" / "prepared_datasets" / "v2" / "synthetic_fakes.csv"
    synthetic = pd.read_csv(synthetic_path)[["text", "label"]]
    synthetic = synthetic.assign(source="synthetic", lang="ru")
    llm_path = ROOT / "data" / "prepared_datasets" / "v8" / "synthetic_llm_clean.csv"
    if not llm_path.exists():
        llm_path = ROOT / "data" / "prepared_datasets" / "v8" / "synthetic_llm.csv"
    parts = [danya, synthetic]
    if llm_path.exists():
        llm = pd.read_csv(llm_path)[["text", "label"]]
        llm = llm.assign(source="synthetic_llm", lang="ru")
        parts.append(llm)
        logger.info("synthetic_llm: %d", len(llm))
    logger.info("danya: %d, synthetic: %d", len(danya), len(synthetic))
    return pd.concat(parts, ignore_index=True)


def read_gonzalo() -> pd.DataFrame:
    """Английский Gonzalo fake_news: 1 — реальное, 0 — фейк."""
    frame = pd.read_parquet(EN / "gonzalo_train.parquet")
    frame["text"] = frame["title"].map(clean_text_value)
    frame = frame[frame["text"].str.len().between(25, 180)]
    frame["label"] = frame["label"].map({1: 0, 0: 1})
    logger.info("gonzalo: %d", len(frame))
    return frame[["text", "label"]].assign(source="gonzalo", lang="en")


def read_ag_news(cap: int = 30000) -> pd.DataFrame:
    """AG News: sports/business/sci-tech как реальные новости."""
    frame = pd.read_parquet(EN / "ag_news_train.parquet")
    frame = frame[frame["label"].isin([1, 2, 3])]
    frame["text"] = frame["text"].map(
        lambda value: clean_text_value(str(value).split(" (")[0])
    )
    frame = frame[frame["text"].str.len().between(25, 180)]
    frame = frame.drop_duplicates(subset=["text"])
    if len(frame) > cap:
        frame = frame.sample(n=cap, random_state=SEED)
    logger.info("ag_news: %d", len(frame))
    return frame[["text"]].assign(label=0, source="ag_news", lang="en")


def read_liar() -> pd.DataFrame:
    """LIAR: false/pants-fire — фейк, true/mostly-true — правда."""
    frame = pd.read_csv(EN / "liar_train.tsv", sep="\t", header=None)
    frame = frame[[2, 1]].rename(columns={2: "text", 1: "verdict"})
    frame["label"] = frame["verdict"].map(
        lambda value: 1 if value in LIAR_FAKE else (0 if value in LIAR_REAL else None)
    )
    frame = frame[frame["label"].notna()]
    frame["text"] = frame["text"].map(clean_text_value)
    frame = frame[frame["text"].str.len().between(25, 180)]
    frame["label"] = frame["label"].astype(int)
    logger.info("liar: %d", len(frame))
    return frame[["text", "label"]].assign(source="liar", lang="en")


def read_isot() -> pd.DataFrame:
    """ISOT Fake.csv / True.csv (заголовки)."""
    frames = []
    for name, label in (("isot_fake.csv", 1), ("isot_true.csv", 0)):
        frame = pd.read_csv(EN / name)
        frame["text"] = frame["title"].map(clean_text_value)
        frame = frame[frame["text"].str.len().between(25, 180)]
        frame = frame.drop_duplicates(subset=["text"])
        frames.append(
            frame[["text"]].assign(
                label=label,
                source=f"isot_{'fake' if label else 'real'}",
                lang="en",
            )
        )
        logger.info("%s: %d", name, len(frame))
    return pd.concat(frames, ignore_index=True)


def read_fakenewsnet() -> pd.DataFrame:
    """FakeNewsNet: gossipcop и politifact, заголовки."""
    files = (
        ("gossipcop_fake.csv", 1, "gossipcop_fake"),
        ("gossipcop_real.csv", 0, "gossipcop_real"),
        ("politifact_fake.csv", 1, "politifact_fake"),
        ("politifact_real.csv", 0, "politifact_real"),
    )
    frames = []
    for name, label, source in files:
        path = EN / name
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["text"] = frame["title"].map(clean_text_value)
        frame = frame[frame["text"].str.len().between(25, 180)]
        frame = frame.drop_duplicates(subset=["text"])
        frames.append(frame[["text"]].assign(label=label, source=source, lang="en"))
        logger.info("%s: %d", name, len(frame))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def gate_ru(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Убирает политику/религию; для сатиры порог мягче, danya не трогаем."""
    mask = frame["lang"] == "ru"
    ru = frame[mask].reset_index(drop=True)
    other = frame[~mask]
    gate = SensitiveTopicGate(threshold=threshold, device="cuda", max_length=48)
    texts = ru["text"].tolist()
    sources = ru["source"].tolist()
    keep = [True] * len(texts)
    for start in range(0, len(texts), 256):
        results = gate.check_batch(texts[start : start + 256])
        for offset, result in enumerate(results):
            index = start + offset
            source = sources[index]
            if source in GATE_SKIP:
                continue
            limit = SOURCE_GATE.get(source, threshold)
            score = max(result.politics, result.religion)
            keep[index] = score <= limit
    ru = ru[pd.Series(keep, index=ru.index)].reset_index(drop=True)
    logger.info("ru после гейта: %d из %d", len(ru), len(texts))
    return pd.concat([ru, other], ignore_index=True)


def main() -> None:
    """Собирает и сохраняет датасет."""
    args = parse_args()
    ru = pd.concat([read_taiga(), read_panorama(), read_ru_extra()], ignore_index=True)
    en = pd.concat(
        [
            read_gonzalo(),
            read_ag_news(),
            read_liar(),
            read_isot(),
            read_fakenewsnet(),
        ],
        ignore_index=True,
    )
    frame = pd.concat([ru, en], ignore_index=True)
    frame["text"] = frame["text"].map(clean_text_value)
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logger.info("до гейта: %d", len(frame))
    frame = gate_ru(frame, args.gate_threshold)

    frame["norm"] = frame["text"].map(normalize_style)
    frame = frame.drop_duplicates(subset=["norm"]).reset_index(drop=True)

    fake = frame[frame["label"] == 1]
    real = frame[frame["label"] == 0]
    target_real = min(len(real), int(len(fake) * args.ratio))
    real = real.sample(n=target_real, random_state=SEED)
    frame = pd.concat([real, fake], ignore_index=True)
    logger.info("баланс: real=%d fake=%d total=%d", len(real), len(fake), len(frame))

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    strata = frame["label"].astype(str) + "|" + frame["source"]
    _, test_idx = next(splitter.split(frame, strata, groups=frame["norm"]))
    test = frame.iloc[test_idx].reset_index(drop=True)
    train = frame.drop(index=test_idx).reset_index(drop=True)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    stats = {
        "total": len(frame),
        "train": len(train),
        "test": len(test),
        "real": len(real),
        "fake": len(fake),
        "langs": frame["lang"].value_counts().to_dict(),
        "sources": {
            f"{source}|{label}": int(count)
            for (source, label), count in frame.groupby(["source", "label"])
            .size()
            .items()
        },
        "overlap": len(set(train["norm"]) & set(test["norm"])),
    }
    stats_path = ROOT / "reports" / f"{out_dir.name}_dataset_stats.json"
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("train=%d test=%d", len(train), len(test))


if __name__ == "__main__":
    main()

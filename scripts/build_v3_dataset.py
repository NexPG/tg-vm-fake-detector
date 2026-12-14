"""Собирает датасет v3: нативные русские новости и сатира, без перевода.

Источники:
- Taiga: Lenta, KP, Fontanka, nplus1 — реальные новости (заголовки);
- Panorama — сатирические новости (фейк);
- danya_train — нативные абсурдные фейки и реальные tech-новости;
- synthetic_absurd — офлайн-аугментация абсурда.

Машинные переводы (onion, gossipcop, pubhealth) не используются.
Политика и религия отсекаются гейтом.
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
from fake_detector.data.cleaning import clean_text  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.gate import SensitiveTopicGate  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("build_v3")

TAIGA = ROOT / "data" / "raw_datasets" / "taiga" / "extracted"
PANORAMA = TAIGA / "Panorama"

SOURCES = {
    "taiga_lenta": ("Lenta.db", 2000),
    "taiga_kp": ("KP.db", 2000),
    "taiga_fontanka": ("Fontanka.db", 2000),
    "taiga_nplus1": ("nplus1.db", 2000),
}


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/prepared_datasets/v3")
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    return parser.parse_args()


def clean_title(text: object) -> str:
    """Чистит заголовок и нормализует пробелы."""
    value = html.unescape(str(text)).replace("\u00a0", " ").strip()
    return " ".join(value.split())


def read_taiga(limit: int) -> pd.DataFrame:
    """Читает заголовки из баз Taiga."""
    frames: list[pd.DataFrame] = []
    for name, (db, cap) in SOURCES.items():
        path = TAIGA / db
        if not path.exists():
            logger.warning("нет базы %s", path)
            continue
        with sqlite3.connect(path) as connection:
            frame = pd.read_sql(
                "SELECT textname FROM meta WHERE textname IS NOT NULL", connection
            )
        frame["text"] = frame["textname"].map(clean_title)
        frame = frame[frame["text"].str.len().between(25, 180)]
        frame = frame[frame["text"].str.contains(r"[а-яё]", case=False, regex=True)]
        frame = frame.drop_duplicates(subset=["text"])
        if len(frame) > cap:
            frame = frame.sample(n=cap, random_state=SEED)
        frame = frame[["text"]].assign(label=0, source=name)
        frames.append(frame)
        logger.info("%s: %d заголовков", name, len(frame))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_panorama() -> pd.DataFrame:
    """Читает заголовки сатиры Panorama."""
    meta_path = PANORAMA / "metatable.csv"
    if not meta_path.exists():
        return pd.DataFrame()
    meta = pd.read_csv(meta_path, sep="\t")
    frame = pd.DataFrame({"text": meta["title"].map(clean_title)})
    frame = frame[frame["text"].str.len().between(25, 180)]
    frame = frame.drop_duplicates(subset=["text"])
    frame = frame.assign(label=1, source="panorama")
    logger.info("panorama: %d заголовков", len(frame))
    return frame


def read_danya() -> pd.DataFrame:
    """Берёт нативные danya-тексты из старого сплита."""
    frames = []
    for split in ("final_train.csv", "final_test.csv"):
        frame = load_dataset(ROOT / "data" / "prepared_datasets" / split)
        frame = frame[frame["source"] == "danya_train"]
        frames.append(frame[["text", "label", "source"]])
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["text"])
    logger.info("danya: %d текстов", len(merged))
    return merged


def read_synthetic() -> pd.DataFrame:
    """Берёт офлайн-синтетику из v2."""
    path = ROOT / "data" / "prepared_datasets" / "v2" / "synthetic_fakes.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    logger.info("синтетика: %d", len(frame))
    return frame[["text", "label", "source"]]


def gate_filter(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Убирает политику и религию."""
    gate = SensitiveTopicGate(threshold=threshold, device="cuda", max_length=48)
    kept: list[bool] = []
    texts = frame["text"].tolist()
    for start in range(0, len(texts), 256):
        results = gate.check_batch(texts[start : start + 256])
        kept.extend(not result.blocked for result in results)
    if len(kept) != len(frame):
        raise RuntimeError(f"гейт вернул {len(kept)} из {len(frame)}")
    return frame[pd.Series(kept, index=frame.index)].reset_index(drop=True)


def main() -> None:
    """Собирает и сохраняет v3."""
    args = parse_args()
    parts = [read_taiga(2000), read_panorama(), read_danya(), read_synthetic()]
    frame = pd.concat([part for part in parts if not part.empty], ignore_index=True)
    frame["text"] = frame["text"].map(clean_title)
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logger.info("всего до фильтра: %d", len(frame))

    frame = gate_filter(frame, args.gate_threshold)
    logger.info("после гейта: %d", len(frame))
    logger.info("состав:\n%s", frame.groupby(["source", "label"]).size().to_string())

    frame["text_clean"] = frame["text"].map(normalize_style)
    frame = frame.drop_duplicates(subset=["text_clean"]).reset_index(drop=True)
    frame["text_clean"] = frame["text"].map(clean_text)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups = frame["text_clean"]
    strata = frame["label"].astype(str) + "|" + frame["source"]
    _, test_idx = next(splitter.split(frame, strata, groups=groups))
    test = frame.iloc[test_idx].reset_index(drop=True)
    train = frame.drop(index=test_idx).reset_index(drop=True)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    overlap = set(train["text_clean"]) & set(test["text_clean"])
    stats = {
        "total": len(frame),
        "train": len(train),
        "test": len(test),
        "overlap": len(overlap),
        "class_share": {
            str(key): round(float(value), 4)
            for key, value in frame["label"].value_counts(normalize=True).items()
        },
        "sources": {
            f"{source}|{label}": int(count)
            for (source, label), count in frame.groupby(["source", "label"])
            .size()
            .items()
        },
        "gate_threshold": args.gate_threshold,
    }
    (ROOT / "reports" / "v3_dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("train=%d test=%d overlap=%d", len(train), len(test), len(overlap))


if __name__ == "__main__":
    main()

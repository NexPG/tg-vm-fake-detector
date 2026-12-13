"""Собирает датасет v2 под задачу «правдоподобность новостей».

Что делает:

1. берёт текущий train+test;
2. добавляет синтетические заведомо фейковые новости (кино, пришельцы,
   техника, наука) из ``data/prepared_datasets/v2/synthetic_fakes.csv``;
3. убирает политику и религию гейтом (порог 0.5, мягче прод-гейта);
4. чистит HTML-сущности, ссылки, дубликаты;
5. заново делит на train/test групповым сплитом.

Тест v2 не пересекается с train по ``text_clean``.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import (  # noqa: E402
    load_dataset,
    split_train_test,
)
from fake_detector.gate import SensitiveTopicGate  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("build_v2")

URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
CYRILLIC_RE = re.compile(r"[а-яё]", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic", default="data/prepared_datasets/v2/synthetic_fakes.csv"
    )
    parser.add_argument("--out-dir", default="data/prepared_datasets/v2")
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument(
        "--cap-per-group",
        type=int,
        default=6000,
        help="максимум строк на пару source × label",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    return parser.parse_args()


def load_synthetic(path: Path) -> pd.DataFrame:
    """Загружает синтетические фейки с очисткой текста."""
    if not path.exists():
        logger.warning("синтетики нет: %s", path)
        return pd.DataFrame()
    return load_dataset(path)[["text", "label", "source", "text_clean"]]


def main() -> None:
    """Собирает и сохраняет v2."""
    args = parse_args()
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "final_train.csv")
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    old = pd.concat([train, test], ignore_index=True)
    logger.info("старые данные: %d", len(old))

    synthetic = load_synthetic(ROOT / args.synthetic)
    if not synthetic.empty:
        logger.info("синтетика: %d", len(synthetic))
        old = pd.concat([old, synthetic], ignore_index=True)

    frame = old.copy()
    frame["text"] = (
        frame["text"].astype(str).map(html.unescape).str.replace("\u00a0", " ")
    )
    frame = frame[frame["text"].str.len() >= 10]
    frame = frame[~frame["text"].str.contains(URL_RE)]
    frame = frame[frame["text"].map(lambda text: len(CYRILLIC_RE.findall(text)) >= 3)]
    frame = frame.drop_duplicates(subset=["text_clean"]).reset_index(drop=True)
    logger.info("после чистки: %d", len(frame))

    gate = SensitiveTopicGate(
        threshold=args.gate_threshold, device="cuda", max_length=48
    )

    def gate_filter(data: pd.DataFrame, batch: int) -> pd.DataFrame:
        """Убирает политику и религию, сохраняя индексы."""
        kept: list[bool] = []
        texts = data["text"].tolist()
        for start in range(0, len(texts), batch):
            results = gate.check_batch(texts[start : start + batch])
            kept.extend(not result.blocked for result in results)
        if len(kept) != len(data):
            raise RuntimeError(f"гейт вернул {len(kept)} из {len(data)}")
        return data[pd.Series(kept, index=data.index)].reset_index(drop=True)

    synthetic_mask = frame["source"] == "synthetic_absurd"
    old_part = gate_filter(frame[~synthetic_mask].reset_index(drop=True), 256)
    synthetic_part = gate_filter(frame[synthetic_mask].reset_index(drop=True), 64)
    frame = pd.concat([old_part, synthetic_part], ignore_index=True)
    logger.info(
        "после фильтра политики/религии: %d (синтетики %d)",
        len(frame),
        len(synthetic_part),
    )

    frame["source"] = frame["source"].astype(str)
    capped: list[pd.DataFrame] = []
    for _, group in frame.groupby(["source", "label"]):
        if len(group) > args.cap_per_group:
            capped.append(group.sample(n=args.cap_per_group, random_state=SEED))
        else:
            capped.append(group)
    frame = pd.concat(capped).reset_index(drop=True)
    logger.info("после ограничения на источник: %d", len(frame))

    stats_before = frame.groupby(["source", "label"]).size()
    logger.info("состав:\n%s", stats_before.to_string())

    train_v2, test_v2 = split_train_test(
        frame, train_ratio=args.train_ratio, random_state=SEED
    )
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_v2.to_csv(out_dir / "train.csv", index=False)
    test_v2.to_csv(out_dir / "test.csv", index=False)
    logger.info("train=%d test=%d", len(train_v2), len(test_v2))

    overlap = set(train_v2["text_clean"]) & set(test_v2["text_clean"])
    stats = {
        "total": len(frame),
        "train": len(train_v2),
        "test": len(test_v2),
        "overlap": len(overlap),
        "class_share": {
            str(key): round(float(value), 4)
            for key, value in frame["label"].value_counts(normalize=True).items()
        },
        "sources": {
            f"{source}|{label}": int(count)
            for (source, label), count in stats_before.items()
        },
        "gate_threshold": args.gate_threshold,
        "train_ratio": args.train_ratio,
    }
    (ROOT / "reports" / "v2_dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("пересечение train/test: %d", len(overlap))
    logger.info("готово: %s", out_dir)


if __name__ == "__main__":
    main()

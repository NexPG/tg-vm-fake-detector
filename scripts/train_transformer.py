"""Дообучение RuBERT и оценка на отложенном тесте.

Скрипт делает полный цикл:

1. загружает train/test (test не трогается до финальной оценки);
2. отделяет групповую валидацию по ``text_clean`` для early stopping;
3. (опционально) делает мини-поиск learning rate по схеме successive halving;
4. дообучает все веса BERT с early stopping по macro-F1;
5. подбирает порог по валидации;
6. переобучает модель на всём train для финального сравнения;
7. считает метрики на тесте и сохраняет артефакт и JSON-отчёт.

Example:
    python scripts/train_transformer.py --smoke 2000
    python scripts/train_transformer.py --search --epochs 3
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset, make_stratum  # noqa: E402
from fake_detector.models.evaluate import (  # noqa: E402
    confusion,
    evaluate,
    per_source_report,
)
from fake_detector.models.transformer import (  # noqa: E402
    TransformerConfig,
    TransformerTextModel,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train_transformer")

_PUNCT_RE = re.compile(r"[^\w\s]|_", re.UNICODE)


def normalize_formatting(text: str) -> str:
    """Приводит текст к «телеграмному» виду: нижний регистр без пунктуации.

    Args:
        text: Исходная строка.

    Returns:
        Нормализованная строка.
    """
    return " ".join(_PUNCT_RE.sub(" ", text.lower()).split())


def eda_lite(text: str, rng: random.Random) -> str:
    """Лёгкая EDA-аугментация: перестановка и удаление одного слова.

    Args:
        text: Исходный текст.
        rng: Генератор случайных чисел.

    Returns:
        Изменённый текст (или исходный, если он слишком короткий).
    """
    words = text.split()
    if len(words) < 4:
        return text
    if rng.random() < 0.5:
        first, second = rng.sample(range(len(words)), 2)
        words[first], words[second] = words[second], words[first]
    if len(words) > 4 and rng.random() < 0.3:
        del words[rng.randrange(len(words))]
    return " ".join(words)


def augment_texts(
    texts: list[str], labels: np.ndarray, mode: str
) -> tuple[list[str], np.ndarray]:
    """Добавляет к выборке копии с изменённым оформлением и/или словами.

    Идея: убрать короткий путь «заглавные буквы и запятые = правда»,
    который модель выучила из разного оформления источников.

    Args:
        texts: Исходные тексты.
        labels: Метки классов.
        mode: ``none``, ``format``, ``eda`` или ``both``.

    Returns:
        Кортеж ``(texts, labels)``.
    """
    if mode == "none":
        return texts, labels
    rng = random.Random(SEED)
    extra: list[str] = []
    if mode in ("format", "both"):
        extra.extend(normalize_formatting(text) for text in texts)
    if mode in ("eda", "both"):
        extra.extend(eda_lite(text, rng) for text in texts)
    copies = len(extra) // max(1, len(texts))
    return texts + extra, np.concatenate([labels] * (copies + 1))


def append_augment_file(
    texts: list[str],
    labels: np.ndarray,
    path: str | None,
    *,
    exclude: set[str] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Добавляет к выборке парафразы из CSV.

    Args:
        texts: Текущие тексты.
        labels: Текущие метки.
        path: Путь к CSV с колонками ``text`` и ``label`` или ``None``.
        exclude: Исходные тексты, чьи парафразы нельзя добавлять
            (валидация), чтобы не подглядывать в отложенную выборку.

    Returns:
        Кортеж ``(texts, labels)``.
    """
    if not path:
        return texts, labels
    frame = pd.read_csv(ROOT / path)
    if exclude and "original" in frame.columns:
        before = len(frame)
        frame = frame[~frame["original"].isin(exclude)]
        logger.info("Парафразы: исключено %d строк из валидации", before - len(frame))
    extra_texts = frame["text"].astype(str).tolist()
    extra_labels = frame["label"].to_numpy()
    logger.info("Парафразы: +%d текстов из %s", len(extra_texts), path)
    return texts + extra_texts, np.concatenate([labels, extra_labels])


def grouped_holdout(
    frame: pd.DataFrame, *, val_size: float = 0.15, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит train на fit/val без утечки одинаковых ``text_clean``.

    Args:
        frame: DataFrame с ``text_clean``, ``label``, ``source``.
        val_size: Доля валидации.
        seed: Seed.

    Returns:
        Кортеж ``(fit, val)``.
    """
    n_splits = max(2, round(1 / val_size))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_idx, val_idx = next(
        splitter.split(frame, make_stratum(frame), groups=frame["text_clean"])
    )
    return (
        frame.iloc[fit_idx].reset_index(drop=True),
        frame.iloc[val_idx].reset_index(drop=True),
    )


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="DeepPavlov/rubert-base-cased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--search", action="store_true", help="мини-поиск lr")
    parser.add_argument(
        "--halving-search",
        action="store_true",
        help="двухраундовый successive halving по lr и weight decay",
    )
    parser.add_argument(
        "--augment",
        choices=("none", "format", "eda", "both"),
        default="none",
        help="аугментация: форматирование, EDA-lite или обе",
    )
    parser.add_argument(
        "--augment-file",
        default=None,
        help="CSV с парафразами (text,label) для дополнительной аугментации",
    )
    parser.add_argument(
        "--label-smoothing", type=float, default=0.0, help="сглаживание меток"
    )
    parser.add_argument("--rdrop", type=float, default=0.0, help="вес R-Drop")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--select-metric",
        default="f1_fake",
        choices=("accuracy", "f1_fake", "macro_f1"),
        help="метрика выбора порога на валидации",
    )
    parser.add_argument(
        "--attn", default="eager", choices=("eager", "sdpa"), help="реализация внимания"
    )
    parser.add_argument(
        "--normalize-format",
        action="store_true",
        help="нижний регистр без пунктуации для train и test",
    )
    parser.add_argument("--smoke", type=int, default=0, help="ограничить train")
    parser.add_argument(
        "--train-path",
        default="data/prepared_datasets/final_train.csv",
        help="CSV обучающей выборки",
    )
    parser.add_argument(
        "--test-path",
        default="data/prepared_datasets/final_test.csv",
        help="CSV отложенного теста",
    )
    parser.add_argument("--out", default="artifacts/transformer_rubert_2.0.0")
    parser.add_argument("--report", default="reports/transformer_metrics.json")
    parser.add_argument(
        "--final-config",
        default=None,
        help="JSON с финальными гиперпараметрами и порогом (без поиска и валидации)",
    )
    return parser.parse_args()


def build_model(args: argparse.Namespace, **overrides: object) -> TransformerTextModel:
    """Собирает модель с общими настройками и переопределениями."""
    params = {
        "model_name": args.model,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "patience": args.patience,
        "seed": SEED,
        "label_smoothing": args.label_smoothing,
        "rdrop_weight": args.rdrop,
        "weight_decay": args.weight_decay,
        "attn_implementation": args.attn,
    }
    params.update(overrides)
    return TransformerTextModel(TransformerConfig(**params))


def main() -> None:
    """Обучает трансформер и сохраняет результаты."""
    args = parse_args()
    fixed_threshold: float | None = None
    config_path: Path | None = None
    if args.final_config:
        config_path = Path(args.final_config)
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        final_xlm_r = json.loads(config_path.read_text(encoding="utf-8"))["xlm_r"]
        args.model = str(final_xlm_r["model"])
        args.epochs = int(final_xlm_r["epochs"])
        args.lr = float(final_xlm_r["lr"])
        args.weight_decay = float(final_xlm_r["weight_decay"])
        args.max_length = int(final_xlm_r["max_length"])
        args.batch_size = int(final_xlm_r["batch_size"])
        args.normalize_format = bool(
            final_xlm_r.get("normalize_format", args.normalize_format)
        )
        args.select_metric = str(final_xlm_r.get("select_metric", args.select_metric))
        fixed_threshold = float(final_xlm_r["threshold"])
        logger.info("Финальные гиперпараметры XLM-R из %s", config_path)

    train = load_dataset(ROOT / args.train_path)
    test = load_dataset(ROOT / args.test_path)
    if args.normalize_format:
        train["text"] = train["text"].map(normalize_formatting)
        test["text"] = test["text"].map(normalize_formatting)
        logger.info("Формат нормализован: нижний регистр без пунктуации")
    if args.smoke:
        train = train.sample(n=args.smoke, random_state=SEED).reset_index(drop=True)
    logger.info("train=%d test=%d", len(train), len(test))

    if fixed_threshold is not None:
        logger.info(
            "Обучение с фиксированными параметрами: model=%s epochs=%d lr=%s "
            "weight_decay=%s max_length=%d batch_size=%d threshold=%.6f",
            args.model,
            args.epochs,
            args.lr,
            args.weight_decay,
            args.max_length,
            args.batch_size,
            fixed_threshold,
        )
        final = build_model(args, learning_rate=args.lr, epochs=args.epochs)
        train_texts = train["text"].tolist()
        train_labels = train["label"].to_numpy()
        history = final.fit(train_texts, train_labels)
        final.threshold = fixed_threshold
        out_dir = ROOT / args.out
        final.save(out_dir)
        logger.info("Модель сохранена: %s", out_dir)
        scores = final.scores(test["text"].tolist())
        predictions = (scores >= fixed_threshold).astype(int)
        metrics = evaluate(test["label"], predictions, scores=scores)
        matrix = confusion(test["label"], predictions)
        by_source = per_source_report(test, predictions)
        report = {
            "model": args.model,
            "fine_tuned": "all weights",
            "max_length": args.max_length,
            "augment": args.augment,
            "augment_file": args.augment_file,
            "normalize_format": bool(args.normalize_format),
            "best_epoch": args.epochs,
            "learning_rate": args.lr,
            "threshold": fixed_threshold,
            "val_accuracy": None,
            "search_log": [],
            "select_metric": args.select_metric,
            "history": history,
            "test": metrics.to_dict(),
            "confusion": matrix.tolist(),
            "per_source": by_source.to_dict(orient="records"),
            "final_config": (
                str(config_path.relative_to(ROOT))
                if config_path is not None and config_path.is_relative_to(ROOT)
                else str(config_path)
            ),
        }
        report_path = ROOT / args.report
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n=== TRANSFORMER TEST ===")
        print(f"accuracy     : {metrics.accuracy:.4f}")
        print(f"macro F1     : {metrics.macro_f1:.4f}")
        print(f"weighted F1  : {metrics.weighted_f1:.4f}")
        print(f"ROC-AUC      : {metrics.roc_auc:.4f}")
        print(f"PR-AUC (fake): {metrics.pr_auc_fake:.4f}")
        print("confusion    :", matrix.tolist())
        print(f"report       : {report_path}")
        return

    fit, val = grouped_holdout(train)
    logger.info("fit=%d val=%d", len(fit), len(val))

    fit_texts = fit["text"].tolist()
    fit_labels = fit["label"].to_numpy()
    if args.augment != "none":
        fit_texts, fit_labels = augment_texts(fit_texts, fit_labels, args.augment)
        logger.info("Аугментация (%s): fit -> %d", args.augment, len(fit_texts))
    fit_texts, fit_labels = append_augment_file(
        fit_texts, fit_labels, args.augment_file, exclude=set(val["text"].tolist())
    )

    lr = args.lr
    if args.search:
        subset = fit.sample(frac=0.25, random_state=SEED).reset_index(drop=True)
        best_score = -1.0
        for candidate in (1e-5, 2e-5, 3e-5):
            logger.info("Поиск lr=%s на %d примерах", candidate, len(subset))
            probe = build_model(args, learning_rate=candidate, epochs=1)
            probe_texts = subset["text"].tolist()
            probe_labels = subset["label"].to_numpy()
            if args.augment != "none":
                probe_texts, probe_labels = augment_texts(
                    probe_texts, probe_labels, args.augment
                )
            history = probe.fit(
                probe_texts,
                probe_labels,
                val_texts=val["text"].tolist(),
                val_labels=val["label"].to_numpy(),
            )
            score = float(history[-1].get("val_macro_f1", 0.0))
            logger.info("lr=%s -> val macro-F1 %.4f", candidate, score)
            if score > best_score:
                best_score = score
                lr = candidate
        logger.info("Выбран lr=%s", lr)

    search_log: list[dict[str, object]] = []
    if args.halving_search:

        def run_trials(
            configs: list[tuple[float, float]], fraction: float
        ) -> list[tuple[float, float, float]]:
            """Один раунд: обучает конфиги на доле данных."""
            subset = fit.sample(frac=fraction, random_state=SEED).reset_index(drop=True)
            results: list[tuple[float, float, float]] = []
            for learning_rate, weight_decay in configs:
                logger.info(
                    "halving lr=%s wd=%s на %d примерах",
                    learning_rate,
                    weight_decay,
                    len(subset),
                )
                probe = build_model(
                    args,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    epochs=1,
                )
                probe_history = probe.fit(
                    subset["text"].tolist(),
                    subset["label"].to_numpy(),
                    val_texts=val["text"].tolist(),
                    val_labels=val["label"].to_numpy(),
                )
                score = float(probe_history[-1].get("val_macro_f1", 0.0))
                results.append((score, learning_rate, weight_decay))
                search_log.append(
                    {
                        "lr": learning_rate,
                        "weight_decay": weight_decay,
                        "fraction": fraction,
                        "score": round(score, 4),
                    }
                )
            return sorted(results, reverse=True)

        grid = [
            (learning_rate, weight_decay)
            for learning_rate in (1e-5, 2e-5, 3e-5)
            for weight_decay in (0.01, 0.05)
        ]
        first_round = run_trials(grid, 0.05)
        survivors = [
            (learning_rate, weight_decay)
            for _, learning_rate, weight_decay in first_round[:2]
        ]
        second_round = run_trials(survivors, 0.15)
        lr = float(second_round[0][1])
        args.weight_decay = float(second_round[0][2])
        logger.info("Halving выбрал lr=%s weight_decay=%s", lr, args.weight_decay)

    # ── Early stopping на групповой валидации ──────────────────────────────
    model = build_model(args, learning_rate=lr)
    history = model.fit(
        fit_texts,
        fit_labels,
        val_texts=val["text"].tolist(),
        val_labels=val["label"].to_numpy(),
    )
    threshold, val_accuracy = model.choose_threshold(
        val["text"].tolist(),
        val["label"].to_numpy(),
        metric=args.select_metric,
    )
    logger.info(
        "Лучшая эпоха: %d; порог %.3f; val accuracy %.4f",
        model.best_epoch,
        threshold,
        val_accuracy,
    )

    # ── Финальная модель на всём train ─────────────────────────────────────
    final = build_model(args, learning_rate=lr, epochs=max(1, model.best_epoch))
    train_texts = train["text"].tolist()
    train_labels = train["label"].to_numpy()
    if args.augment != "none":
        train_texts, train_labels = augment_texts(
            train_texts, train_labels, args.augment
        )
        logger.info("Аугментация (%s): train -> %d", args.augment, len(train_texts))
    train_texts, train_labels = append_augment_file(
        train_texts, train_labels, args.augment_file
    )
    final.fit(train_texts, train_labels)
    final.threshold = threshold

    out_dir = ROOT / args.out
    final.save(out_dir)
    logger.info("Модель сохранена: %s", out_dir)

    # ── Оценка на тесте ────────────────────────────────────────────────────
    scores = final.scores(test["text"].tolist())
    predictions = (scores >= threshold).astype(int)
    metrics = evaluate(test["label"], predictions, scores=scores)
    matrix = confusion(test["label"], predictions)
    by_source = per_source_report(test, predictions)

    report = {
        "model": args.model,
        "fine_tuned": "all weights",
        "max_length": args.max_length,
        "augment": args.augment,
        "augment_file": args.augment_file,
        "normalize_format": bool(args.normalize_format),
        "best_epoch": model.best_epoch,
        "learning_rate": lr,
        "threshold": threshold,
        "val_accuracy": val_accuracy,
        "search_log": search_log,
        "select_metric": args.select_metric,
        "history": history,
        "test": metrics.to_dict(),
        "confusion": matrix.tolist(),
        "per_source": by_source.to_dict(orient="records"),
    }
    report_path = ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== TRANSFORMER TEST ===")
    print(f"accuracy     : {metrics.accuracy:.4f}")
    print(f"macro F1     : {metrics.macro_f1:.4f}")
    print(f"weighted F1  : {metrics.weighted_f1:.4f}")
    print(f"ROC-AUC      : {metrics.roc_auc:.4f}")
    print(f"PR-AUC (fake): {metrics.pr_auc_fake:.4f}")
    print("confusion    :", matrix.tolist())
    print(f"report       : {report_path}")


if __name__ == "__main__":
    main()

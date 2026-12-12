"""Сравнение трёх моделей на одном отложенном тесте.

Модели:
* классическая — TF-IDF + LinearSVC (production-артефакт 2.0.0);
* нейросеть — GRU на PyTorch (обучается заново с теми же настройками);
* трансформер — дообученный RuBERT (загружается из артефакта).

Скрипт сохраняет JSON и Markdown с таблицей метрик, матрицами ошибок и
примерами ошибок.

Example:
    python scripts/evaluate_all.py
    python scripts/evaluate_all.py --skip-neural
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.models.evaluate import (  # noqa: E402
    confusion,
    evaluate,
    per_source_report,
)
from fake_detector.models.predictor import FakeNewsPredictor  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("evaluate_all")

TRANSFORMER_DIR = ROOT / "artifacts" / "transformer_rubert_2.0.0"
SELECTION_PATH = ROOT / "configs" / "model_selection.json"
REPORTS = ROOT / "reports"


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-neural", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    return parser.parse_args()


def evaluate_arrays(
    name: str,
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
    frame: pd.DataFrame,
    *,
    threshold: float,
) -> dict[str, object]:
    """Считает метрики, матрицу и отчёт по источникам."""
    metrics = evaluate(labels, predictions, scores=scores)
    matrix = confusion(labels, predictions)
    by_source = per_source_report(frame, predictions)
    logger.info(
        "%s: accuracy %.4f, macro-F1 %.4f, weighted-F1 %.4f, ROC-AUC %.4f",
        name,
        metrics.accuracy,
        metrics.macro_f1,
        metrics.weighted_f1,
        metrics.roc_auc,
    )
    return {
        "threshold": float(threshold),
        "metrics": metrics.to_dict(),
        "confusion": matrix.tolist(),
        "per_source": by_source.to_dict(orient="records"),
        "_predictions": predictions,
        "_scores": scores,
    }


def run_svc(test: pd.DataFrame) -> dict[str, object]:
    """Оценивает сохранённый SVC-артефакт."""
    predictor = FakeNewsPredictor.load(
        ROOT / "artifacts" / "fake_news_detector_2.0.0.joblib"
    )
    frame = predictor.predict_frame(test["text"].tolist())
    return evaluate_arrays(
        "LinearSVC",
        test["label"].to_numpy(),
        frame["label"].to_numpy(),
        frame["score"].to_numpy(),
        test,
        threshold=predictor.threshold,
    )


def run_neural(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, object]:
    """Обучает GRU с прежними настройками и оценивает на тесте."""
    from fake_detector.models.neural import fit_text_model

    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    epochs = int(selection["nn_epochs"]["rnn"])
    threshold = float(selection["oof"]["rnn"]["threshold"])
    logger.info("GRU: обучение %d эпох на %d примерах", epochs, len(train))
    model = fit_text_model(
        "rnn",
        train["text_clean"].tolist(),
        train["label"].to_numpy(),
        seed=SEED,
        epochs=epochs,
    )
    scores = model.scores(test["text_clean"].tolist())
    predictions = (scores >= threshold).astype(int)
    result = evaluate_arrays(
        "GRU",
        test["label"].to_numpy(),
        predictions,
        scores,
        test,
        threshold=threshold,
    )
    result["history"] = model.history
    return result


def run_transformer(test: pd.DataFrame) -> dict[str, object]:
    """Загружает RuBERT и оценивает на тесте."""
    from fake_detector.models.transformer import TransformerTextModel

    model = TransformerTextModel.load(TRANSFORMER_DIR)
    scores = model.scores(test["text"].tolist())
    predictions = (scores >= model.threshold).astype(int)
    return evaluate_arrays(
        "RuBERT",
        test["label"].to_numpy(),
        predictions,
        scores,
        test,
        threshold=model.threshold,
    )


def build_tables(results: dict[str, dict[str, object]]) -> pd.DataFrame:
    """Собирает таблицу метрик по моделям."""
    rows = []
    for name, payload in results.items():
        metrics = payload["metrics"]
        rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "pr_auc_fake": metrics["pr_auc_fake"],
                "roc_auc": metrics["roc_auc"],
                "f1_fake": metrics["f1_fake"],
                "threshold": payload["threshold"],
            }
        )
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False)


def error_examples(
    test: pd.DataFrame,
    payload: dict[str, object],
    *,
    limit: int = 8,
) -> list[dict[str, object]]:
    """Возвращает примеры FP и FN с текстом и скором."""
    predictions = payload["_predictions"]
    scores = payload["_scores"]
    labels = test["label"].to_numpy()
    working = test[["text", "source", "label"]].copy()
    working["prediction"] = predictions
    working["score"] = np.round(scores, 4)
    working["error"] = np.where(
        (labels == 0) & (predictions == 1),
        "FP",
        np.where((labels == 1) & (predictions == 0), "FN", ""),
    )
    errors = working[working["error"] != ""]
    rows: list[dict[str, object]] = []
    for kind in ("FP", "FN"):
        subset = errors[errors["error"] == kind].sort_values(
            "score", ascending=kind == "FN"
        )
        for _, row in subset.head(limit).iterrows():
            rows.append(
                {
                    "type": kind,
                    "text": row["text"],
                    "source": row["source"],
                    "true": int(row["label"]),
                    "prediction": int(row["prediction"]),
                    "score": float(row["score"]),
                }
            )
    return rows


def main() -> None:
    """Запускает оценку моделей."""
    args = parse_args()
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "final_train.csv")
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    logger.info("train=%d test=%d", len(train), len(test))

    results: dict[str, dict[str, object]] = {"LinearSVC": run_svc(test)}
    if not args.skip_neural:
        results["GRU"] = run_neural(train, test)
    if not args.skip_transformer:
        if not TRANSFORMER_DIR.exists():
            logger.warning("Нет артефакта трансформера: %s", TRANSFORMER_DIR)
        else:
            results["RuBERT"] = run_transformer(test)

    table = build_tables(results)
    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {
        name: {key: value for key, value in item.items() if not key.startswith("_")}
        for name, item in results.items()
    }
    (REPORTS / "model_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORTS / "model_comparison.md").write_text(
        table.to_markdown(index=False), encoding="utf-8"
    )

    best_name = table.iloc[0]["model"]
    best_payload = results[best_name]
    examples = error_examples(test, best_payload)
    (REPORTS / "error_examples.json").write_text(
        json.dumps(
            {"model": best_name, "examples": examples},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== СРАВНЕНИЕ МОДЕЛЕЙ НА ТЕСТЕ ===")
    print(table.to_string(index=False))
    print("\nЛучшая модель:", best_name)
    print("Матрица ошибок:", best_payload["confusion"])
    print("Отчёт:", REPORTS / "model_comparison.json")


if __name__ == "__main__":
    main()

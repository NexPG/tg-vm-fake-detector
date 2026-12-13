"""Оценивает классические модели на тесте для сводной таблицы.

Порог для каждой модели выбирается на групповой валидации внутри train,
затем модель обучается на всём train и оценивается на тесте.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset, make_stratum  # noqa: E402
from fake_detector.features.vectorizer import FeatureBundle  # noqa: E402
from fake_detector.models.estimator import build_classifier, get_scores  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.thresholds import best_threshold_by_accuracy  # noqa: E402

SELECTION = json.loads(
    (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
)


def grouped_holdout(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит train на fit/val без пересечения групп."""
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    fit_idx, val_idx = next(
        splitter.split(frame, make_stratum(frame), groups=frame["text_clean"])
    )
    return (
        frame.iloc[fit_idx].reset_index(drop=True),
        frame.iloc[val_idx].reset_index(drop=True),
    )


def main() -> None:
    """Считает метрики LR, SGD, CNB и SVC на тесте."""
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "final_train.csv")
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    fit, val = grouped_holdout(train)
    print(f"fit={len(fit)} val={len(val)} test={len(test)}")

    results: dict[str, dict] = {}
    for name in ("svm", "lr", "sgd", "cnb"):
        params = SELECTION["params"].get(name, {})
        bundle, X_fit = FeatureBundle.build(fit["text_clean"].tolist())
        X_val = bundle.transform(val["text_clean"].tolist())
        classifier = build_classifier(name, random_state=SEED, **params)
        classifier.fit(X_fit, fit["label"])
        threshold = best_threshold_by_accuracy(
            val["label"], get_scores(classifier, X_val)
        ).threshold

        bundle, X_train = FeatureBundle.build(train["text_clean"].tolist())
        X_test = bundle.transform(test["text_clean"].tolist())
        classifier = build_classifier(name, random_state=SEED, **params)
        classifier.fit(X_train, train["label"])
        scores = get_scores(classifier, X_test)
        predictions = (scores >= threshold).astype(int)
        metrics = evaluate(test["label"], predictions, scores=scores)
        results[name] = {
            "threshold": threshold,
            "metrics": metrics.to_dict(),
        }
        print(
            name,
            f"acc={metrics.accuracy:.4f}",
            f"macro={metrics.macro_f1:.4f}",
            f"weighted={metrics.weighted_f1:.4f}",
            f"pr={metrics.pr_auc_fake:.4f}",
            f"roc={metrics.roc_auc:.4f}",
        )

    path = ROOT / "reports" / "classic_models_metrics.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

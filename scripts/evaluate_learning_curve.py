"""Контрольные эксперименты: хватает ли данных и что выучила классика.

1. Кривая обучения LinearSVC: 5–100 % train.
2. Контроль с перемешанными метками: проверяем, что модель ловит сигнал,
   а не только базовую частоту классов.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.features.vectorizer import FeatureBundle  # noqa: E402
from fake_detector.models.estimator import build_classifier, get_scores  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402

SELECTION = json.loads(
    (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
)
THRESHOLD = 0.47


def fit_and_score(
    train_texts: list[str], train_labels: np.ndarray, test_texts: list[str]
) -> np.ndarray:
    """Обучает SVC на подвыборке и возвращает скоры на тесте."""
    bundle, X_train = FeatureBundle.build(train_texts)
    X_test = bundle.transform(test_texts)
    classifier = build_classifier(
        "svm", random_state=SEED, **SELECTION["params"].get("svm", {})
    )
    classifier.fit(X_train, train_labels)
    return get_scores(classifier, X_test)


def main() -> None:
    """Считает кривую обучения и контроль с перемешанными метками."""
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "final_train.csv")
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")

    results: dict[str, dict] = {"learning_curve": {}, "shuffled": {}}
    print("=== кривая обучения LinearSVC ===")
    for fraction in (0.05, 0.10, 0.25, 0.50, 1.00):
        if fraction >= 1.0:
            subset = train
        else:
            subset, _ = train_test_split(
                train,
                train_size=fraction,
                stratify=train["label"],
                random_state=SEED,
            )
        scores = fit_and_score(
            subset["text_clean"].tolist(),
            subset["label"],
            test["text_clean"].tolist(),
        )
        predictions = (scores >= THRESHOLD).astype(int)
        metrics = evaluate(test["label"], predictions, scores=scores)
        results["learning_curve"][str(fraction)] = {
            "n": len(subset),
            "accuracy": round(metrics.accuracy, 4),
            "macro_f1": round(metrics.macro_f1, 4),
            "roc_auc": round(metrics.roc_auc, 4),
        }
        print(
            f"{fraction:5.0%} n={len(subset):6d} "
            f"acc={metrics.accuracy:.4f} macro={metrics.macro_f1:.4f} "
            f"roc={metrics.roc_auc:.4f}"
        )

    print("\n=== контроль: перемешанные метки ===")
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(train["label"].to_numpy())
    scores = fit_and_score(
        train["text_clean"].tolist(), shuffled, test["text_clean"].tolist()
    )
    predictions = (scores >= THRESHOLD).astype(int)
    metrics = evaluate(test["label"], predictions, scores=scores)
    results["shuffled"] = {
        "accuracy": round(metrics.accuracy, 4),
        "macro_f1": round(metrics.macro_f1, 4),
        "roc_auc": round(metrics.roc_auc, 4),
    }
    print(
        f"shuffled acc={metrics.accuracy:.4f} macro={metrics.macro_f1:.4f} "
        f"roc={metrics.roc_auc:.4f}"
    )

    path = ROOT / "reports" / "learning_curve.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

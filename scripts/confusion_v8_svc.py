"""Матрица ошибок LinearSVC на тесте v8."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.features.vectorizer import FeatureBundle  # noqa: E402
from fake_detector.models.estimator import build_classifier, get_scores  # noqa: E402
from fake_detector.models.evaluate import confusion  # noqa: E402

SELECTION = json.loads(
    (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
)
REPORT = json.loads(
    (ROOT / "reports" / "v8_classic_metrics.json").read_text(encoding="utf-8")
)


def main() -> None:
    """Обучает SVC и сохраняет матрицу ошибок."""
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "v8" / "train.csv")
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "v8" / "test.csv")
    bundle, X_train = FeatureBundle.build(train["text_clean"].tolist())
    X_test = bundle.transform(test["text_clean"].tolist())
    classifier = build_classifier(
        "svm", random_state=SEED, **SELECTION["params"].get("svm", {})
    )
    classifier.fit(X_train, train["label"])
    threshold = float(REPORT["svm"]["threshold"])
    predictions = (get_scores(classifier, X_test) >= threshold).astype(int)
    matrix = confusion(test["label"], predictions).tolist()
    path = ROOT / "reports" / "v8_svc_confusion.json"
    path.write_text(
        json.dumps({"threshold": threshold, "confusion": matrix}, indent=2),
        encoding="utf-8",
    )
    print(matrix)


if __name__ == "__main__":
    main()

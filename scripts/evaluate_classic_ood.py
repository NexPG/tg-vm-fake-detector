"""Проверяет классические модели на OOD-наборе абсурдов и фактов."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.cleaning import clean_text  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.features.vectorizer import FeatureBundle  # noqa: E402
from fake_detector.models.estimator import build_classifier, get_scores  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402

SELECTION = json.loads(
    (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
)
CLASSIC = json.loads(
    (ROOT / "reports" / "classic_models_metrics.json").read_text(encoding="utf-8")
)


def main() -> None:
    """Обучает классику на всём train и оценивает тест и OOD-пробу."""
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "final_train.csv")
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    probe = pd.read_csv(ROOT / "data" / "probes" / "ood_claims.csv")
    probe_texts = [clean_text(text) for text in probe["text"].tolist()]
    probe_labels = probe["label"].to_numpy()

    bundle, X_train = FeatureBundle.build(train["text_clean"].tolist())
    X_test = bundle.transform(test["text_clean"].tolist())
    X_probe = bundle.transform(probe_texts)

    results: dict[str, dict] = {}
    for name in ("svm", "lr", "sgd", "cnb"):
        params = SELECTION["params"].get(name, {})
        threshold = float(CLASSIC[name]["threshold"])
        classifier = build_classifier(name, random_state=SEED, **params)
        classifier.fit(X_train, train["label"])

        test_scores = get_scores(classifier, X_test)
        test_predictions = (test_scores >= threshold).astype(int)
        metrics = evaluate(test["label"], test_predictions, scores=test_scores)

        probe_scores = get_scores(classifier, X_probe)
        probe_predictions = (probe_scores >= threshold).astype(int)
        absurd_as_real = int(((probe_labels == 1) & (probe_predictions == 0)).sum())
        real_as_fake = int(((probe_labels == 0) & (probe_predictions == 1)).sum())
        probe_accuracy = float((probe_predictions == probe_labels).mean())

        results[name] = {
            "threshold": threshold,
            "test_accuracy": round(metrics.accuracy, 4),
            "probe_accuracy": round(probe_accuracy, 3),
            "absurd_as_real": absurd_as_real,
            "real_as_fake": real_as_fake,
            "scores": {
                text: round(float(score), 3)
                for text, score in zip(
                    probe["text"].tolist(), probe_scores, strict=True
                )
            },
        }
        print(
            f"{name:4s} test_acc={metrics.accuracy:.4f} "
            f"probe_acc={probe_accuracy:.3f} "
            f"абсурд→правда={absurd_as_real:2d} правда→фейк={real_as_fake:2d}"
        )

    path = ROOT / "reports" / "classic_ood_probe.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

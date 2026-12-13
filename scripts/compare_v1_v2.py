"""Сравнивает старую прод-модель и модель v2 на тесте v2.

Старая модель видит сырой текст, новая — нормализованный (как в проде).
Отдельно считаем метрики на синтетических абсурдных новостях.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.transformer import TransformerTextModel  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402

MODELS = {
    "v1 RuBERT + paraphrases": (
        "artifacts/transformer_rubert_para_2.0.0",
        "reports/transformer_rubert_para_metrics.json",
        False,
    ),
    "v2 RuBERT": (
        "artifacts/transformer_v2_2.0.0",
        "reports/v2_transformer_metrics.json",
        True,
    ),
}


def block(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Метрики для скоров."""
    predictions = (scores >= threshold).astype(int)
    metrics = evaluate(labels, predictions, scores=scores)
    return {
        "accuracy": round(metrics.accuracy, 4),
        "macro_f1": round(metrics.macro_f1, 4),
        "f1_fake": round(metrics.f1_fake, 4),
        "roc_auc": round(metrics.roc_auc, 4),
        "pr_auc_fake": round(metrics.pr_auc_fake, 4),
    }


def main() -> None:
    """Считает метрики и сохраняет отчёт."""
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "v2" / "test.csv")
    labels = test["label"].to_numpy()
    synthetic_mask = (test["source"] == "synthetic_absurd").to_numpy()

    results: dict[str, dict] = {}
    for name, (artifact, report, normalize) in MODELS.items():
        settings = json.loads((ROOT / report).read_text(encoding="utf-8"))
        threshold = float(settings["threshold"])
        model = TransformerTextModel.load(ROOT / artifact)
        model.threshold = threshold
        texts = test["text"].tolist()
        if normalize:
            texts = [normalize_style(text) for text in texts]
        scores = model.scores(texts)
        results[name] = {
            "threshold": threshold,
            "all": block(labels, scores, threshold),
            "synthetic": block(
                labels[synthetic_mask], scores[synthetic_mask], threshold
            ),
            "real_only": block(
                labels[~synthetic_mask], scores[~synthetic_mask], threshold
            ),
        }
        print("==", name)
        print(" all     ", results[name]["all"])
        print(" synthetic", results[name]["synthetic"])
        print(" real    ", results[name]["real_only"])

    path = ROOT / "reports" / "v1_vs_v2.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

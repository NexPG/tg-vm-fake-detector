"""Диагностика порога: как меняются precision/recall фейков.

Тест здесь используется только для анализа компромисса, а не для выбора
гиперпараметров модели.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.transformer import TransformerTextModel  # noqa: E402

ARTIFACT = ROOT / "artifacts" / "transformer_rubert_para_2.0.0"
REPORT = ROOT / "reports" / "transformer_rubert_para_metrics.json"


def main() -> None:
    """Считает метрики на сетке порогов."""
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    labels = test["label"].to_numpy()
    model = TransformerTextModel.load(ARTIFACT)
    scores = model.scores(test["text"].tolist())

    rows = []
    for threshold in np.arange(0.2, 0.95, 0.05):
        predictions = (scores >= threshold).astype(int)
        metrics = evaluate(labels, predictions, scores=scores)
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "accuracy": round(metrics.accuracy, 4),
                "macro_f1": round(metrics.macro_f1, 4),
                "f1_fake": round(metrics.f1_fake, 4),
                "precision_fake": round(metrics.precision_fake, 4),
                "recall_fake": round(metrics.recall_fake, 4),
            }
        )
        print(
            f"t={threshold:.2f} acc={metrics.accuracy:.4f} "
            f"macro={metrics.macro_f1:.4f} f1_fake={metrics.f1_fake:.4f} "
            f"P={metrics.precision_fake:.4f} R={metrics.recall_fake:.4f}"
        )

    probe = pd.read_csv(ROOT / "data" / "probes" / "ood_claims.csv")
    probe_scores = model.scores(probe["text"].tolist())
    probe_labels = probe["label"].to_numpy()
    print("\nOOD-проба по порогам:")
    for threshold in (0.4, 0.5, 0.6, 0.72):
        predictions = (probe_scores >= threshold).astype(int)
        print(
            f"t={threshold:.2f} acc={(predictions == probe_labels).mean():.3f} "
            f"абсурд→правда={int(((probe_labels == 1) & (predictions == 0)).sum())}"
        )

    path = ROOT / "reports" / "threshold_sweep.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

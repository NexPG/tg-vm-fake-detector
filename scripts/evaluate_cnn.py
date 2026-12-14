"""Обучает CNN на полном train (CPU) и оценивает на тесте."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.neural import fit_text_model  # noqa: E402

SELECTION = json.loads(
    (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
)


def main() -> None:
    """Обучает CNN и сохраняет тестовые метрики."""
    train = load_dataset(ROOT / "data" / "prepared_datasets" / "final_train.csv")
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    epochs = int(SELECTION["nn_epochs"]["cnn"])
    threshold = float(SELECTION["oof"]["cnn"]["threshold"])
    print(f"CNN: epochs={epochs}, threshold={threshold}")
    model = fit_text_model(
        "cnn",
        train["text_clean"].tolist(),
        train["label"].to_numpy(),
        seed=SEED,
        epochs=epochs,
        device="cpu",
    )
    scores = model.scores(test["text_clean"].tolist())
    predictions = (scores >= threshold).astype(int)
    metrics = evaluate(test["label"], predictions, scores=scores)
    print(
        f"acc={metrics.accuracy:.4f} macro={metrics.macro_f1:.4f} "
        f"weighted={metrics.weighted_f1:.4f} pr={metrics.pr_auc_fake:.4f} "
        f"roc={metrics.roc_auc:.4f}"
    )
    payload = {
        "threshold": threshold,
        "metrics": metrics.to_dict(),
        "history": model.history,
    }
    path = ROOT / "reports" / "cnn_metrics.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

"""Внешняя проверка на FactButcher: 423 размеченных утверждения.

FALSE → фейк (1), TRUE → правда (0), MIXED пропускаем.
Это внешний тест, в обучении он не участвует.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.transformer import TransformerTextModel  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402

MAPPING = {"TRUE": 0, "FALSE": 1}


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="data/raw_datasets/external/factbutcher.jsonl"
    )
    parser.add_argument("--artifact", default="artifacts/transformer_v2_2.0.0")
    parser.add_argument("--report", default="reports/v2_transformer_metrics.json")
    parser.add_argument("--out", default="reports/factbutcher_eval.json")
    return parser.parse_args()


def main() -> None:
    """Считает метрики на FactButcher."""
    args = parse_args()
    frame = pd.read_json(ROOT / args.data, lines=True)
    frame = frame[frame["gold_verdict"].isin(MAPPING)].reset_index(drop=True)
    labels = frame["gold_verdict"].map(MAPPING).to_numpy()
    texts = frame["claim"].astype(str).tolist()

    threshold = float(
        json.loads((ROOT / args.report).read_text(encoding="utf-8"))["threshold"]
    )
    settings = json.loads((ROOT / args.report).read_text(encoding="utf-8"))
    if settings.get("normalize_format"):
        texts = [normalize_style(text) for text in texts]
    model = TransformerTextModel.load(ROOT / args.artifact)
    model.threshold = threshold
    scores = model.scores(texts)
    predictions = (scores >= threshold).astype(int)
    metrics = evaluate(labels, predictions, scores=scores)
    print(
        f"n={len(texts)} acc={metrics.accuracy:.4f} "
        f"macro={metrics.macro_f1:.4f} pr={metrics.pr_auc_fake:.4f} "
        f"roc={metrics.roc_auc:.4f}"
    )

    errors = []
    for text, truth, prediction, score in zip(
        texts, labels, predictions, scores, strict=True
    ):
        if int(prediction) != int(truth):
            errors.append(
                {
                    "text": text,
                    "true": "fake" if truth == 1 else "real",
                    "pred": "fake" if prediction == 1 else "real",
                    "p_fake": round(float(score), 3),
                }
            )
    payload = {
        "n": len(texts),
        "threshold": threshold,
        "metrics": metrics.to_dict(),
        "errors": errors[:20],
    }
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

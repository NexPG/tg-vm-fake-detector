"""Разбор ошибок XLM-R v8 на тесте: FP и FN с примерами."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.models.transformer import TransformerTextModel  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402


def main() -> None:
    """Собирает примеры ложноположительных и ложноотрицательных."""
    report = json.loads(
        (ROOT / "reports" / "v8_xlmr_metrics.json").read_text(encoding="utf-8")
    )
    threshold = float(report["threshold"])
    test = pd.read_csv(ROOT / "data" / "prepared_datasets" / "v8" / "test.csv")
    texts = [normalize_style(text) for text in test["text"].astype(str)]
    model = TransformerTextModel.load(ROOT / "artifacts" / "transformer_v8_xlmr_2.0.0")
    model.threshold = threshold
    scores = model.scores(texts)
    predictions = (scores >= threshold).astype(int)
    frame = test.assign(pred=predictions, score=scores)

    false_positive = frame[(frame["label"] == 0) & (frame["pred"] == 1)]
    false_negative = frame[(frame["label"] == 1) & (frame["pred"] == 0)]
    payload = {
        "threshold": threshold,
        "fp": false_positive.nlargest(15, "score")[["text", "source", "score"]].to_dict(
            "records"
        ),
        "fn": false_negative.nsmallest(15, "score")[
            ["text", "source", "score"]
        ].to_dict("records"),
    }
    path = ROOT / "reports" / "v8_error_examples.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FP", len(false_positive), "FN", len(false_negative))
    print("saved", path)


if __name__ == "__main__":
    main()

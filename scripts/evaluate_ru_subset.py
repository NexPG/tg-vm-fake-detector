"""Метрики модели на русской части теста v8."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.transformer import TransformerTextModel  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default="artifacts/transformer_v8_xlmr_2.0.0")
    parser.add_argument("--report", default="reports/v8_xlmr_metrics.json")
    parser.add_argument("--out", default="reports/v8_ru_metrics.json")
    return parser.parse_args()


def main() -> None:
    """Считает метрики на русском подмножестве."""
    args = parse_args()
    import pandas as pd

    test = pd.read_csv(ROOT / "data" / "prepared_datasets" / "v8" / "test.csv")
    ru = test[test["lang"] == "ru"].reset_index(drop=True)
    settings = json.loads((ROOT / args.report).read_text(encoding="utf-8"))
    threshold = float(settings["threshold"])
    texts = ru["text"].astype(str).tolist()
    if settings.get("normalize_format"):
        texts = [normalize_style(text) for text in texts]
    model = TransformerTextModel.load(ROOT / args.artifact)
    model.threshold = threshold
    scores = model.scores(texts)
    predictions = (scores >= threshold).astype(int)
    metrics = evaluate(ru["label"], predictions, scores=scores)
    by_source = (
        ru.assign(pred=predictions)
        .groupby("source")
        .apply(
            lambda group: round(float((group["pred"] == group["label"]).mean()), 4),
            include_groups=False,
        )
        .to_dict()
    )
    payload = {
        "n": len(ru),
        "threshold": threshold,
        "metrics": metrics.to_dict(),
        "accuracy_by_source": by_source,
    }
    path = ROOT / args.out
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"RU n={len(ru)} acc={metrics.accuracy:.4f} "
        f"macro={metrics.macro_f1:.4f} f1_fake={metrics.f1_fake:.4f} "
        f"pr={metrics.pr_auc_fake:.4f} roc={metrics.roc_auc:.4f}"
    )
    print("saved", path)


if __name__ == "__main__":
    main()

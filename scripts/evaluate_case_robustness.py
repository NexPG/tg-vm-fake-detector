"""Сравнивает устойчивость cased и uncased RuBERT к регистру и пунктуации.

Оба артефакта уже обучены; здесь меняется только входной текст:
исходный, нижний регистр, нижний регистр без пунктуации.
Порог берётся из соответствующего отчёта, тест не переобучается.
"""

from __future__ import annotations

import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.transformer import TransformerTextModel  # noqa: E402

PUNCT = string.punctuation + "«»—–…№"
PUNCT_RE = re.compile(f"[{re.escape(PUNCT)}]")
SPACE_RE = re.compile(r"\s+")

MODELS = {
    "cased": (
        ROOT / "artifacts" / "transformer_rubert_2.0.0",
        ROOT / "reports" / "transformer_metrics.json",
    ),
    "uncased": (
        ROOT / "artifacts" / "transformer_rubert_uncased_2.0.0",
        ROOT / "reports" / "transformer_uncased_metrics.json",
    ),
}


def strip_punct(text: str) -> str:
    """Убирает пунктуацию и лишние пробелы."""
    return SPACE_RE.sub(" ", PUNCT_RE.sub(" ", text)).strip()


def main() -> None:
    """Считает accuracy для трёх вариантов текста на тесте."""
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    labels = test["label"].to_numpy()
    raw = test["text"].tolist()
    variants = {
        "raw": raw,
        "lower": [text.lower() for text in raw],
        "lower_no_punct": [strip_punct(text.lower()) for text in raw],
    }

    results: dict[str, dict] = {}
    for name, (artifact, report_path) in MODELS.items():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        threshold = float(report["threshold"])
        model = TransformerTextModel.load(artifact)
        model.threshold = threshold
        per_variant: dict[str, dict] = {}
        for variant, texts in variants.items():
            scores = model.scores(texts)
            predictions = (scores >= threshold).astype(int)
            metrics = evaluate(labels, predictions, scores=scores)
            per_variant[variant] = {
                "accuracy": round(metrics.accuracy, 4),
                "macro_f1": round(metrics.macro_f1, 4),
                "f1_fake": round(metrics.f1_fake, 4),
            }
            print(
                f"{name:8s} {variant:15s} acc={metrics.accuracy:.4f} "
                f"macro={metrics.macro_f1:.4f} f1_fake={metrics.f1_fake:.4f}"
            )
        results[name] = {
            "threshold": threshold,
            "variants": per_variant,
            "accuracy_drop_lower": round(
                per_variant["raw"]["accuracy"] - per_variant["lower"]["accuracy"], 4
            ),
            "accuracy_drop_no_punct": round(
                per_variant["raw"]["accuracy"]
                - per_variant["lower_no_punct"]["accuracy"],
                4,
            ),
        }

    path = ROOT / "reports" / "case_robustness.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

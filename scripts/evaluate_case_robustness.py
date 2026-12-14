"""Сравнивает устойчивость моделей к регистру и пунктуации.

Меняется только входной текст; порог берётся из отчёта модели, тест
не переобучается.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.data.datasets import load_dataset  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.transformer import TransformerTextModel  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402

MODELS = {
    "v2 RuBERT": (
        "artifacts/transformer_v2_2.0.0",
        "reports/v2_transformer_metrics.json",
    ),
    "RuBERT cased": (
        "artifacts/transformer_rubert_2.0.0",
        "reports/transformer_metrics.json",
    ),
    "RuBERT uncased": (
        "artifacts/transformer_rubert_uncased_2.0.0",
        "reports/transformer_uncased_metrics.json",
    ),
    "RuBERT conversational": (
        "artifacts/transformer_rubert_conv_2.0.0",
        "reports/transformer_rubert_conv_metrics.json",
    ),
    "RuModernBERT": (
        "artifacts/transformer_modernbert_2.0.0",
        "reports/transformer_modernbert_metrics.json",
    ),
    "RuBERT + paraphrases": (
        "artifacts/transformer_rubert_para_2.0.0",
        "reports/transformer_rubert_para_metrics.json",
    ),
    "BERTA": (
        "artifacts/transformer_berta_2.0.0",
        "reports/transformer_berta_metrics.json",
    ),
}


def main() -> None:
    """Считает accuracy на трёх вариантах текста для всех артефактов."""
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    labels = test["label"].to_numpy()
    raw = test["text"].tolist()
    variants = {
        "raw": raw,
        "lower": [text.lower() for text in raw],
        "no_punct": [normalize_style(text) for text in raw],
    }

    results: dict[str, dict] = {}
    for name, (artifact, report) in MODELS.items():
        artifact_path = ROOT / artifact
        report_path = ROOT / report
        if not artifact_path.exists() or not report_path.exists():
            print(f"{name:24s} — артефакта нет")
            continue
        settings = json.loads(report_path.read_text(encoding="utf-8"))
        threshold = float(settings["threshold"])
        model = TransformerTextModel.load(artifact_path)
        model.threshold = threshold
        per_variant: dict[str, dict] = {}
        for variant, texts in variants.items():
            if settings.get("normalize_format"):
                texts = [normalize_style(text) for text in texts]
            scores = model.scores(texts)
            predictions = (scores >= threshold).astype(int)
            metrics = evaluate(labels, predictions, scores=scores)
            per_variant[variant] = {
                "accuracy": round(metrics.accuracy, 4),
                "macro_f1": round(metrics.macro_f1, 4),
            }
        results[name] = {
            "threshold": threshold,
            "variants": per_variant,
            "accuracy_drop_lower": round(
                per_variant["raw"]["accuracy"] - per_variant["lower"]["accuracy"], 4
            ),
            "accuracy_drop_no_punct": round(
                per_variant["raw"]["accuracy"] - per_variant["no_punct"]["accuracy"],
                4,
            ),
        }
        print(
            f"{name:24s} raw={per_variant['raw']['accuracy']:.4f} "
            f"lower={per_variant['lower']['accuracy']:.4f} "
            f"no_punct={per_variant['no_punct']['accuracy']:.4f}"
        )

    path = ROOT / "reports" / "case_robustness.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

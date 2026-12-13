"""Сравнивает одиночный скор и ансамбль по вариантам оформления.

Ансамбль: среднее P(fake) по исходному тексту, нижнему регистру и тексту
без пунктуации. Проверяем, что решение не скачет от оформления.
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
from fake_detector.service import normalize_style  # noqa: E402

MODELS = {
    "RuBERT cased": (
        "artifacts/transformer_rubert_2.0.0",
        "reports/transformer_metrics.json",
    ),
    "RuBERT + paraphrases": (
        "artifacts/transformer_rubert_para_2.0.0",
        "reports/transformer_rubert_para_metrics.json",
    ),
}


def ensemble_scores(model: TransformerTextModel, texts: list[str]) -> np.ndarray:
    """Считает среднее P(fake) по трём вариантам оформления."""
    variants = [texts]
    variants.append([text.lower() for text in texts])
    variants.append([normalize_style(text) for text in texts])
    matrix = np.vstack([model.scores(variant) for variant in variants])
    return matrix.mean(axis=0)


def metrics_block(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Считает метрики для скоров и порога."""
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
    """Считает тест, устойчивость и OOD-пробу для обоих режимов."""
    test = load_dataset(ROOT / "data" / "prepared_datasets" / "final_test.csv")
    texts = test["text"].tolist()
    labels = test["label"].to_numpy()
    probe = pd.read_csv(ROOT / "data" / "probes" / "ood_claims.csv")
    probe_texts = probe["text"].tolist()
    probe_labels = probe["label"].to_numpy()

    results: dict[str, dict] = {}
    for name, (artifact, report) in MODELS.items():
        artifact_path = ROOT / artifact
        report_path = ROOT / report
        if not artifact_path.exists() or not report_path.exists():
            continue
        model = TransformerTextModel.load(artifact_path)
        threshold = float(
            json.loads(report_path.read_text(encoding="utf-8"))["threshold"]
        )
        model.threshold = threshold

        single = model.scores(texts)
        ensemble = ensemble_scores(model, texts)
        results[name] = {
            "threshold": threshold,
            "test_single": metrics_block(labels, single, threshold),
            "test_ensemble": metrics_block(labels, ensemble, threshold),
            "robustness": {},
            "ood": {},
        }
        print(f"== {name}")
        print(" single  ", results[name]["test_single"])
        print(" ensemble", results[name]["test_ensemble"])

        for variant_name, variant in (
            ("raw", texts),
            ("lower", [text.lower() for text in texts]),
            ("no_punct", [normalize_style(text) for text in texts]),
        ):
            scores = ensemble_scores(model, variant)
            block = metrics_block(labels, scores, threshold)
            shift = float(np.abs(scores - ensemble).mean())
            block["mean_shift"] = round(shift, 4)
            results[name]["robustness"][variant_name] = block
            print(
                f" {variant_name:9s} acc={block['accuracy']:.4f} " f"shift={shift:.4f}"
            )

        for mode, scores in (
            ("single", model.scores(probe_texts)),
            ("ensemble", ensemble_scores(model, probe_texts)),
        ):
            predictions = (scores >= threshold).astype(int)
            results[name]["ood"][mode] = {
                "accuracy": round(float((predictions == probe_labels).mean()), 3),
                "absurd_as_real": int(((probe_labels == 1) & (predictions == 0)).sum()),
                "real_as_fake": int(((probe_labels == 0) & (predictions == 1)).sum()),
            }
            print(" ood", mode, results[name]["ood"][mode])

    path = ROOT / "reports" / "ensemble_eval.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

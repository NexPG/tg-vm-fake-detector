"""Проверяет модели на ручном наборе очевидных абсурдов и фактов.

Набор ``data/probes/ood_claims.csv`` — диагностический, не тест и не train:
он показывает, ловит ли модель смысловую нелепицу, а не оформление.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.models.transformer import TransformerTextModel  # noqa: E402
from fake_detector.service import normalize_style  # noqa: E402

CANDIDATES = {
    "v8 XLM-R": (
        "artifacts/transformer_v8_xlmr_2.0.0",
        "reports/v8_xlmr_metrics.json",
    ),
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
    "RoSBERTa": (
        "artifacts/transformer_rosberta_2.0.0",
        "reports/transformer_rosberta_metrics.json",
    ),
    "ruRoberta-large": (
        "artifacts/transformer_ruroberta_2.0.0",
        "reports/transformer_ruroberta_metrics.json",
    ),
    "RuBERT conversational": (
        "artifacts/transformer_rubert_conv_2.0.0",
        "reports/transformer_rubert_conv_metrics.json",
    ),
    "RuModernBERT": (
        "artifacts/transformer_modernbert_2.0.0",
        "reports/transformer_modernbert_metrics.json",
    ),
    "BERTA": (
        "artifacts/transformer_berta_2.0.0",
        "reports/transformer_berta_metrics.json",
    ),
    "RuBERT + paraphrases": (
        "artifacts/transformer_rubert_para_2.0.0",
        "reports/transformer_rubert_para_metrics.json",
    ),
    "RuBERT cased + aug": (
        "artifacts/transformer_rubert_aug_2.0.0",
        "reports/transformer_rubert_aug_metrics.json",
    ),
}


def main() -> None:
    """Считает ошибки на OOD-наборе для всех доступных артефактов."""
    probe = pd.read_csv(ROOT / "data" / "probes" / "ood_claims.csv")
    texts = probe["text"].tolist()
    labels = probe["label"].to_numpy()
    results: dict[str, dict] = {}

    for name, (artifact, report) in CANDIDATES.items():
        artifact_path = ROOT / artifact
        report_path = ROOT / report
        if not artifact_path.exists() or not report_path.exists():
            print(f"{name:22s} — артефакта нет")
            continue
        settings = json.loads(report_path.read_text(encoding="utf-8"))
        threshold = float(settings["threshold"])
        probe_texts = texts
        if settings.get("normalize_format"):
            probe_texts = [normalize_style(text) for text in texts]
        model = TransformerTextModel.load(artifact_path)
        model.threshold = threshold
        scores = model.scores(probe_texts)
        predictions = (scores >= threshold).astype(int)
        absurd_as_real = int(((labels == 1) & (predictions == 0)).sum())
        real_as_fake = int(((labels == 0) & (predictions == 1)).sum())
        accuracy = float((predictions == labels).mean())
        results[name] = {
            "threshold": threshold,
            "accuracy": round(accuracy, 3),
            "absurd_as_real": absurd_as_real,
            "real_as_fake": real_as_fake,
            "scores": {
                text: round(float(score), 3)
                for text, score in zip(texts, scores, strict=True)
            },
        }
        print(
            f"{name:22s} acc={accuracy:.3f} "
            f"абсурд→правда={absurd_as_real:2d} правда→фейк={real_as_fake:2d}"
        )

    path = ROOT / "reports" / "ood_probe.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

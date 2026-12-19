"""Обучает GRU на датасете v2 и считает честные метрики."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset, make_stratum  # noqa: E402
from fake_detector.models.evaluate import confusion, evaluate  # noqa: E402
from fake_detector.models.neural import fit_text_model  # noqa: E402
from fake_detector.models.thresholds import best_threshold_by_accuracy  # noqa: E402

SELECTION = json.loads(
    (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/prepared_datasets/v2/train.csv")
    parser.add_argument("--test", default="data/prepared_datasets/v2/test.csv")
    parser.add_argument("--out", default="reports/v2_gru_metrics.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--final-config",
        default=None,
        help="JSON с финальными гиперпараметрами и порогом (без подбора на валидации)",
    )
    return parser.parse_args()


def grouped_holdout(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит train на fit/val без пересечения групп."""
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    fit_idx, val_idx = next(
        splitter.split(frame, make_stratum(frame), groups=frame["text_clean"])
    )
    return (
        frame.iloc[fit_idx].reset_index(drop=True),
        frame.iloc[val_idx].reset_index(drop=True),
    )


def main() -> None:
    """Обучает GRU на v2 и сохраняет метрики."""
    args = parse_args()
    train = load_dataset(ROOT / args.train)
    test = load_dataset(ROOT / args.test)

    history: list[dict[str, float]] = []
    if args.final_config:
        config_path = Path(args.final_config)
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        final_gru = json.loads(config_path.read_text(encoding="utf-8"))["gru"]
        epochs = int(final_gru["epochs"])
        threshold = float(final_gru["threshold"])
        print(
            f"Финальные гиперпараметры GRU из {config_path}: "
            f"epochs={epochs}, threshold={threshold:.6f}; test={len(test)}"
        )
        model = fit_text_model(
            "rnn",
            train["text"].tolist(),
            train["label"].to_numpy(),
            seed=SEED,
            epochs=epochs,
            device=args.device,
        )
        history = model.history
    else:
        fit, val = grouped_holdout(train)
        epochs = int(SELECTION["nn_epochs"]["rnn"])
        print(f"fit={len(fit)} val={len(val)} test={len(test)} epochs={epochs}")

        probe = fit_text_model(
            "rnn",
            fit["text"].tolist(),
            fit["label"].to_numpy(),
            val_texts=val["text"].tolist(),
            y_val=val["label"].to_numpy(),
            seed=SEED,
            epochs=epochs,
            device=args.device,
        )
        threshold = best_threshold_by_accuracy(
            val["label"], probe.scores(val["text"].tolist())
        ).threshold
        history = probe.history

        model = fit_text_model(
            "rnn",
            train["text"].tolist(),
            train["label"].to_numpy(),
            seed=SEED,
            epochs=epochs,
            device=args.device,
        )

    scores = model.scores(test["text"].tolist())
    metrics = evaluate(test["label"], (scores >= threshold).astype(int), scores=scores)
    payload = {
        "threshold": threshold,
        "metrics": metrics.to_dict(),
        "confusion": confusion(
            test["label"], (scores >= threshold).astype(int)
        ).tolist(),
        "history": history,
    }
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"acc={metrics.accuracy:.4f} macro={metrics.macro_f1:.4f} "
        f"pr={metrics.pr_auc_fake:.4f} roc={metrics.roc_auc:.4f}"
    )
    print("saved", path)


if __name__ == "__main__":
    main()

"""Оценивает классические модели на датасете v2."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fake_detector.config import SEED  # noqa: E402
from fake_detector.data.datasets import load_dataset, make_stratum  # noqa: E402
from fake_detector.features.vectorizer import FeatureBundle  # noqa: E402
from fake_detector.models.estimator import build_classifier, get_scores  # noqa: E402
from fake_detector.models.evaluate import evaluate  # noqa: E402
from fake_detector.models.thresholds import best_threshold_by_accuracy  # noqa: E402

SELECTION = json.loads(
    (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/prepared_datasets/v2/train.csv")
    parser.add_argument("--test", default="data/prepared_datasets/v2/test.csv")
    parser.add_argument("--out", default="reports/v2_classic_metrics.json")
    parser.add_argument(
        "--final-config",
        default=None,
        help="JSON с финальными гиперпараметрами и порогами (без подбора на валидации)",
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
    """Считает метрики на v2."""
    args = parse_args()
    train = load_dataset(ROOT / args.train)
    test = load_dataset(ROOT / args.test)
    names = ("svm", "lr", "sgd", "cnb")

    thresholds: dict[str, float] = {}
    params_by_name: dict[str, dict] = {}
    if args.final_config:
        config_path = Path(args.final_config)
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        final_classic = json.loads(config_path.read_text(encoding="utf-8"))["classic"]
        for name in names:
            settings = dict(final_classic[name])
            thresholds[name] = float(settings.pop("threshold"))
            params_by_name[name] = settings
        print("Финальные гиперпараметры и пороги из", config_path)
    else:
        fit, val = grouped_holdout(train)
        print(f"fit={len(fit)} val={len(val)} test={len(test)}")
        bundle, X_fit = FeatureBundle.build(fit["text_clean"].tolist())
        X_val = bundle.transform(val["text_clean"].tolist())
        for name in names:
            params_by_name[name] = SELECTION["params"].get(name, {})
            classifier = build_classifier(
                name, random_state=SEED, **params_by_name[name]
            )
            classifier.fit(X_fit, fit["label"])
            thresholds[name] = best_threshold_by_accuracy(
                val["label"], get_scores(classifier, X_val)
            ).threshold
            print(f"{name:4s} threshold={thresholds[name]:.6f} (val)")
        del bundle, X_fit, X_val
        gc.collect()

    results: dict[str, dict] = {}
    bundle, X_train = FeatureBundle.build(train["text_clean"].tolist())
    X_test = bundle.transform(test["text_clean"].tolist())
    for name in names:
        params = params_by_name[name]
        threshold = thresholds[name]
        print(f"{name:4s} params={params} threshold={threshold:.6f}")
        classifier = build_classifier(name, random_state=SEED, **params)
        classifier.fit(X_train, train["label"])
        scores = get_scores(classifier, X_test)
        metrics = evaluate(
            test["label"], (scores >= threshold).astype(int), scores=scores
        )
        results[name] = {"threshold": threshold, "metrics": metrics.to_dict()}
        print(
            f"{name:4s} acc={metrics.accuracy:.4f} macro={metrics.macro_f1:.4f} "
            f"pr={metrics.pr_auc_fake:.4f} roc={metrics.roc_auc:.4f}"
        )
        del classifier, scores
        gc.collect()
    del bundle, X_train, X_test
    gc.collect()

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()

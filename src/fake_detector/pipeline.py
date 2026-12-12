"""Сквозной пайплайн обучения модели.

Повторяет логику ``final_model.ipynb``, но как обычный код, который можно
запустить из CI, из кронтаба или из командной строки.

Схема работы:

1. загрузка train/test и очистка текстов;
2. разбиение train на fit/val (для подбора порога);
3. обучение TF-IDF + LinearSVC;
4. подбор порога на валидации;
5. переобучение финальной модели на всём train;
6. оценка на тесте и сохранение артефакта.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from fake_detector.config import VAL_SIZE, Settings, get_settings
from fake_detector.data.cleaning import TextCleaner
from fake_detector.data.datasets import load_dataset, make_stratum
from fake_detector.features.vectorizer import FeatureBundle
from fake_detector.models.estimator import build_classifier, get_scores
from fake_detector.models.evaluate import (
    EvaluationReport,
    classification_text,
    confusion,
    evaluate,
    per_source_report,
)
from fake_detector.models.predictor import FakeNewsPredictor
from fake_detector.models.thresholds import best_threshold_by_accuracy
from fake_detector.registry import ModelRegistry

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainingResult:
    """Результат обучения: артефакт плюс отчёт по качеству.

    Attributes:
        predictor: Готовый предиктор.
        report: Отчёт на тестовой выборке.
        validation_accuracy: Accuracy на валидации, по которой подбирался порог.
        threshold: Подобранный порог классификации.
    """

    predictor: FakeNewsPredictor
    report: EvaluationReport
    validation_accuracy: float
    threshold: float

    @property
    def accuracy(self) -> float:
        """Accuracy на тестовой выборке."""
        return self.report.metrics.accuracy

    @property
    def macro_f1(self) -> float:
        """Macro F1 на тестовой выборке."""
        return self.report.metrics.macro_f1


def _grouped_holdout(
    frame: pd.DataFrame, *, val_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит train на fit/val без утечки похожих текстов.

    Группа — ``text_clean``: если две строки совпали после очистки, они
    остаются в одной части. Только на этой val-части подбирается порог,
    поэтому тест не участвует в настройке.

    Args:
        frame: Обучающая выборка с колонками ``text_clean``, ``label``,
            ``source``.
        val_size: Желаемая доля валидации.
        seed: Seed для воспроизводимости.

    Returns:
        Кортеж ``(fit, val)`` с перезапущенными индексами.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = max(2, round(1 / max(val_size, 1e-9)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    groups = frame["text_clean"] if "text_clean" in frame else frame["text"]
    fit_idx, val_idx = next(
        iter(splitter.split(frame, make_stratum(frame), groups=groups))
    )
    return (
        frame.iloc[fit_idx].reset_index(drop=True),
        frame.iloc[val_idx].reset_index(drop=True),
    )


def train_model(
    *,
    settings: Settings | None = None,
    model_name: str = "svm",
    val_size: float = VAL_SIZE,
    C: float | None = None,
    version: str | None = None,
) -> TrainingResult:
    """Обучает модель и возвращает предиктор вместе с отчётом.

    Args:
        settings: Настройки путей и параметров; по умолчанию — стандартные.
        model_name: Какой классификатор обучать (``svm``/``cnb``/``lr``/``sgd``).
        val_size: Доля валидации внутри train — только для подбора порога.
        C: Переопределение параметра регуляризации.
        version: Тег версии для реестра моделей.

    Returns:
        Заполненный :class:`TrainingResult`.

    Raises:
        FileNotFoundError: Если файлы датасета не найдены.
    """
    settings = settings or get_settings()
    cleaner = TextCleaner()

    train = load_dataset(settings.train_path, cleaner=cleaner)
    test = load_dataset(settings.test_path, cleaner=cleaner)
    logger.info("train=%d, test=%d", len(train), len(test))

    # ── Шаг 1. Подбор порога на групповой валидации ────────────────────────
    fit_df, val_df = _grouped_holdout(train, val_size=val_size, seed=settings.seed)

    val_features, X_fit = FeatureBundle.build(fit_df["text_clean"].tolist())
    X_val = val_features.transform(val_df["text_clean"].tolist())

    val_classifier = build_classifier(
        model_name,
        C=settings.best_c if C is None else C,
        random_state=settings.seed,
    )
    val_classifier.fit(X_fit, fit_df["label"])

    val_scores = get_scores(val_classifier, X_val)
    threshold_result = best_threshold_by_accuracy(val_df["label"], val_scores)
    logger.info(
        "Порог %.4f, val accuracy %.3f",
        threshold_result.threshold,
        threshold_result.accuracy,
    )

    # ── Шаг 2. Финальная модель на всём train ───────────────────────────────
    final_features, X_train = FeatureBundle.build(train["text_clean"].tolist())
    X_test = final_features.transform(test["text_clean"].tolist())

    classifier = build_classifier(
        model_name, C=settings.best_c if C is None else C, random_state=settings.seed
    )
    classifier.fit(X_train, train["label"])

    test_scores = get_scores(classifier, X_test)
    predictions = (test_scores >= threshold_result.threshold).astype(int)

    metrics = evaluate(test["label"], predictions, scores=test_scores)
    report = EvaluationReport(
        metrics=metrics,
        classification=classification_text(test["label"], predictions),
        confusion=confusion(test["label"], predictions),
        per_source=per_source_report(test, predictions),
    )
    logger.info("\n%s", report.render())

    predictor = FakeNewsPredictor(
        classifier,
        final_features,
        threshold_result.threshold,
        cleaner=cleaner,
        metadata={
            "version": version or "0.1.0",
            "model": model_name,
            "C": settings.best_c if C is None else C,
            "threshold": threshold_result.threshold,
            "validation_accuracy": threshold_result.accuracy,
            "train_rows": len(train),
            "test_rows": len(test),
            "test_accuracy": metrics.accuracy,
            "test_macro_f1": metrics.macro_f1,
            "test_f1_fake": metrics.f1_fake,
            "seed": settings.seed,
        },
    )

    return TrainingResult(
        predictor=predictor,
        report=report,
        validation_accuracy=threshold_result.accuracy,
        threshold=threshold_result.threshold,
    )


def train_and_register(
    *,
    settings: Settings | None = None,
    model_name: str = "svm",
    version: str | None = None,
    promote: bool = True,
) -> tuple[TrainingResult, Path]:
    """Обучает модель и записывает её в реестр версий.

    Args:
        settings: Настройки путей и параметров.
        model_name: Имя классификатора.
        version: Тег версии; по умолчанию — текущее время в UTC.
        promote: Пометить ли версию как production-активную.

    Returns:
        Кортеж ``(результат обучения, путь к артефакту)``.
    """
    settings = settings or get_settings()
    registry = ModelRegistry(settings.artifacts_dir)
    tag = version or registry.next_version()

    result = train_model(settings=settings, model_name=model_name, version=tag)
    path = registry.save(result.predictor, tag=tag, promote=promote)
    logger.info("Версия %s сохранена в %s", tag, path)
    return result, path


def run_benchmark(
    *,
    settings: Settings | None = None,
    model_names: tuple[str, ...] = ("svm", "cnb", "lr", "sgd"),
) -> pd.DataFrame:
    """Сравнивает несколько моделей на одной и той же выборке.

    Нужен, чтобы не менять модель в проде на глаз: сравнение идёт по
    одинаковым train/test, поэтому разница в метриках объясняется только
    архитектурой модели и подбором гиперпараметров.

    Порог для каждой модели подбирается на групповой валидации внутри train;
    тест используется только для итоговой оценки, а не для настройки.

    Args:
        settings: Настройки путей.
        model_names: Какие модели сравнивать.

    Returns:
        DataFrame с метриками, отсортированный по accuracy по убыванию.
    """
    settings = settings or get_settings()
    cleaner = TextCleaner()
    train = load_dataset(settings.train_path, cleaner=cleaner)
    test = load_dataset(settings.test_path, cleaner=cleaner)

    fit_df, val_df = _grouped_holdout(train, val_size=VAL_SIZE, seed=settings.seed)
    val_bundle, X_fit = FeatureBundle.build(fit_df["text_clean"].tolist())
    X_val = val_bundle.transform(val_df["text_clean"].tolist())

    bundle, X_train = FeatureBundle.build(train["text_clean"].tolist())
    X_test = bundle.transform(test["text_clean"].tolist())

    rows: list[dict[str, object]] = []
    for name in model_names:
        classifier = build_classifier(
            name, C=settings.best_c, random_state=settings.seed
        )
        classifier.fit(X_fit, fit_df["label"])
        threshold_result = best_threshold_by_accuracy(
            val_df["label"], get_scores(classifier, X_val)
        )

        classifier.fit(X_train, train["label"])
        scores = get_scores(classifier, X_test)
        predictions = (scores >= threshold_result.threshold).astype(int)
        metrics = evaluate(test["label"], predictions, scores=scores, with_ci=False)
        rows.append(
            {
                "model": name,
                "threshold": threshold_result.threshold,
                "val_accuracy": threshold_result.accuracy,
                **metrics.to_dict(),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("accuracy", ascending=False)
        .reset_index(drop=True)
    )

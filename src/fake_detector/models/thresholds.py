"""Подбор порога классификации.

``LinearSVC`` не возвращает вероятности — только знак и величину
``decision_function``. Метку «фейк» ставим, когда скор выше порога ``t``.
В ноутбуках порог подбирается перебором по квантилям распределения скоров
на валидационной выборке, максимизируя accuracy.

Это отдельный модуль, потому что порог — такой же «обучаемый» параметр
модели, как и коэффициенты: его нужно подбирать на валидации, сохранять
вместе с моделью и переносить в прод.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from fake_detector.config import (
    THRESHOLD_GRID_SIZE,
    THRESHOLD_QUANTILE_RANGE,
)


@dataclass(frozen=True, slots=True)
class ThresholdResult:
    """Результат подбора порога.

    Attributes:
        threshold: Значение порога на ``decision_function``.
        accuracy: Accuracy на подборе порога.
        f1_fake: F1 класса «фейк» при этом пороге.
    """

    threshold: float
    accuracy: float
    f1_fake: float


def threshold_grid(scores: np.ndarray, size: int = THRESHOLD_GRID_SIZE) -> np.ndarray:
    """Строит сетку кандидатов по квантилям распределения скоров.

    Квантили, а не равномерная сетка: скоры распределены неравномерно, и
    равномерная сетка дала бы много почти одинаковых кандидатов.

    Args:
        scores: Вектор скоров.
        size: Число кандидатов.

    Returns:
        Отсортированный массив порогов.
    """
    low, high = THRESHOLD_QUANTILE_RANGE
    return np.quantile(np.asarray(scores, dtype=float), np.linspace(low, high, size))


def best_threshold_by_accuracy(
    labels: pd.Series | np.ndarray,
    scores: np.ndarray,
    *,
    size: int = THRESHOLD_GRID_SIZE,
) -> ThresholdResult:
    """Подбирает порог, максимизирующий accuracy.

    Args:
        labels: Истинные метки 0/1.
        scores: Непрерывные скоры модели.
        size: Размер сетки кандидатов.

    Returns:
        Лучший порог и метрики при нём.
    """
    y_true = np.asarray(labels)
    y_score = np.asarray(scores, dtype=float)

    best = ThresholdResult(
        threshold=float(threshold_grid(y_score, size)[0]), accuracy=-1.0, f1_fake=0.0
    )
    for candidate in threshold_grid(y_score, size):
        predicted = (y_score >= candidate).astype(int)
        accuracy = accuracy_score(y_true, predicted)
        if accuracy > best.accuracy:
            best = ThresholdResult(
                threshold=float(candidate),
                accuracy=float(accuracy),
                f1_fake=float(
                    f1_score(y_true, predicted, pos_label=1, zero_division=0)
                ),
            )
    return best


def best_threshold_by_metric(
    labels: pd.Series | np.ndarray,
    scores: np.ndarray,
    *,
    metric: str = "accuracy",
    size: int = THRESHOLD_GRID_SIZE,
) -> ThresholdResult:
    """Подбирает порог по accuracy, F1(fake) или macro-F1.

    Args:
        labels: Истинные метки 0/1.
        scores: Непрерывные скоры «фейка».
        metric: ``accuracy``, ``f1_fake`` или ``macro_f1``.
        size: Число точек сетки.

    Returns:
        Лучший порог и метрики в этой точке.

    Raises:
        ValueError: Если метрика неизвестна.
    """
    y_true = np.asarray(labels)
    y_score = np.asarray(scores, dtype=float)
    grid = threshold_grid(y_score, size)
    best: ThresholdResult | None = None
    best_value = -1.0
    for candidate in grid:
        predicted = (y_score >= candidate).astype(int)
        accuracy = float(accuracy_score(y_true, predicted))
        f1_fake = float(f1_score(y_true, predicted, pos_label=1, zero_division=0))
        macro = float(f1_score(y_true, predicted, average="macro", zero_division=0))
        value = {
            "accuracy": accuracy,
            "f1_fake": f1_fake,
            "macro_f1": macro,
        }.get(metric)
        if value is None:
            raise ValueError(f"неизвестная метрика: {metric}")
        if value > best_value:
            best_value = value
            best = ThresholdResult(
                threshold=float(candidate),
                accuracy=accuracy,
                f1_fake=f1_fake,
            )
    assert best is not None
    return best


def threshold_curve(
    labels: pd.Series | np.ndarray,
    scores: np.ndarray,
    *,
    size: int = THRESHOLD_GRID_SIZE,
) -> pd.DataFrame:
    """Считает метрики по всей сетке порогов.

    Нужна, чтобы увидеть компромисс accuracy / F1(fake) / F1(real) и выбрать
    порог осмысленно, а не только по одной метрике.

    Args:
        labels: Истинные метки 0/1.
        scores: Непрерывные скоры модели.
        size: Размер сетки кандидатов.

    Returns:
        Таблица ``threshold``, ``accuracy``, ``f1_fake``, ``f1_real``.
    """
    y_true = np.asarray(labels)
    y_score = np.asarray(scores, dtype=float)

    rows: list[dict[str, float]] = []
    for candidate in threshold_grid(y_score, size):
        predicted = (y_score >= candidate).astype(int)
        rows.append(
            {
                "threshold": float(candidate),
                "accuracy": float(accuracy_score(y_true, predicted)),
                "f1_fake": float(
                    f1_score(y_true, predicted, pos_label=1, zero_division=0)
                ),
                "f1_real": float(
                    f1_score(y_true, predicted, pos_label=0, zero_division=0)
                ),
            }
        )
    return pd.DataFrame(rows)

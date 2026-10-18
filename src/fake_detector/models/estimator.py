"""Конструирование классификатора и получение сырых «скоров» модели.

В ноутбуках обучались пять моделей (ComplementNB, LinearSVC, LogisticRegression,
SGDClassifier и CNN в PyTorch). Лучшей по out-of-fold точности оказалась
:class:`~sklearn.svm.LinearSVC` с ``C = 0.0496``, поэтому именно она
используется в проде; остальные оценщики оставлены для сравнения.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from fake_detector.config import BEST_C, CLASS_WEIGHT, MAX_ITER, SEED

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)

#: Поддерживаемые модели: имя -> фабрика «чистого» оценщика.
MODEL_REGISTRY: dict[str, str] = {
    "svm": "LinearSVC",
    "cnb": "ComplementNB",
    "lr": "LogisticRegression",
    "sgd": "SGDClassifier",
}


def build_classifier(
    name: str = "svm",
    *,
    C: float = BEST_C,
    random_state: int = SEED,
    **overrides: object,
) -> BaseEstimator:
    """Создаёт не обученный классификатор по имени.

    Args:
        name: Одно из имён в :data:`MODEL_REGISTRY`.
        C: Параметр регуляризации для линейных моделей.
        random_state: Seed для воспроизводимости.
        **overrides: Дополнительные параметры, передаваемые конструктору.

    Returns:
        Не обученный экземпляр классификатора.

    Raises:
        ValueError: Если имя модели неизвестно.
    """
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Неизвестная модель {name!r}. Доступны: {sorted(MODEL_REGISTRY)}"
        )

    common: dict[str, object] = dict(overrides)

    if key == "svm":
        return LinearSVC(
            C=C,
            max_iter=MAX_ITER,
            class_weight=CLASS_WEIGHT,
            random_state=random_state,
            **common,  # type: ignore[arg-type]
        )
    if key == "cnb":
        # ComplementNB не принимает class_weight и random_state:
        # он и так оптимизирован под дисбаланс классов.
        return ComplementNB(**common)  # type: ignore[arg-type]
    if key == "lr":
        return LogisticRegression(
            C=C,
            solver="liblinear",
            max_iter=500,
            class_weight=CLASS_WEIGHT,
            random_state=random_state,
            **common,  # type: ignore[arg-type]
        )
    # SGDClassifier
    return SGDClassifier(
        loss="modified_huber",
        max_iter=40,
        class_weight=CLASS_WEIGHT,
        random_state=random_state,
        **common,  # type: ignore[arg-type]
    )


def get_scores(model: BaseEstimator, features: csr_matrix | np.ndarray) -> np.ndarray:
    """Возвращает непрерывный скор модели для переданных признаков.

    ``LinearSVC`` и ``SGDClassifier`` не умеют ``predict_proba``, поэтому для
    них используется ``decision_function``. Отсюда и необходимость порога
    вместо ``argmax``: см. :mod:`fake_detector.models.thresholds`.

    Args:
        model: Обученный классификатор.
        features: Матрица признаков.

    Returns:
        Вектор скоров; вероятности, если модель их поддерживает.

    Raises:
        TypeError: Если у модели нет ни ``predict_proba``, ни ``decision_function``.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(features)
    raise TypeError(
        f"Модель {type(model).__name__} не поддерживает ни один способ скоринга"
    )

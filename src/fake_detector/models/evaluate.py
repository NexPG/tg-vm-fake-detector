"""Оценка качества: метрики, отчёт по источникам, доверительный интервал."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fake_detector.config import LABEL_FAKE, LABEL_REAL

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Набор ключевых метрик бинарной классификации.

    Attributes:
        accuracy: Доля верных предсказаний.
        precision_fake: Точность класса «фейк» (сколько фейков помечено верно).
        recall_fake: Полнота класса «фейк» (сколько настоящих фейков найдено).
        f1_fake: F1 класса «фейк».
        precision_real: Точность класса «правда».
        recall_real: Полнота класса «правда».
        f1_real: F1 класса «правда».
        macro_f1: Среднее F1 по классам.
        weighted_f1: F1, взвешенный по числу примеров класса.
        roc_auc: ROC-AUC (если переданы скоры).
        pr_auc_fake: PR-AUC для положительного класса «фейк» (если переданы
            скоры). Считается как ``average_precision_score``.
        accuracy_ci_low: Нижняя граница 95 % ДИ для accuracy.
        accuracy_ci_high: Верхняя граница 95 % ДИ для accuracy.
    """

    accuracy: float
    precision_fake: float
    recall_fake: float
    f1_fake: float
    precision_real: float
    recall_real: float
    f1_real: float
    macro_f1: float
    weighted_f1: float
    roc_auc: float
    pr_auc_fake: float
    accuracy_ci_low: float
    accuracy_ci_high: float

    @property
    def balanced_accuracy(self) -> float:
        """Среднее полнот по двум классам."""
        return (self.recall_real + self.recall_fake) / 2

    def to_dict(self) -> dict[str, float]:
        """Возвращает метрики как обычный словарь (для JSON и логов).

        Returns:
            Словарь ``имя метрики -> значение``.
        """
        return dict(asdict(self))

    def to_frame(self) -> pd.DataFrame:
        """Возвращает метрики в виде однострочного DataFrame.

        Returns:
            DataFrame с одной строкой — удобно собирать сводную таблицу.
        """
        return pd.DataFrame([self.to_dict()])


def wilson_interval(
    proportion: float, total: int, z: float = 1.96
) -> tuple[float, float]:
    """Считает доверительный интервал Уилсона для доли успехов.

    Обычный нормальный интервал ``p ± z*sqrt(p(1-p)/n)`` негоден: при
    accuracy около 0.75 он может выйти за границы [0, 1] и оказывается
    неточным у границ. Интервал Уилсона остаётся внутри [0, 1] и асимптотически
    точен.

    Args:
        proportion: Доля успехов в диапазоне [0, 1] (например, accuracy).
        total: Размер выборки, на котором посчитана доля.
        z: Квантиль нормального распределения (1.96 для 95 %).

    Returns:
        Кортеж ``(нижняя_граница, верхняя_граница)``.

    Raises:
        ValueError: Если ``total`` неположительно или доля вне диапазона [0, 1].

    Example:
        >>> low, high = wilson_interval(0.751, 13_580)
        >>> round(low, 3), round(high, 3)
        (0.744, 0.758)
    """
    if total <= 0:
        raise ValueError("Размер выборки должен быть положительным")
    if not 0.0 <= proportion <= 1.0:
        raise ValueError(f"Доля должна быть в диапазоне [0, 1], получено {proportion}")

    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    spread = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    return float(max(0.0, centre - spread)), float(min(1.0, centre + spread))


def evaluate(
    labels: pd.Series | np.ndarray,
    predictions: pd.Series | np.ndarray,
    *,
    scores: pd.Series | np.ndarray | None = None,
    with_ci: bool = True,
) -> ClassificationMetrics:
    """Считает все метрики бинарной классификации.

    Args:
        labels: Истинные метки 0/1.
        predictions: Предсказанные метки 0/1.
        scores: Непрерывные скоры «фейка» (больше — увереннее фейк). Нужны для
            ROC-AUC и PR-AUC; без них эти метрики будут ``NaN``.
        with_ci: Считать ли доверительный интервал для accuracy.

    Returns:
        Заполненный :class:`ClassificationMetrics`.
    """
    y_true = np.asarray(labels)
    y_pred = np.asarray(predictions)

    accuracy = float(accuracy_score(y_true, y_pred))
    if with_ci:
        low, high = wilson_interval(accuracy, len(y_true))
    else:
        low, high = float("nan"), float("nan")

    roc_auc = float("nan")
    pr_auc_fake = float("nan")
    if scores is not None:
        y_score = np.asarray(scores, dtype=float)
        if np.unique(y_true).size == 2:
            roc_auc = float(roc_auc_score(y_true, y_score))
            pr_auc_fake = float(average_precision_score(y_true == LABEL_FAKE, y_score))

    return ClassificationMetrics(
        accuracy=accuracy,
        precision_fake=float(
            precision_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)
        ),
        recall_fake=float(
            recall_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)
        ),
        f1_fake=float(f1_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)),
        precision_real=float(
            precision_score(y_true, y_pred, pos_label=LABEL_REAL, zero_division=0)
        ),
        recall_real=float(
            recall_score(y_true, y_pred, pos_label=LABEL_REAL, zero_division=0)
        ),
        f1_real=float(f1_score(y_true, y_pred, pos_label=LABEL_REAL, zero_division=0)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        weighted_f1=float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        roc_auc=roc_auc,
        pr_auc_fake=pr_auc_fake,
        accuracy_ci_low=low,
        accuracy_ci_high=high,
    )


@dataclass(slots=True)
class EvaluationReport:
    """Полный отчёт об оценке модели.

    Attributes:
        metrics: Сводные метрики.
        classification: Текстовый отчёт sklearn.
        confusion: Матрица ошибок ``[[TN, FP], [FN, TP]]``.
        per_source: Точность по источникам.
    """

    metrics: ClassificationMetrics
    classification: str
    confusion: np.ndarray
    per_source: pd.DataFrame = field(default_factory=pd.DataFrame)

    def render(self) -> str:
        """Собирает отчёт в читаемый текст для логов.

        Returns:
            Многострочная строка с метриками и матрицей ошибок.
        """
        lines = [
            "=" * 60,
            "МЕТРИКИ",
            "=" * 60,
            f"accuracy           : {self.metrics.accuracy:.3f} "
            f"(95% CI [{self.metrics.accuracy_ci_low:.3f}, "
            f"{self.metrics.accuracy_ci_high:.3f}])",
            f"macro F1           : {self.metrics.macro_f1:.3f}",
            f"weighted F1        : {self.metrics.weighted_f1:.3f}",
            f"ROC-AUC            : {self.metrics.roc_auc:.3f}",
            f"PR-AUC (fake)      : {self.metrics.pr_auc_fake:.3f}",
            f"precision (fake)   : {self.metrics.precision_fake:.3f}",
            f"recall (fake)      : {self.metrics.recall_fake:.3f}",
            f"F1 (fake)          : {self.metrics.f1_fake:.3f}",
            f"precision (real)   : {self.metrics.precision_real:.3f}",
            f"recall (real)      : {self.metrics.recall_real:.3f}",
            f"F1 (real)          : {self.metrics.f1_real:.3f}",
            "",
            "=" * 60,
            "МАТРИЦА ОШИБОК (строки — истина, столбцы — предсказание)",
            "=" * 60,
            "              pred=0   pred=1",
            f"true=0 (real) {self.confusion[0, 0]:>8} {self.confusion[0, 1]:>8}",
            f"true=1 (fake) {self.confusion[1, 0]:>8} {self.confusion[1, 1]:>8}",
            "",
            "=" * 60,
            "CLASSIFICATION REPORT",
            "=" * 60,
            self.classification,
        ]
        if not self.per_source.empty:
            lines += [
                "=" * 60,
                "ТОЧНОСТЬ ПО ИСТОЧНИКАМ",
                "=" * 60,
                self.per_source.to_string(index=False),
            ]
        return "\n".join(lines)


def per_source_report(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    *,
    labels: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Считает качество модели отдельно по каждому источнику.

    Это главный диагностический инструмент проекта: общая accuracy ≈ 0.75
    скрывает провал на отдельных доменах (например, ``pubhealth`` ≈ 0.63),
    который видно только в разрезе.

    Args:
        frame: DataFrame с колонкой ``source``.
        predictions: Предсказанные метки в порядке строк ``frame``.
        labels: Истинные метки; по умолчанию берутся из ``frame["label"]``.

    Returns:
        Таблица, отсортированная по возрастанию точности.

    Raises:
        KeyError: Если нет колонки ``source`` или не передан ``labels``.
    """
    if "source" not in frame.columns:
        raise KeyError("В датасете нет колонки 'source'")
    if labels is None:
        if "label" not in frame.columns:
            raise KeyError("Нет колонки 'label' и не передан аргумент labels")
        labels = frame["label"]

    y_true = np.asarray(labels)
    y_pred = np.asarray(predictions)
    if len(y_true) != len(frame) or len(y_pred) != len(frame):
        raise ValueError(
            "Длины labels, predictions и frame должны совпадать: "
            f"{len(y_true)}, {len(y_pred)}, {len(frame)}"
        )

    working = frame[["source"]].copy()
    working["label"] = y_true
    working["pred"] = y_pred

    rows: list[dict[str, float]] = []
    for source, group in working.groupby("source"):
        rows.append(
            {
                "source": source,
                "n": len(group),
                "fake_n": int((group["label"] == LABEL_FAKE).sum()),
                "accuracy": float(accuracy_score(group["label"], group["pred"])),
                "f1_fake": float(
                    f1_score(
                        group["label"],
                        group["pred"],
                        pos_label=LABEL_FAKE,
                        zero_division=0,
                    )
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("accuracy").reset_index(drop=True)


def confusion(
    labels: pd.Series | np.ndarray, predictions: pd.Series | np.ndarray
) -> np.ndarray:
    """Строит матрицу ошибок с фиксированным порядком меток 0, 1.

    Args:
        labels: Истинные метки.
        predictions: Предсказанные метки.

    Returns:
        Матрица 2×2 ``[[TN, FP], [FN, TP]]``.
    """
    return confusion_matrix(
        np.asarray(labels), np.asarray(predictions), labels=[LABEL_REAL, LABEL_FAKE]
    )


def summary_table(evaluations: dict[str, ClassificationMetrics]) -> pd.DataFrame:
    """Собирает сводную таблицу метрик по нескольким моделям.

    Args:
        evaluations: Словарь ``имя модели -> метрики``.

    Returns:
        DataFrame, отсортированный по accuracy по убыванию.
    """
    frame = pd.DataFrame(
        {name: metrics.to_dict() for name, metrics in evaluations.items()}
    ).T
    return frame.sort_values("accuracy", ascending=False)


def classification_text(
    labels: pd.Series | np.ndarray, predictions: pd.Series | np.ndarray
) -> str:
    """Возвращает текстовый ``classification_report`` sklearn.

    Args:
        labels: Истинные метки.
        predictions: Предсказанные метки.

    Returns:
        Отчёт в виде строки.
    """
    return classification_report(
        np.asarray(labels),
        np.asarray(predictions),
        digits=3,
        zero_division=0,
    )

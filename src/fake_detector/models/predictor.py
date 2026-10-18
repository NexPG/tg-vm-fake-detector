"""Инференс: загрузка обученного артефакта и предсказание для новых текстов."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator

from fake_detector.config import (
    CLASS_NAMES,
    LABEL_FAKE,
    LABEL_REAL,
    Settings,
    get_settings,
)
from fake_detector.data.cleaning import TextCleaner
from fake_detector.features.vectorizer import FeatureBundle
from fake_detector.models.thresholds import best_threshold_by_accuracy

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Prediction:
    """Предсказание модели для одного текста.

    Attributes:
        text: Исходный текст.
        label: Метка класса (0 — правда, 1 — фейк).
        class_name: Имя класса: ``"real"`` или ``"fake"``.
        score: Непрерывный скор ``decision_function`` (больше — «фейк»).
        confidence: Калиброванная вероятность класса 1 в диапазоне [0, 1].
        threshold: Порог, использованный для решения.
        cleaned_text: Текст после предобработки.
    """

    text: str
    label: int
    class_name: str
    score: float
    confidence: float
    threshold: float
    cleaned_text: str

    def to_dict(self) -> dict[str, object]:
        """Возвращает предсказание как словарь (для JSON-ответа API).

        Returns:
            Словарь с примитивными типами.
        """
        return {
            "text": self.text,
            "label": self.label,
            "class_name": self.class_name,
            "score": round(self.score, 6),
            "confidence": round(self.confidence, 6),
            "threshold": round(self.threshold, 6),
            "cleaned_text": self.cleaned_text,
        }


def scores_to_probabilities(scores: np.ndarray) -> np.ndarray:
    """Переводит скоры ``decision_function`` в вероятность класса «фейк».

    ``LinearSVC`` не калиброван, поэтому «вероятность» получается через
    логистическую сигмоиду: ``p = 1 / (1 + exp(-s))``. Это приближение,
    честнее назвать его ``confidence``, а не вероятностью в строгом смысле.

    Используется ``scipy.special.expit``, а не ``1 / (1 + np.exp(-s))``:
    при больших по модулю скорах ``exp`` переполняется и даёт ``0``/``1``
    вместо корректных значений около ``3.7e-17`` и ``1.0``.

    Args:
        scores: Вектор скоров.

    Returns:
        Вероятности класса 1 в диапазоне (0, 1).
    """
    return expit(np.asarray(scores, dtype=float))


class FakeNewsPredictor:
    """Готовая к продакшену обёртка над обученной моделью.

    Содержит в себе весь конвейер: очистку текста, векторизацию, модель и
    порог. Один объект — один ответ на вопрос «как в проде классифицировать
    новый текст».

    Example:
        >>> predictor = FakeNewsPredictor.load("artifacts/model.joblib")
        >>> result = predictor.predict("Учёные доказали, что кофе лечит всё")
        >>> result.label
        1
    """

    def __init__(
        self,
        classifier: BaseEstimator,
        features: FeatureBundle,
        threshold: float,
        *,
        cleaner: TextCleaner | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Инициализирует предиктор.

        Args:
            classifier: Обученный классификатор.
            features: Обученный конвейер признаков.
            threshold: Порог по ``decision_function``.
            cleaner: Очиститель текста (по умолчанию — стандартный).
            metadata: Метаданные версии модели для продакшн-контракта.
        """
        self._classifier = classifier
        self._features = features
        self._threshold = float(threshold)
        self._cleaner = cleaner or TextCleaner()
        self._metadata = metadata or {}

    # ── Основной публичный API ──────────────────────────────────────────────
    def predict(self, texts: str | list[str]) -> Prediction | list[Prediction]:
        """Классифицирует один текст или список текстов.

        Args:
            texts: Один текст или список текстов.

        Returns:
            :class:`Prediction` для одного текста либо список для списка.

        Raises:
            ValueError: Если на вход пришёл пустой список.
        """
        if isinstance(texts, str):
            return self._predict_batch([texts])[0]

        items = list(texts)
        if not items:
            raise ValueError("Пустой список текстов")
        return self._predict_batch(items)

    def predict_frame(self, texts: list[str]) -> pd.DataFrame:
        """Классифицирует список текстов и возвращает DataFrame.

        Удобно для пакетной обработки датасета: колонки ``label``,
        ``class_name``, ``score``, ``confidence``.

        Args:
            texts: Список исходных текстов.

        Returns:
            DataFrame с предсказаниями.
        """
        predictions = self._predict_batch(list(texts))
        return pd.DataFrame([prediction.to_dict() for prediction in predictions])

    def explain(self, text: str, top_n: int = 10) -> list[tuple[str, float]]:
        """Возвращает признаки, которые сильнее всего повлияли на решение.

        Для линейной модели вклад признака — это произведение его веса на
        значение TF-IDF. Положительный вклад тянет в сторону «фейк»,
        отрицательный — в сторону «правды».

        Args:
            text: Текст, для которого строится объяснение.
            top_n: Сколько признаков вернуть.

        Returns:
            Список пар ``(признак, вклад)``, отсортированный по модулю вклада.

        Raises:
            AttributeError: Если у модели нет атрибута ``coef_``.
        """
        vectorizer = self._features.word
        cleaned = self._cleaner.clean(text)
        row = vectorizer.transform([cleaned])

        n_word_features = len(vectorizer.vocabulary_)
        coefficients = np.asarray(self._classifier.coef_).ravel()[:n_word_features]
        contributions = row.toarray()[0] * coefficients

        names = np.asarray(vectorizer.get_feature_names_out())
        order = np.argsort(np.abs(contributions))[::-1][:top_n]
        return [(str(names[i]), float(contributions[i])) for i in order]

    # ── Свойства и сохранение ───────────────────────────────────────────────
    @property
    def threshold(self) -> float:
        """Порог классификации."""
        return self._threshold

    @property
    def metadata(self) -> dict[str, object]:
        """Метаданные версии модели."""
        return dict(self._metadata)

    def save(self, path: str | Path) -> Path:
        """Сохраняет предиктор в один файл через ``joblib``.

        Args:
            path: Путь к ``.joblib``-файлу.

        Returns:
            Путь к сохранённому файлу.
        """
        import joblib

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target, compress=3)
        logger.info("Модель сохранена: %s", target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> FakeNewsPredictor:
        """Загружает предиктор из файла.

        Args:
            path: Путь к ``.joblib``-файлу.

        Returns:
            Готовый :class:`FakeNewsPredictor`.

        Raises:
            FileNotFoundError: Если файла нет.
        """
        import joblib

        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(
                f"Файл модели не найден: {source}. Обучите модель командой "
                "`poetry run python -m fake_detector.cli train`."
            )
        return joblib.load(source)  # type: ignore[no-any-return]

    @classmethod
    def default_path(cls, settings: Settings | None = None) -> Path:
        """Возвращает стандартный путь к артефакту модели.

        Args:
            settings: Настройки; по умолчанию — из :func:`get_settings`.

        Returns:
            Путь ``artifacts/fake_news_detector.joblib``.
        """
        settings = settings or get_settings()
        return settings.artifacts_dir / "fake_news_detector.joblib"

    # ── Внутреннее ──────────────────────────────────────────────────────────
    def _predict_batch(self, texts: list[str]) -> list[Prediction]:
        """Классифицирует батч текстов, сохраняя исходный порядок.

        Тексты, из которых после очистки не осталось ни одного слова
        (пустая строка, одни цифры, одни стоп-слова), в модель не идут:
        для них возвращается заглушка ``class_name="empty"``.

        Args:
            texts: Список исходных текстов.

        Returns:
            Список предсказаний в том же порядке, что и вход.
        """
        cleaned = [self._cleaner.clean(text) for text in texts]
        usable = [index for index, value in enumerate(cleaned) if value]

        results: dict[int, Prediction] = {}

        if usable:
            matrix = self._features.transform([cleaned[index] for index in usable])
            scores = np.asarray(self._classifier.decision_function(matrix)).ravel()
            probabilities = scores_to_probabilities(scores)

            for position, index in enumerate(usable):
                score = float(scores[position])
                label = LABEL_FAKE if score >= self._threshold else LABEL_REAL
                results[index] = Prediction(
                    text=texts[index],
                    label=label,
                    class_name=CLASS_NAMES[label],
                    score=score,
                    confidence=float(probabilities[position]),
                    threshold=self._threshold,
                    cleaned_text=cleaned[index],
                )

        for index, value in enumerate(cleaned):
            if not value and index not in results:
                results[index] = Prediction(
                    text=texts[index],
                    label=LABEL_REAL,
                    class_name="empty",
                    score=0.0,
                    confidence=0.0,
                    threshold=self._threshold,
                    cleaned_text="",
                )

        return [results[index] for index in range(len(texts))]

    @classmethod
    def from_parts(
        cls,
        classifier: BaseEstimator,
        features: FeatureBundle,
        *,
        labels: pd.Series | np.ndarray,
        scores: np.ndarray,
        cleaner: TextCleaner | None = None,
        metadata: dict[str, object] | None = None,
    ) -> FakeNewsPredictor:
        """Собирает предиктор и сразу подбирает порог по переданным скорам.

        Args:
            classifier: Обученный классификатор.
            features: Обученный конвейер признаков.
            labels: Истинные метки выборки, по которой подбирается порог.
            scores: Скоры модели на этой выборке.
            cleaner: Очиститель текста.
            metadata: Метаданные версии.

        Returns:
            Готовый предиктор с подобранным порогом.
        """
        threshold = best_threshold_by_accuracy(labels, scores).threshold
        return cls(
            classifier,
            features,
            threshold,
            cleaner=cleaner,
            metadata=metadata,
        )

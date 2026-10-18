"""TF-IDF признаки: объединение словных и символьных n-грамм.

Схема признаков та же, что в ноутбуках, но оформлена объектом
:class:`FeatureBundle`, который умеет и обучаться, и трансформировать.
Это важно для инференса: векторизаторы должны быть обучены **только** на
обучающей выборке, а тестовые тексты пропускаются через ``transform``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from fake_detector.config import (
    CHAR_NGRAM_RANGE,
    MAX_FEATURES,
    MIN_DF,
    SUBLINEAR_TF,
    WORD_NGRAM_RANGE,
)

logger = logging.getLogger(__name__)


def build_vectorizers(
    *,
    word_ngram_range: tuple[int, int] = WORD_NGRAM_RANGE,
    char_ngram_range: tuple[int, int] = CHAR_NGRAM_RANGE,
    min_df: int = MIN_DF,
    max_features: int = MAX_FEATURES,
    sublinear_tf: bool = SUBLINEAR_TF,
) -> tuple[TfidfVectorizer, TfidfVectorizer]:
    """Создаёт пару векторизаторов TF-IDF.

    * словные n-граммы (1–2) — ловят тематику и устойчивые обороты;
    * символьные n-граммы ``char_wb`` (3–5) — спасают на опечатках,
      склейках слов и морфологическом разнообразии.

    Args:
        word_ngram_range: Диапазон размеров словных n-грамм.
        char_ngram_range: Диапазон размеров символьных n-грамм.
        min_df: Минимальное число документов для попадания слова в словарь.
        max_features: Ограничение размера словаря.
        sublinear_tf: Использовать ли ``1 + log(tf)``.

    Returns:
        Кортеж ``(word_vectorizer, char_vectorizer)``, ещё не обученных.
    """
    word = TfidfVectorizer(
        ngram_range=word_ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
    )
    return word, char


@dataclass(slots=True)
class FeatureBundle:
    """Обученный конвейер признаков «слова + символы».

    Attributes:
        word: Векторизатор словных n-грамм.
        char: Векторизатор символьных n-грамм.
    """

    word: TfidfVectorizer
    char: TfidfVectorizer

    @classmethod
    def build(cls, texts: list[str]) -> tuple[FeatureBundle, csr_matrix]:
        """Обучает векторизаторы и возвращает вместе с матрицей признаков.

        Args:
            texts: Очищенные тексты обучающей выборки.

        Returns:
            Кортеж ``(bundle, X)``, где ``X`` — разреженная матрица TF-IDF.
        """
        bundle = cls(*build_vectorizers())
        matrix = bundle.fit_transform(texts)
        logger.info(
            "Признаки: %d текстов -> матрица %s (слова: %d, символы: %d)",
            len(texts),
            matrix.shape,
            len(bundle.word.vocabulary_),
            len(bundle.char.vocabulary_),
        )
        return bundle, matrix

    def fit_transform(self, texts: list[str]) -> csr_matrix:
        """Обучает векторизаторы на текстах и возвращает матрицу признаков.

        Args:
            texts: Очищенные тексты.

        Returns:
            Разреженная матрица TF-IDF.
        """
        return self._stack(
            self.word.fit_transform(texts),
            self.char.fit_transform(texts),
        )

    def transform(self, texts: list[str]) -> csr_matrix:
        """Трансформирует тексты в матрицу признаков.

        Args:
            texts: Очищенные тексты.

        Returns:
            Разреженная матрица TF-IDF.
        """
        return self._stack(
            self.word.transform(texts),
            self.char.transform(texts),
        )

    @staticmethod
    def _stack(word_matrix: csr_matrix, char_matrix: csr_matrix) -> csr_matrix:
        """Горизонтально склеивает две разреженные матрицы.

        Args:
            word_matrix: Матрица словных признаков.
            char_matrix: Матрица символьных признаков.

        Returns:
            Объединённая разреженная матрица.
        """
        return hstack([word_matrix, char_matrix]).tocsr()

    @property
    def feature_count(self) -> int:
        """Общее число признаков в объединённом пространстве."""
        return len(self.word.vocabulary_) + len(self.char.vocabulary_)


def transform_texts(bundle: FeatureBundle, texts: list[str]) -> csr_matrix:
    """Трансформирует тексты обученным бандлом признаков.

    Args:
        bundle: Обученный :class:`FeatureBundle`.
        texts: Очищенные тексты.

    Returns:
        Разреженная матрица TF-IDF.
    """
    return bundle.transform(texts)

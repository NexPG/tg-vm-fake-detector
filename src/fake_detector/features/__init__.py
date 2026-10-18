"""Слой признаков: извлечение текстовых признаков из очищенных текстов."""

from fake_detector.features.vectorizer import (
    FeatureBundle,
    build_vectorizers,
    transform_texts,
)

__all__ = ["FeatureBundle", "build_vectorizers", "transform_texts"]

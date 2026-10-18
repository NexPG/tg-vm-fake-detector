"""Слой данных: очистка текста, чтение и сборка датасетов."""

from fake_detector.data.cleaning import (
    TextCleaner,
    clean_text,
    get_morph,
    get_stopwords,
)
from fake_detector.data.datasets import (
    build_english_frame,
    build_russian_frame,
    count_words,
    load_dataset,
    make_stratum,
    read_any,
    split_train_test,
)

__all__ = [
    "TextCleaner",
    "build_english_frame",
    "build_russian_frame",
    "clean_text",
    "count_words",
    "get_morph",
    "get_stopwords",
    "load_dataset",
    "make_stratum",
    "read_any",
    "split_train_test",
]

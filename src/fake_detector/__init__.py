"""Детектор абсурдных фейков: бинарная классификация текста (правда / фейк).

Пакет разбит на независимые слои:

* :mod:`fake_detector.data`      — загрузка и предобработка текстов;
* :mod:`fake_detector.features`  — извлечение признаков (TF-IDF);
* :mod:`fake_detector.models`    — обучение, оценка и инференс;
* :mod:`fake_detector.pipeline`  — сквозной пайплайн обучения;
* :mod:`fake_detector.evaluate`  — метрики и отчёты;
* :mod:`fake_detector.registry`  — версионирование артефактов модели.

Метки классов: ``0`` — правда, ``1`` — фейк.
"""

from fake_detector.config import (
    BEST_C,
    LABEL_FAKE,
    LABEL_REAL,
    SEED,
    Settings,
    get_settings,
)

__version__ = "1.0.0"

__all__ = [
    "BEST_C",
    "LABEL_FAKE",
    "LABEL_REAL",
    "SEED",
    "Settings",
    "__version__",
    "get_settings",
]

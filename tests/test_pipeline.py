"""Тесты сквозного пайплайна на маленьком синтетическом датасете.

Полный прогон на реальных данных помечен маркером ``slow`` и запускается
явно: ``pytest -m slow``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fake_detector.config import get_settings
from fake_detector.data.cleaning import TextCleaner
from fake_detector.pipeline import train_model


def _make_dataset(path, rows: int = 240) -> None:
    """Создаёт синтетический датасет train/test на диске.

    Args:
        path: Директория, куда записать файлы.
        rows: Число строк в каждом файле.
    """
    import random

    rng = random.Random(42)
    fake_words = [
        "фейк",
        "абсурд",
        "выдумка",
        "невероятный",
        "слух",
        "мистика",
        "вранье",
    ]
    real_words = [
        "заседание",
        "закон",
        "указ",
        "исследование",
        "прогноз",
        "отчёт",
        "бюджет",
    ]

    def make(half: int) -> pd.DataFrame:
        rows_out = []
        for index in range(half):
            label = index % 2
            words = fake_words if label else real_words
            text = " ".join(rng.choice(words) for _ in range(12))
            rows_out.append({"text": text, "label": label, "source": f"src{label}"})
        return pd.DataFrame(rows_out)

    make(rows // 2).to_csv(path / "final_train.csv", index=False)
    make(rows // 2).to_csv(path / "final_test.csv", index=False)


@pytest.fixture(scope="module")
def small_settings(tmp_path_factory):
    """Создаёт настройки, указывающие на синтетические данные.

    Args:
        tmp_path_factory: Фабрика временных директорий pytest.

    Returns:
        Объект :class:`~fake_detector.config.Settings`.
    """
    root = tmp_path_factory.mktemp("data")
    prepared = root / "prepared"
    prepared.mkdir()
    _make_dataset(prepared)
    return get_settings(
        prepared_dir=prepared,
        artifacts_dir=root / "artifacts",
        reports_dir=root / "reports",
    )


@pytest.mark.slow
def test_train_model_produces_metrics(small_settings) -> None:
    """Обучение возвращает метрики в разумных пределах."""
    result = train_model(
        settings=small_settings, model_name="svm", version="test-1.0.0"
    )
    assert 0.0 <= result.accuracy <= 1.0
    assert 0.0 <= result.macro_f1 <= 1.0
    assert result.report.confusion.shape == (2, 2)
    assert result.predictor.threshold == result.threshold


@pytest.mark.slow
def test_predictor_works_after_training(small_settings) -> None:
    """После обучения предиктор классифицирует новый текст."""
    result = train_model(
        settings=small_settings, model_name="svm", version="test-1.0.0"
    )
    prediction = result.predictor.predict(
        "совершенно новый текст про заседание и бюджет"
    )
    assert prediction.class_name in {"real", "fake"}


@pytest.mark.slow
def test_training_is_reproducible(small_settings) -> None:
    """Два прогона с одним seed дают одинаковые метрики."""
    first = train_model(settings=small_settings, model_name="svm", version="a")
    second = train_model(settings=small_settings, model_name="svm", version="b")
    assert first.threshold == pytest.approx(second.threshold)
    assert first.accuracy == pytest.approx(second.accuracy)


@pytest.mark.slow
def test_cleaner_in_pipeline(small_settings) -> None:
    """Очиститель из пайплайна доступен и предсказуем."""
    cleaner = TextCleaner()
    assert cleaner.clean("<b>Тест</b>") == "тест"

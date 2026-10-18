"""Тесты предобработки текста."""

from __future__ import annotations

import pytest

from fake_detector.config import KEEP_TOKENS
from fake_detector.data.cleaning import TextCleaner, clean_text


@pytest.fixture(scope="module")
def cleaner() -> TextCleaner:
    """Возвращает один общий очиститель на модуль.

    Returns:
        Готовый :class:`TextCleaner`.
    """
    return TextCleaner()


def test_lowercases_and_strips_html(cleaner: TextCleaner) -> None:
    """HTML-теги вырезаются, регистр приводится к нижнему."""
    assert cleaner.clean("<b>Привет</b> МИР") == "привет мир"


def test_unescapes_html_entities(cleaner: TextCleaner) -> None:
    """HTML-сущности декодируются, служебные сущности удаляются."""
    result = cleaner.clean("Скажи &quot;привет&quot; &amp; покажи")
    assert "&quot;" not in result
    assert "&amp;" not in result
    assert "привет" in result


def test_normalizes_yo(cleaner: TextCleaner) -> None:
    """«ё» и «е» сходятся к одной нормальной форме.

    Именно ради этого в ноутбуке стоит ``replace("ё", "е")``: без него слова
    «все» и «всё» попали бы в словарь TF-IDF как два разных признака.
    """
    assert cleaner.clean("всё") == cleaner.clean("все") == "всё"


def test_drops_digits_and_short_tokens(cleaner: TextCleaner) -> None:
    """Числа и токены короче двух символов отбрасываются."""
    result = cleaner.clean("В 2018 году в селе А прошёл праздник")
    assert "2018" not in result
    assert "а" not in result.split()


def test_keeps_negations(cleaner: TextCleaner) -> None:
    """Отрицательные частицы не удаляются как стоп-слова.

    Это ключевой момент: в абсурдном фейке отрицание — сильный сигнал.
    """
    result = cleaner.clean("не правда ни без нельзя нет")
    for token in KEEP_TOKENS:
        assert token in result, f"токен {token!r} потерялся"


def test_drops_stopwords(cleaner: TextCleaner) -> None:
    """Стоп-слова из списка NLTK удаляются."""
    result = cleaner.clean("как уже тут быть")
    assert "как" not in result
    assert "уже" not in result
    assert "тут" not in result
    assert "быть" not in result


def test_lemmatizes(cleaner: TextCleaner) -> None:
    """Формы слова сводятся к общей нормальной форме."""
    assert cleaner.clean("новости") == cleaner.clean("новость")
    assert cleaner.clean("бежали") == cleaner.clean("бежал")


def test_handles_none_and_empty(cleaner: TextCleaner) -> None:
    """``None`` и пустая строка не роняют пайплайн."""
    assert cleaner.clean("") == ""
    assert cleaner.clean("   ") == ""
    assert cleaner.clean("!!! 123") == ""
    assert cleaner.clean(None) == ""


def test_english_words_survive(cleaner: TextCleaner) -> None:
    """Английские слова проходят через пайплайн без лемматизации."""
    assert "obama" in cleaner.clean("Obama said something important")


def test_module_level_helper() -> None:
    """Функциональная обёртка даёт тот же результат, что и объект."""
    assert clean_text("<i>Тест</i> текста") == "тест текст"


def test_callable_interface(cleaner: TextCleaner) -> None:
    """Экземпляр вызывается как функция."""
    assert cleaner("Привет мир") == cleaner.clean("Привет мир")


def test_clean_series(cleaner: TextCleaner) -> None:
    """Пакетная очистка сохраняет порядок и очищает каждый элемент."""
    assert cleaner.clean_series(["Один текст", "Два текста"]) == ["текст", "текст"]


def test_is_deterministic(cleaner: TextCleaner) -> None:
    """Повторный вызов возвращает тот же результат (кэш лемматизации)."""
    text = "Корабль уплыл в далёкое море"
    assert cleaner.clean(text) == cleaner.clean(text)


def test_cleaner_is_picklable() -> None:
    """Очиститель сериализуется: иначе модель нельзя было бы сохранить.

    Регрессия на ``functools.lru_cache``: кэш лемматизации держит замыкание
    на метод и без ``__getstate__`` роняет ``joblib.dump``.
    """
    import pickle

    original = TextCleaner()
    restored = pickle.loads(pickle.dumps(original))
    text = "<b>Привет</b> мир и не правда"
    assert restored.clean(text) == original.clean(text)

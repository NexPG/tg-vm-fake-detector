"""Тесты определения языка."""

from __future__ import annotations

import pytest

pytest.importorskip("langdetect")

from fake_detector.language import detect_language, is_supported, language_name


def test_russian_short() -> None:
    """Короткое русское сообщение определяется как ru."""
    assert detect_language("Привет") == "ru"


def test_english_short() -> None:
    """Короткое английское сообщение определяется как en."""
    assert detect_language("Hello") == "en"


def test_english_phrase() -> None:
    """Английская фраза определяется как en."""
    text = "Scientists proved that coffee cures everything"
    assert detect_language(text) == "en"


def test_russian_phrase() -> None:
    """Русская фраза определяется как ru."""
    text = "Минздрав разрешил лечить простуду мороженым"
    assert detect_language(text) == "ru"


def test_other_language() -> None:
    """Другой язык не маскируется под поддерживаемый."""
    text = "Wissenschaftler haben bewiesen, dass Kaffee alles heilt"
    assert detect_language(text) == "de"


def test_digits_are_unknown() -> None:
    """Строка без букв не имеет языка."""
    assert detect_language("12345") == "unknown"


def test_supported_helpers() -> None:
    """Поддерживаются только ru/en, названия языков заданы."""
    assert is_supported("ru")
    assert is_supported("en")
    assert not is_supported("de")
    assert language_name("en") == "английский"

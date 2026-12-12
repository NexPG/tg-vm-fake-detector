"""Тесты форматирования ответов бота."""

from __future__ import annotations

import pytest

pytest.importorskip("aiogram")

from fake_detector.bot.main import format_answer


def test_unsupported_language_message() -> None:
    """Для неподдерживаемого языка бот просит ru/en."""
    text = format_answer({"status": "unsupported_language"})
    assert "русский" in text and "английский" in text


def test_translated_answer_mentions_language() -> None:
    """Для английского текста бот показывает, что был перевод."""
    text = format_answer(
        {
            "status": "classified",
            "class_name": "fake",
            "confidence": 0.9,
            "translated": True,
            "transcript": "Scientists proved that coffee cures everything",
        }
    )
    assert "фейк" in text
    assert "английский" in text


def test_blocked_answer() -> None:
    """Заблокированная тема возвращает причину."""
    text = format_answer(
        {
            "status": "blocked",
            "reason": "Политические и религиозные темы не обсуждаем.",
        }
    )
    assert "не обсуждаем" in text


def test_image_answer_includes_description() -> None:
    """Ответ по картинке содержит описание."""
    text = format_answer(
        {
            "status": "classified",
            "class_name": "fake",
            "confidence": 0.9,
            "image_description": "На фото инопланетянин",
        }
    )
    assert "Описание:" in text
    assert "инопланетянин" in text


def test_vision_unavailable_message() -> None:
    """Без OpenCode бот честно сообщает об этом."""
    text = format_answer({"status": "vision_unavailable"})
    assert "OpenCode" in text

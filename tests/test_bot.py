"""Тесты форматирования ответов бота."""

from __future__ import annotations

import pytest

pytest.importorskip("aiogram")

from fake_detector.bot.main import format_answer, format_description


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


def test_description_is_separate_message() -> None:
    """Описание картинки уходит отдельным сообщением."""
    text = format_description("На фото инопланетянин")
    assert text.startswith("Описание изображения:")
    assert "инопланетянин" in text


def test_answer_does_not_duplicate_description() -> None:
    """В ответе с классом нет повторного описания."""
    text = format_answer(
        {
            "status": "classified",
            "class_name": "fake",
            "confidence": 0.9,
            "image_description": "На фото инопланетянин",
        }
    )
    assert "Описание:" not in text
    assert "фейк" in text


def test_vision_unavailable_message() -> None:
    """Без OpenCode бот честно сообщает об этом."""
    text = format_answer({"status": "vision_unavailable"})
    assert "OpenCode" in text


def test_real_answer_shows_class_confidence() -> None:
    """Для «правды» уверенность — это 1 − P(фейк)."""
    text = format_answer(
        {
            "status": "classified",
            "class_name": "real",
            "confidence": 1.0,
            "prob_fake": 0.0,
        }
    )
    assert "Уверенность: 1.00" in text
    assert "P(фейк): 0.00" in text

"""Тесты форматирования ответов бота."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("aiogram")

from fake_detector.bot.main import (
    START_MESSAGE,
    describe_user,
    format_answer,
    format_description,
    format_transcript,
    verdict_image,
)


def test_unsupported_language_message() -> None:
    """Для неподдерживаемого языка бот просит ru/en."""
    text = format_answer({"status": "unsupported_language"})
    assert "русский" in text and "английский" in text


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
    assert text.startswith("Я вижу тут:")
    assert "инопланетянин" in text


def test_transcript_message() -> None:
    """Расшифровка голосового уходит сообщением «Я услышал»."""
    text = format_transcript("Учёные доказали, что Земля плоская")
    assert text == "Я услышал:\nУчёные доказали, что Земля плоская"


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
    assert "С вероятностью 1.00 я чувствую, что это правда!" in text
    assert "P(фейк): 0.00" in text


def test_fake_answer_phrase() -> None:
    """Для фейка бот пишет фразу про шестое чувство."""
    text = format_answer(
        {
            "status": "classified",
            "class_name": "fake",
            "confidence": 0.93,
            "prob_fake": 0.93,
        }
    )
    assert "С вероятностью 0.93 я чувствую, что это фейк!" in text


def test_start_message() -> None:
    """Приветствие рассказывает про шестое чувство."""
    assert "шестое чувство" in START_MESSAGE
    assert "картинку" in START_MESSAGE


def test_verdict_images_exist() -> None:
    """Для вердиктов есть картинки FAKE и TRUE."""
    fake = verdict_image({"status": "classified", "class_name": "fake"})
    real = verdict_image({"status": "classified", "class_name": "real"})
    assert fake is not None and fake.name == "fake.png"
    assert real is not None and real.name == "true.png"
    assert verdict_image({"status": "blocked"}) is None


def test_describe_user_for_logs() -> None:
    """Лог содержит id, username, имя и chat_id отправителя."""
    message = SimpleNamespace(
        from_user=SimpleNamespace(
            id=123456,
            username="demo_user",
            first_name="Иван",
            last_name="Петров",
        ),
        chat=SimpleNamespace(id=987654),
    )
    label = describe_user(message)  # type: ignore[arg-type]
    assert "user_id=123456" in label
    assert "username=@demo_user" in label
    assert "Иван Петров" in label
    assert "chat_id=987654" in label


def test_describe_user_without_username() -> None:
    """Если username нет, лог всё равно содержит id и chat_id."""
    message = SimpleNamespace(
        from_user=SimpleNamespace(
            id=42,
            username=None,
            first_name="Аноним",
            last_name=None,
        ),
        chat=SimpleNamespace(id=42),
    )
    label = describe_user(message)  # type: ignore[arg-type]
    assert "user_id=42" in label
    assert "username=-" in label
    assert "chat_id=42" in label

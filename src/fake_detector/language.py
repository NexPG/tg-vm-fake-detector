"""Определение языка текста.

Модель XLM-R обрабатывает русский и английский напрямую, без перевода.
Другие языки отклоняются.
"""

from __future__ import annotations

import logging
import re

from fake_detector.config import SUPPORTED_LANGUAGES

logger = logging.getLogger(__name__)

_CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
_LATIN = re.compile(r"[a-z]", re.IGNORECASE)
_COMMON_EN = frozenset(
    {
        "hello",
        "hi",
        "hey",
        "ok",
        "okay",
        "yes",
        "no",
        "thanks",
        "thank",
        "please",
        "fake",
        "real",
        "news",
        "true",
        "false",
        "test",
        "good",
        "bad",
    }
)
_OTHER_CYRILLIC = {"uk", "bg", "be", "sr", "mk"}


def _detect(text: str) -> str | None:
    """Запускает ``langdetect`` и возвращает код языка или ``None``."""
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        return detect(text)
    except Exception:
        return None


def detect_language(text: str) -> str:
    """Определяет язык текста.

    Args:
        text: Текст сообщения.

    Returns:
        Код ISO 639-1 (``ru``, ``en``, ``de``, ...) или ``unknown``.
    """
    stripped = text.strip()
    letters = [char for char in stripped if char.isalpha()]
    if not letters:
        return "unknown"

    cyrillic = sum(1 for char in letters if _CYRILLIC.match(char))
    latin = sum(1 for char in letters if _LATIN.match(char))

    if cyrillic > latin:
        # Для длинного текста доверяем langdetect: украинский/болгарский
        # должны быть отклонены, а не приняты за русский.
        if len(stripped) >= 12:
            code = _detect(stripped)
            if code in _OTHER_CYRILLIC:
                return code
        return "ru"

    words = re.findall(r"[a-z]+", stripped.lower())
    if words and len(words) <= 3 and all(word in _COMMON_EN for word in words):
        return "en"

    return _detect(stripped) or "unknown"


def language_name(code: str) -> str:
    """Человекочитаемое имя языка для ответа бота.

    Args:
        code: Код ISO 639-1.

    Returns:
        Название на русском или сам код.
    """
    names: dict[str, str] = {"ru": "русский", "en": "английский"}
    return names.get(code, code)


def is_supported(code: str) -> bool:
    """Проверяет, поддерживается ли язык."""
    return code in SUPPORTED_LANGUAGES

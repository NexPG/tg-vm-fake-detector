"""Язык текста и перевод EN→RU.

Поддерживаются русский и английский. Английский текст переводится моделью
``Helsinki-NLP/opus-mt-en-ru`` — той же, которой переводили датасет при
подготовке. Другие языки отклоняются.

Определение языка: ``langdetect`` плюс эвристики для коротких сообщений,
на которых статистический детектор ошибается (например, «Привет» или
«Hello»).
"""

from __future__ import annotations

import logging
import os
import re

from fake_detector.config import SUPPORTED_LANGUAGES, TRANSLATION_MODEL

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


class OpusTranslator:
    """Перевод EN→RU моделью ``Helsinki-NLP/opus-mt-en-ru``."""

    def __init__(
        self,
        model_name: str = TRANSLATION_MODEL,
        *,
        device: str | None = None,
        num_beams: int = 4,
        max_length: int = 512,
    ) -> None:
        """Загружает модель.

        Args:
            model_name: Чекпоинт MarianMT.
            device: ``cpu``/``cuda``; по умолчанию CPU.
            num_beams: Beam search при генерации.
            max_length: Максимальная длина перевода.
        """
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = torch.device(
            device or os.getenv("FAKE_DETECTOR_TRANSLATOR_DEVICE", "cpu")
        )
        self.num_beams = num_beams
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Переводчик загружен: %s на %s", model_name, self.device)

    def translate(self, text: str) -> str:
        """Переводит один текст EN→RU.

        Args:
            text: Английский текст.

        Returns:
            Русский перевод (пустая строка, если переводить нечего).
        """
        return self.translate_batch([text])[0]

    def translate_batch(self, texts: list[str]) -> list[str]:
        """Переводит пачку текстов.

        Args:
            texts: Список английских текстов.

        Returns:
            Список переводов в том же порядке.
        """
        if not texts:
            return []
        import torch

        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_length=self.max_length,
                num_beams=self.num_beams,
            )
        return [
            translation.strip()
            for translation in self.tokenizer.batch_decode(
                generated, skip_special_tokens=True
            )
        ]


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

"""Предобработка текста: снятие HTML, токенизация, лемматизация, стоп-слова.

Логика вынесена из ноутбуков без изменений по смыслу: тот же набор регулярных
выражений, тот же словарь стоп-words и тот же морфологический анализатор.
Отличие — состояние объекта вместо глобальных переменных, чтобы очистка была
потокобезопасной и тестируемой.
"""

from __future__ import annotations

import functools
import html
import logging
import re

import nltk
import pymorphy3
from nltk.corpus import stopwords

from fake_detector.config import KEEP_TOKENS, MIN_TOKEN_LEN, STOPWORD_LANGUAGES

logger = logging.getLogger(__name__)

# HTML-теги: <b>, </a>, <!-- ... -->
_TAG_RE = re.compile(r"<[^>]+>")
# HTML-сущности: &quot; &amp; &nbsp; &#39; и т.п.
_JUNK_RE = re.compile(r"&(?:quot|amp|lt|gt|nbsp|#\d+);", re.IGNORECASE)
# Словарь: латиница, кириллица, цифры
_WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
# Слова, в которых есть кириллица (для морфанализатора)
_CYRILLIC_RE = re.compile(r"[а-яе]")


def _ensure_nltk_resource() -> None:
    """Скачивает корпус стоп-слов NLTK, если его ещё нет в системе."""
    try:
        stopwords.words(STOPWORD_LANGUAGES[0])
    except LookupError:
        logger.info("Скачиваем корпус стоп-слов NLTK ...")
        nltk.download("stopwords", quiet=True)


@functools.lru_cache(maxsize=1)
def get_morph() -> pymorphy3.MorphAnalyzer:
    """Возвращает (и кэширует) морфологический анализатор русского языка.

    Returns:
        Экземпляр :class:`pymorphy3.MorphAnalyzer`.
    """
    return pymorphy3.MorphAnalyzer()


@functools.lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    """Возвращает объединённое множество стоп- слов ru+en.

    Из множества исключены отрицательные частицы из :data:`KEEP_TOKENS`:
    «не» и «нет» — сильные признаки абсурдного фейка.

    Returns:
        Неизменяемое множество стоп-слов.
    """
    _ensure_nltk_resource()
    words: set[str] = set()
    for language in STOPWORD_LANGUAGES:
        words.update(stopwords.words(language))
    return frozenset(words - KEEP_TOKENS)


class TextCleaner:
    """Очиститель текста с кэшем лемматизации (pymorphy3 медленный)."""

    def __init__(
        self,
        *,
        keep_tokens: frozenset[str] = KEEP_TOKENS,
        min_token_len: int = MIN_TOKEN_LEN,
        token_cache_size: int = 100_000,
    ) -> None:
        """Инициализирует очиститель текста.

        Args:
            keep_tokens: Токены, которые нельзя удалять как стоп-слова.
            min_token_len: Токены короче этой длины отбрасываются.
            token_cache_size: Максимальный размер кэша нормализации.
        """
        self._morph = get_morph()
        self._stopwords = frozenset(get_stopwords() - keep_tokens)
        self._keep_tokens = keep_tokens
        self._min_token_len = min_token_len
        self._token_cache: functools.lru_cache = functools.lru_cache(
            maxsize=token_cache_size
        )(self._normalize_token_uncached)

    def _normalize_token_uncached(self, token: str) -> str:
        """Лемматизирует токен; вызывается только через кэш.

        Args:
            token: Исходный токен в нижнем регистре.

        Returns:
            Нормальная форма слова либо сам токен, если лемматизация не нужна.
        """
        if token in self._keep_tokens:
            return token
        if _CYRILLIC_RE.search(token):
            parsed = self._morph.parse(token)
            if parsed:
                return parsed[0].normal_form
        return token

    def _normalize_token(self, token: str) -> str:
        """Нормализует токен с использованием кэша.

        Args:
            token: Исходный токен в нижнем регистре.

        Returns:
            Нормальная форма слова.
        """
        return self._token_cache(token)

    # ── Сериализация ────────────────────────────────────────────────────────
    def __getstate__(self) -> dict[str, object]:
        """Исключает кэш лемматизации из состояния объекта.

        ``functools.lru_cache`` держит замыкание на метод и не пишется
        через pickle: без этого шага ``joblib.dump`` падал бы с
        ``PicklingError``, то есть модель нельзя было бы сохранить на диск.
        Кэш восстанавливается лениво в :meth:`__setstate__`.

        Returns:
            Словарь полей без кэша.
        """
        state = self.__dict__.copy()
        state.pop("_token_cache", None)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Восстанавливает объект и пересоздаёт кэш лемматизации.

        Args:
            state: Словарь, полученный из :meth:`__getstate__`.
        """
        self.__dict__.update(state)
        self._token_cache = functools.lru_cache(maxsize=100_000)(
            self._normalize_token_uncached
        )

    def clean(self, text: str) -> str:
        """Очищает один текст.

        Шаги: ``html.unescape`` → удаление HTML-сущностей → удаление тегов →
        нижний регистр и ``ё``→``е`` → токенизация → отбрасывание чисел и
        коротких слов → лемматизация → удаление стоп-слов.

        Args:
            text: Исходный текст (может быть ``None`` или числом).

        Returns:
            Нормализованный текст, слова через пробел.
        """
        if text is None:
            return ""

        prepared = html.unescape(str(text))
        prepared = _JUNK_RE.sub(" ", prepared)
        prepared = _TAG_RE.sub(" ", prepared)
        prepared = prepared.lower().replace("ё", "е")

        tokens: list[str] = []
        for word in _WORD_RE.findall(prepared):
            if word.isdigit() or len(word) < self._min_token_len:
                continue
            normalized = self._normalize_token(word)
            if normalized not in self._stopwords:
                tokens.append(normalized)

        return " ".join(tokens)

    __call__ = clean

    def clean_series(self, texts) -> list[str]:
        """Очищает коллекцию текстов.

        Args:
            texts: Итерируемая коллекция исходных текстов.

        Returns:
            Список очищенных текстов в том же порядке.
        """
        return [self.clean(text) for text in texts]


@functools.lru_cache(maxsize=1)
def _default_cleaner() -> TextCleaner:
    """Кэшированный очиститель по умолчанию."""
    return TextCleaner()


def clean_text(text: str) -> str:
    """Очищает текст «быстрым» способом через кэшированный очиститель.

    Удобная обёртка для ноутбуков и разовых вызовов; внутри пайплайна лучше
    создать один :class:`TextCleaner` и переиспользовать его.

    Args:
        text: Исходный текст.

    Returns:
        Очищенный текст.
    """
    return _default_cleaner().clean(text)

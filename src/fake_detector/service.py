"""Сервисный слой: гейт → классификатор, плюс распознавание речи.

Модуль не зависит от FastAPI и Telegram: его можно тестировать напрямую.
Сервер и бот только вызывают :class:`ClassifyService`.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fake_detector.config import (
    CLASS_NAMES,
    LABEL_FAKE,
    PROJECT_ROOT,
    SUPPORTED_LANGUAGES,
    Settings,
    get_settings,
)
from fake_detector.gate import GateResult, SensitiveTopicGate
from fake_detector.language import detect_language, language_name

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s]|_", re.UNICODE)


def normalize_style(text: str) -> str:
    """Приводит текст к виду «нижний регистр без пунктуации».

    Args:
        text: Исходная строка.

    Returns:
        Нормализованная строка.
    """
    return " ".join(_PUNCT_RE.sub(" ", text.lower()).split())


@dataclass(frozen=True, slots=True)
class ModelPrediction:
    """Предсказание классификатора.

    Attributes:
        label: Метка 0/1.
        score: Непрерывный скор «фейка».
        confidence: Уверенность в диапазоне [0, 1].
        threshold: Порог, использованный моделью.
        model: Имя модели для ответа.
        spread: Разброс вероятностей по вариантам оформления.
    """

    label: int
    score: float
    confidence: float
    threshold: float
    model: str
    spread: float = 0.0


class Classifier(Protocol):
    """Минимальный интерфейс классификатора для сервиса."""

    name: str

    def predict(self, text: str) -> ModelPrediction:
        """Классифицирует один текст."""


class SklearnClassifier:
    """Адаптер над сохранённым ``FakeNewsPredictor`` (SVC)."""

    def __init__(self, path: str | Path | None = None) -> None:
        """Загружает артефакт.

        Args:
            path: Путь к ``.joblib``; по умолчанию — production-артефакт.
        """
        from fake_detector.models.predictor import FakeNewsPredictor

        self.name = "linear-svc"
        self._predictor = FakeNewsPredictor.load(
            path or PROJECT_ROOT / "artifacts" / "fake_news_detector_2.0.0.joblib"
        )

    def predict(self, text: str) -> ModelPrediction:
        """Классифицирует текст.

        Args:
            text: Текст сообщения.

        Returns:
            :class:`ModelPrediction`.
        """
        result = self._predictor.predict(text)
        return ModelPrediction(
            label=result.label,
            score=result.score,
            confidence=result.confidence,
            threshold=result.threshold,
            model=self.name,
        )


class TransformerClassifier:
    """Адаптер над дообученным RuBERT."""

    def __init__(self, directory: str | Path | None = None) -> None:
        """Загружает модель из каталога.

        Args:
            directory: Каталог, сохранённый :meth:`TransformerTextModel.save`.
        """
        from fake_detector.models.transformer import TransformerTextModel

        default = PROJECT_ROOT / "artifacts" / "transformer_rubert_2.0.0"
        env = os.getenv("FAKE_DETECTOR_TRANSFORMER_DIR")
        target = directory or (Path(env) if env else default)
        self.name = Path(target).name
        self._model = TransformerTextModel.load(target)
        override = os.getenv("FAKE_DETECTOR_THRESHOLD")
        if override:
            self._model.threshold = float(override)
        self._ensemble = os.getenv("FAKE_DETECTOR_ENSEMBLE", "0") != "0"
        self._normalize = os.getenv("FAKE_DETECTOR_NORMALIZE", "0") != "0"

    def predict(self, text: str) -> ModelPrediction:
        """Классифицирует текст, усредняя варианты оформления.

        Модель чувствительна к регистру и пунктуации, поэтому в проде
        считается среднее по исходному тексту, нижнему регистру и тексту
        без пунктуации. Это убирает скачки вердикта из-за оформления.

        Args:
            text: Текст сообщения.

        Returns:
            :class:`ModelPrediction`.
        """
        variants = [text]
        if self._normalize:
            text = normalize_style(text)
            variants = [text]
        elif self._ensemble:
            variants.append(text.lower())
            normalized = normalize_style(text)
            if normalized and normalized not in variants:
                variants.append(normalized)
            variants = list(dict.fromkeys(variants))
        scores = [float(score) for score in self._model.scores(variants)]
        score = sum(scores) / len(scores)
        spread = max(scores) - min(scores)
        threshold = float(self._model.threshold)
        label = int(score >= threshold)
        return ModelPrediction(
            label=label,
            score=score,
            confidence=score,
            threshold=threshold,
            model=self.name,
            spread=spread,
        )


class ClassifyService:
    """Сквозной сценарий: текст или аудио → гейт → классификатор."""

    def __init__(
        self,
        classifier: Classifier,
        *,
        gate: SensitiveTopicGate | None = None,
        transcriber: Any = None,
        translator: Any = None,
        detector: Any = None,
        describer: Any = None,
        image_classifier: Classifier | None = None,
    ) -> None:
        """Собирает сервис из готовых компонентов.

        Args:
            classifier: Классификатор фейков для текста и голоса.
            gate: Гейт чувствительных тем; ``None`` — не проверять.
            transcriber: Объект с методом ``transcribe(source) -> str``.
            translator: Объект с методом ``translate(text) -> str``.
            detector: Функция определения языка; по умолчанию
                :func:`fake_detector.language.detect_language`.
            describer: Объект с методом ``describe(image, mime_type) -> str``.
            image_classifier: Отдельный классификатор для описаний картинок;
                ``None`` — использовать основной.
        """
        self.classifier = classifier
        self.gate = gate
        self.transcriber = transcriber
        self.translator = translator
        self.detector = detector or detect_language
        self.describer = describer
        self.image_classifier = image_classifier

    # ── Текст ───────────────────────────────────────────────────────────────
    def classify_text(
        self, text: str, *, classifier: Classifier | None = None
    ) -> dict[str, object]:
        """Проверяет текст гейтом и классифицирует.

        Args:
            text: Текст сообщения.
            classifier: Переопределить классификатор (например, SVC для
                описаний картинок); по умолчанию — основной.

        Returns:
            Словарь ответа для API.

        Raises:
            ValueError: Если текст пустой.
        """
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Пустой текст")

        language = str(self.detector(cleaned))
        if language not in SUPPORTED_LANGUAGES:
            return {
                "status": "unsupported_language",
                "language": language,
                "language_name": language_name(language),
                "text": cleaned,
                "reason": "Поддерживаются только русский и английский.",
            }

        working_text = cleaned
        translated = False
        if language == "en":
            if self.translator is None:
                return {
                    "status": "translation_unavailable",
                    "language": "en",
                    "text": cleaned,
                    "reason": "Переводчик недоступен.",
                }
            working_text = str(self.translator.translate(cleaned)).strip()
            if not working_text:
                return {
                    "status": "translation_failed",
                    "language": "en",
                    "text": cleaned,
                    "reason": "Не удалось перевести текст.",
                }
            translated = True

        gate_result: GateResult | None = None
        if self.gate is not None:
            gate_result = self.gate.check(working_text)
            if gate_result.blocked:
                return {
                    "status": "blocked",
                    "language": language,
                    "translated": translated,
                    "text": working_text,
                    "original_text": cleaned,
                    "gate": gate_result.to_dict(),
                    "reason": gate_result.reason,
                }

        prediction = (classifier or self.classifier).predict(working_text)
        prob_fake = float(prediction.confidence)
        class_confidence = (
            prob_fake if prediction.label == LABEL_FAKE else 1.0 - prob_fake
        )
        spread = float(getattr(prediction, "spread", 0.0))
        uncertain = spread > 0.25 or abs(prob_fake - prediction.threshold) < 0.05
        logger.info(
            "Класс: %s, P(fake)=%.3f, разброс=%.3f, язык=%s, текст=%r",
            CLASS_NAMES[prediction.label],
            prob_fake,
            spread,
            language,
            working_text[:160],
        )
        return {
            "status": "classified",
            "language": language,
            "translated": translated,
            "text": working_text,
            "original_text": cleaned,
            "gate": gate_result.to_dict() if gate_result else None,
            "label": prediction.label,
            "class_name": CLASS_NAMES[prediction.label],
            "score": round(prediction.score, 6),
            "prob_fake": round(prob_fake, 6),
            "prob_real": round(1.0 - prob_fake, 6),
            "confidence": round(class_confidence, 6),
            "style_spread": round(spread, 6),
            "uncertain": bool(uncertain),
            "threshold": round(prediction.threshold, 6),
            "model": prediction.model,
        }

    # ── Аудио ───────────────────────────────────────────────────────────────
    def classify_audio(self, audio: bytes) -> dict[str, object]:
        """Распознаёт речь и классифицирует расшифровку.

        Args:
            audio: Байты аудиофайла (OGG/Opus, WAV, MP3).

        Returns:
            Словарь ответа с полем ``transcript``.

        Raises:
            RuntimeError: Если ASR не подключён.
        """
        if self.transcriber is None:
            raise RuntimeError("ASR не подключён")
        transcript = self.transcriber.transcribe(audio)
        if not transcript:
            return {
                "status": "empty_transcript",
                "transcript": "",
                "reason": "Не удалось распознать речь. Пришлите текст.",
            }
        result = self.classify_text(transcript)
        result["transcript"] = transcript
        return result

    # ── Изображение ─────────────────────────────────────────────────────────
    def classify_image(
        self, image: bytes, mime_type: str = "image/jpeg"
    ) -> dict[str, object]:
        """Описывает изображение LLM и классифицирует описание.

        Args:
            image: Байты изображения.
            mime_type: MIME-тип изображения.

        Returns:
            Словарь ответа с полем ``image_description``.
        """
        if self.describer is None:
            return {
                "status": "vision_unavailable",
                "reason": (
                    "Описание изображений не настроено: добавьте "
                    "OPENCODE_API_KEY в .env."
                ),
            }
        try:
            description = self.describer.describe(image, mime_type)
        except (RuntimeError, ValueError) as error:
            return {"status": "vision_error", "reason": str(error)}
        if not description:
            return {
                "status": "vision_empty",
                "reason": "Модель не смогла описать изображение.",
            }
        result = self.classify_text(description, classifier=self.image_classifier)
        result["image_description"] = description
        return result


def build_service(settings: Settings | None = None) -> ClassifyService:
    """Собирает сервис из переменных окружения.

    Переменные:
        ``FAKE_DETECTOR_MODEL_KIND`` — ``transformer`` (по умолчанию) или ``svc``;
        ``FAKE_DETECTOR_GATE`` — ``0``, чтобы отключить гейт;
        ``FAKE_DETECTOR_ASR`` — ``0``, чтобы отключить распознавание;
        ``FAKE_DETECTOR_TRANSLATOR`` — ``0``, чтобы отключить перевод EN→RU;
        ``FAKE_DETECTOR_VISION`` — ``0``, чтобы отключить описание изображений;
        ``FAKE_DETECTOR_IMAGE_MODEL`` — ``same`` (по умолчанию, RuBERT) или ``svc``.

    Args:
        settings: Настройки путей.

    Returns:
        Готовый :class:`ClassifyService`.
    """
    settings = settings or get_settings()
    kind = os.getenv("FAKE_DETECTOR_MODEL_KIND", "transformer").lower()
    classifier: Classifier = (
        SklearnClassifier() if kind == "svc" else TransformerClassifier()
    )

    gate = None
    if os.getenv("FAKE_DETECTOR_GATE", "1") != "0":
        gate = SensitiveTopicGate()

    transcriber = None
    if os.getenv("FAKE_DETECTOR_ASR", "1") != "0":
        from fake_detector.audio.asr import (
            DEFAULT_EN_MODEL_DIR,
            BilingualVoskTranscriber,
            VoskTranscriber,
        )

        en_dir = Path(os.getenv("FAKE_DETECTOR_ASR_EN_DIR", DEFAULT_EN_MODEL_DIR))
        if en_dir.exists():
            transcriber = BilingualVoskTranscriber()
        else:
            transcriber = VoskTranscriber()

    translator = None
    if os.getenv("FAKE_DETECTOR_TRANSLATOR", "1") != "0":
        from fake_detector.language import OpusTranslator

        translator = OpusTranslator()

    describer = None
    if os.getenv("FAKE_DETECTOR_VISION", "1") != "0":
        from fake_detector.vision import OpenCodeVisionDescriber

        try:
            describer = OpenCodeVisionDescriber()
        except RuntimeError as error:
            logger.warning("Описание изображений отключено: %s", error)

    image_classifier = None
    image_kind = os.getenv("FAKE_DETECTOR_IMAGE_MODEL", "same").lower()
    if image_kind == "svc":
        try:
            image_classifier = SklearnClassifier()
        except FileNotFoundError as error:
            logger.warning("SVC для картинок недоступен: %s", error)

    logger.info(
        "Сервис собран: модель=%s, image=%s, гейт=%s, asr=%s, "
        "переводчик=%s, vision=%s",
        classifier.name,
        image_classifier.name if image_classifier else classifier.name,
        gate is not None,
        transcriber is not None,
        translator is not None,
        describer is not None,
    )
    return ClassifyService(
        classifier,
        gate=gate,
        transcriber=transcriber,
        translator=translator,
        describer=describer,
        image_classifier=image_classifier,
    )

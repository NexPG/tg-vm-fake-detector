"""Тесты сервисного слоя: гейт, классификация, ASR-заглушка."""

from __future__ import annotations

import pytest

from fake_detector.gate import GateResult
from fake_detector.service import ClassifyService, ModelPrediction


class DummyClassifier:
    """Классификатор-заглушка."""

    name = "dummy"

    def predict(self, text: str) -> ModelPrediction:
        return ModelPrediction(
            label=1, score=1.5, confidence=0.82, threshold=0.5, model=self.name
        )


class DummyGate:
    """Гейт-заглушка с фиксированным решением."""

    def __init__(self, blocked: bool) -> None:
        self.blocked = blocked

    def check(self, text: str) -> GateResult:
        return GateResult(
            blocked=self.blocked,
            politics=0.9 if self.blocked else 0.01,
            religion=0.0,
            reason=(
                "Политические и религиозные темы не обсуждаем."
                if self.blocked
                else None
            ),
            top_topics=(("politics", 0.9),) if self.blocked else (),
        )


class DummyTranscriber:
    """ASR-заглушка."""

    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(self, source: bytes) -> str:
        return self.text


class DummyTranslator:
    """Переводчик-заглушка."""

    def __init__(self, translation: str) -> None:
        self.translation = translation
        self.calls: list[str] = []

    def translate(self, text: str) -> str:
        self.calls.append(text)
        return self.translation


class DummyDescriber:
    """Vision-заглушка."""

    def __init__(self, description: str) -> None:
        self.description = description
        self.calls: list[tuple[bytes, str]] = []

    def describe(self, image: bytes, mime_type: str = "image/jpeg") -> str:
        self.calls.append((image, mime_type))
        return self.description


class RecordingClassifier(DummyClassifier):
    """Классификатор, запоминающий входные тексты."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def predict(self, text: str) -> ModelPrediction:
        self.seen.append(text)
        return super().predict(text)


def test_classify_text_returns_label() -> None:
    """Обычный текст проходит гейт и получает метку."""
    service = ClassifyService(
        DummyClassifier(), gate=DummyGate(blocked=False), detector=lambda _: "ru"
    )
    result = service.classify_text("Учёные нашли воду на Марсе")
    assert result["status"] == "classified"
    assert result["class_name"] == "fake"
    assert result["label"] == 1
    assert result["score"] == pytest.approx(1.5)
    assert result["language"] == "ru"
    assert result["translated"] is False


def test_blocked_text_has_no_label() -> None:
    """Заблокированная тема не доходит до классификатора."""
    service = ClassifyService(
        DummyClassifier(), gate=DummyGate(blocked=True), detector=lambda _: "ru"
    )
    result = service.classify_text("Путин подписал закон")
    assert result["status"] == "blocked"
    assert "label" not in result
    assert result["reason"]


def test_english_text_is_translated() -> None:
    """Английский текст переводится до гейта и классификатора."""
    classifier = RecordingClassifier()
    translator = DummyTranslator("Учёные доказали, что кофе лечит всё")
    service = ClassifyService(
        classifier, translator=translator, detector=lambda _: "en"
    )
    result = service.classify_text("Scientists proved that coffee cures everything")
    assert result["language"] == "en"
    assert result["translated"] is True
    assert result["text"] == "Учёные доказали, что кофе лечит всё"
    assert result["original_text"] == "Scientists proved that coffee cures everything"
    assert classifier.seen == ["Учёные доказали, что кофе лечит всё"]
    assert translator.calls == ["Scientists proved that coffee cures everything"]


def test_unsupported_language_rejected() -> None:
    """Неподдерживаемый язык не доходит до классификатора."""
    classifier = RecordingClassifier()
    service = ClassifyService(classifier, detector=lambda _: "de")
    result = service.classify_text("Wissenschaftler haben alles bewiesen")
    assert result["status"] == "unsupported_language"
    assert "label" not in result
    assert classifier.seen == []


def test_english_without_translator() -> None:
    """Без переводчика английский текст не классифицируется."""
    service = ClassifyService(DummyClassifier(), detector=lambda _: "en")
    result = service.classify_text("Hello world")
    assert result["status"] == "translation_unavailable"


def test_russian_text_not_translated() -> None:
    """Русский текст не проходит через переводчик."""
    translator = DummyTranslator("не должен использоваться")
    service = ClassifyService(
        DummyClassifier(), translator=translator, detector=lambda _: "ru"
    )
    result = service.classify_text("Центральный банк сохранил ставку")
    assert result["status"] == "classified"
    assert result["translated"] is False
    assert translator.calls == []


def test_empty_text_rejected() -> None:
    """Пустой текст — ошибка валидации."""
    service = ClassifyService(DummyClassifier(), detector=lambda _: "ru")
    with pytest.raises(ValueError, match="Пустой"):
        service.classify_text("   ")


def test_empty_transcript() -> None:
    """Если ASR ничего не распознал, классификации нет."""
    service = ClassifyService(
        DummyClassifier(), transcriber=DummyTranscriber(""), detector=lambda _: "ru"
    )
    result = service.classify_audio(b"audio")
    assert result["status"] == "empty_transcript"


def test_audio_returns_transcript() -> None:
    """Аудио распознаётся и классифицируется."""
    service = ClassifyService(
        DummyClassifier(),
        transcriber=DummyTranscriber("Инопланетяне прилетели"),
        detector=lambda _: "ru",
    )
    result = service.classify_audio(b"audio")
    assert result["transcript"] == "Инопланетяне прилетели"
    assert result["status"] == "classified"


def test_audio_requires_asr() -> None:
    """Без ASR аудио обработать нельзя."""
    service = ClassifyService(DummyClassifier(), detector=lambda _: "ru")
    with pytest.raises(RuntimeError, match="ASR"):
        service.classify_audio(b"audio")


def test_image_described_and_classified() -> None:
    """Описание изображения проходит через классификатор."""
    classifier = RecordingClassifier()
    describer = DummyDescriber("На фото инопланетянин требует гражданство")
    service = ClassifyService(classifier, describer=describer, detector=lambda _: "ru")
    result = service.classify_image(b"image", "image/jpeg")
    assert result["status"] == "classified"
    assert result["image_description"] == "На фото инопланетянин требует гражданство"
    assert classifier.seen == ["На фото инопланетянин требует гражданство"]
    assert describer.calls == [(b"image", "image/jpeg")]


def test_image_without_describer() -> None:
    """Без vision-клиента картинка не обрабатывается."""
    service = ClassifyService(DummyClassifier(), detector=lambda _: "ru")
    result = service.classify_image(b"image")
    assert result["status"] == "vision_unavailable"


def test_image_describer_error() -> None:
    """Ошибка vision-провайдера возвращается как статус."""

    class BrokenDescriber:
        def describe(self, image: bytes, mime_type: str = "image/jpeg") -> str:
            raise RuntimeError("provider down")

    service = ClassifyService(
        DummyClassifier(), describer=BrokenDescriber(), detector=lambda _: "ru"
    )
    result = service.classify_image(b"image")
    assert result["status"] == "vision_error"
    assert "provider down" in str(result["reason"])


def test_image_uses_separate_classifier() -> None:
    """Для описаний картинок можно задать отдельный классификатор."""

    class ImageClassifier:
        name = "image-svc"

        def predict(self, text: str) -> ModelPrediction:
            return ModelPrediction(
                label=0, score=-1.0, confidence=0.2, threshold=0.5, model=self.name
            )

    service = ClassifyService(
        DummyClassifier(),
        describer=DummyDescriber("На фото летающая тарелка"),
        detector=lambda _: "ru",
        image_classifier=ImageClassifier(),
    )
    result = service.classify_image(b"image")
    assert result["class_name"] == "real"
    assert result["model"] == "image-svc"
    assert result["prob_fake"] == pytest.approx(0.2)
    assert result["confidence"] == pytest.approx(0.8)

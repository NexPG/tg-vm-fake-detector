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


def test_classify_text_returns_label() -> None:
    """Обычный текст проходит гейт и получает метку."""
    service = ClassifyService(DummyClassifier(), gate=DummyGate(blocked=False))
    result = service.classify_text("Учёные нашли воду на Марсе")
    assert result["status"] == "classified"
    assert result["class_name"] == "fake"
    assert result["label"] == 1
    assert result["score"] == pytest.approx(1.5)


def test_blocked_text_has_no_label() -> None:
    """Заблокированная тема не доходит до классификатора."""
    service = ClassifyService(DummyClassifier(), gate=DummyGate(blocked=True))
    result = service.classify_text("Путин подписал закон")
    assert result["status"] == "blocked"
    assert "label" not in result
    assert result["reason"]


def test_empty_text_rejected() -> None:
    """Пустой текст — ошибка валидации."""
    service = ClassifyService(DummyClassifier())
    with pytest.raises(ValueError, match="Пустой"):
        service.classify_text("   ")


def test_empty_transcript() -> None:
    """Если ASR ничего не распознал, классификации нет."""
    service = ClassifyService(DummyClassifier(), transcriber=DummyTranscriber(""))
    result = service.classify_audio(b"audio")
    assert result["status"] == "empty_transcript"


def test_audio_returns_transcript() -> None:
    """Аудио распознаётся и классифицируется."""
    service = ClassifyService(
        DummyClassifier(), transcriber=DummyTranscriber("Инопланетяне прилетели")
    )
    result = service.classify_audio(b"audio")
    assert result["transcript"] == "Инопланетяне прилетели"
    assert result["status"] == "classified"


def test_audio_requires_asr() -> None:
    """Без ASR аудио обработать нельзя."""
    service = ClassifyService(DummyClassifier())
    with pytest.raises(RuntimeError, match="ASR"):
        service.classify_audio(b"audio")

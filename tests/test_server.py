"""Тесты HTTP-сервера с заглушками вместо моделей."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from fake_detector.gate import GateResult
from fake_detector.server.app import create_app
from fake_detector.service import ClassifyService, ModelPrediction


class DummyClassifier:
    """Классификатор-заглушка."""

    name = "dummy"

    def predict(self, text: str) -> ModelPrediction:
        return ModelPrediction(
            label=1, score=1.5, confidence=0.82, threshold=0.5, model=self.name
        )


class DummyGate:
    """Гейт-заглушка."""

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
        )


class DummyTranscriber:
    """ASR-заглушка."""

    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(self, source: bytes) -> str:
        return self.text


class DummyDescriber:
    """Vision-заглушка."""

    def describe(self, image: bytes, mime_type: str = "image/jpeg") -> str:
        return "На фото инопланетянин"


def test_health() -> None:
    """Health сообщает состав сервиса."""
    app = create_app(
        ClassifyService(
            DummyClassifier(),
            gate=DummyGate(False),
            transcriber=DummyTranscriber("x"),
            detector=lambda _: "ru",
        )
    )
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model"] == "dummy"
    assert response.json()["asr"] is True


def test_classify_text() -> None:
    """Текст классифицируется через HTTP."""
    app = create_app(ClassifyService(DummyClassifier(), detector=lambda _: "ru"))
    with TestClient(app) as client:
        response = client.post("/classify", data={"text": "Новость"})
    assert response.status_code == 200
    assert response.json()["class_name"] == "fake"


def test_classify_blocked() -> None:
    """Гейт блокирует политическую тему."""
    app = create_app(
        ClassifyService(
            DummyClassifier(), gate=DummyGate(True), detector=lambda _: "ru"
        )
    )
    with TestClient(app) as client:
        response = client.post("/classify", data={"text": "Выборы"})
    assert response.status_code == 200
    assert response.json()["status"] == "blocked"


def test_classify_audio() -> None:
    """Аудио принимается как multipart и распознаётся."""
    app = create_app(
        ClassifyService(
            DummyClassifier(),
            transcriber=DummyTranscriber("текст"),
            detector=lambda _: "ru",
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/classify", files={"file": ("voice.ogg", b"123", "audio/ogg")}
        )
    assert response.status_code == 200
    assert response.json()["transcript"] == "текст"


def test_classify_requires_input() -> None:
    """Без text и file — 422."""
    app = create_app(ClassifyService(DummyClassifier(), detector=lambda _: "ru"))
    with TestClient(app) as client:
        response = client.post("/classify")
    assert response.status_code == 422


def test_classify_image() -> None:
    """Изображение описывается и классифицируется."""
    app = create_app(
        ClassifyService(
            DummyClassifier(),
            describer=DummyDescriber(),
            detector=lambda _: "ru",
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/classify", files={"file": ("photo.jpg", b"123", "image/jpeg")}
        )
    assert response.status_code == 200
    assert response.json()["image_description"] == "На фото инопланетянин"

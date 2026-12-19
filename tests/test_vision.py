"""Тесты клиента OpenCode vision."""

from __future__ import annotations

import httpx
import pytest

from fake_detector.vision import OpenCodeVisionDescriber


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Без ключа клиент не создаётся."""
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENCODE_API_KEY"):
        OpenCodeVisionDescriber()


class FakeResponse:
    """Ответ httpx с готовым JSON."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class FakeClient:
    """Подменяет httpx.Client в тестах."""

    last_payload: dict | None = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def post(self, url: str, json: dict, headers: dict) -> FakeResponse:
        FakeClient.last_payload = json
        return FakeResponse(
            {"choices": [{"message": {"content": "На фото изображён инопланетянин."}}]}
        )


def test_describe_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Описание извлекается из ответа chat/completions."""
    monkeypatch.setattr(httpx, "Client", FakeClient)
    describer = OpenCodeVisionDescriber(api_key="test", model="test-model")
    text = describer.describe(b"fake-image", "image/jpeg")
    assert text == "На фото изображён инопланетянин."
    assert FakeClient.last_payload is not None
    assert FakeClient.last_payload["model"] == "test-model"
    prompt = FakeClient.last_payload["messages"][0]["content"][0]["text"]
    assert "Опиши" in prompt


def test_prompt_has_safety_rules() -> None:
    """Промпт запрещает 18+ и мат."""
    from fake_detector.vision import DEFAULT_PROMPT

    assert "18+" in DEFAULT_PROMPT
    assert "мат" in DEFAULT_PROMPT
    assert "новостного заголовка" in DEFAULT_PROMPT
    assert "6–14 слов" in DEFAULT_PROMPT

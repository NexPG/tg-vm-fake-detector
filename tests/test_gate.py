"""Тесты гейта чувствительных тем."""

from __future__ import annotations

import pytest

from fake_detector.gate import GateResult, SensitiveTopicGate


def test_gate_result_to_dict() -> None:
    """Результат сериализуется в JSON-совместимый словарь."""
    result = GateResult(
        blocked=True,
        politics=0.9123456,
        religion=0.1,
        reason="Политические и религиозные темы не обсуждаем.",
        top_topics=(("politics", 0.9),),
    )
    payload = result.to_dict()
    assert payload["blocked"] is True
    assert payload["politics"] == pytest.approx(0.912346)
    assert payload["top_topics"][0]["topic"] == "politics"


def test_topic_scores_sum_classes() -> None:
    """Вероятность темы — сумма вероятностей классов с этой темой."""
    torch = pytest.importorskip("torch")
    gate = object.__new__(SensitiveTopicGate)
    gate.blocked_topics = ("politics", "religion")
    gate._index_tensors = {
        "politics": torch.tensor([0, 2]),
        "religion": torch.tensor([1]),
    }
    probabilities = torch.tensor([[0.5, 0.2, 0.3]])
    scores = gate._topic_scores(probabilities)
    assert scores[0, 0] == pytest.approx(0.8)
    assert scores[0, 1] == pytest.approx(0.2)

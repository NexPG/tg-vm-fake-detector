"""Гейт чувствительных тем: политика и религия.

Используется готовая русскоязычная модель
``apanc/russian-sensitive-topics`` (RuBERT, 393 класса-комбинации 18 тем).
Модель предсказывает одну комбинацию тем; вероятность темы считается как
сумма вероятностей всех классов, где эта тема встречается.

Гейт стоит только в продакшене (сервер/бот) и не участвует в обучении
классификатора.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fake_detector.config import (
    GATE_BLOCKED_TOPICS,
    GATE_MAPPING_PATH,
    GATE_MODEL,
    GATE_THRESHOLD,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GateResult:
    """Результат проверки текста на чувствительные темы.

    Attributes:
        blocked: Нужно ли отклонить запрос.
        politics: Вероятность темы «политика».
        religion: Вероятность темы «религия».
        reason: Человекочитаемая причина блокировки (``None``, если пропущено).
        top_topics: Самые вероятные темы с вероятностями.
    """

    blocked: bool
    politics: float
    religion: float
    reason: str | None
    top_topics: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Возвращает результат как словарь для JSON-ответа."""
        return {
            "blocked": self.blocked,
            "politics": round(self.politics, 6),
            "religion": round(self.religion, 6),
            "reason": self.reason,
            "top_topics": [
                {"topic": topic, "score": round(score, 6)}
                for topic, score in self.top_topics
            ],
        }


class SensitiveTopicGate:
    """Проверяет текст на политику и религию готовой моделью RuBERT."""

    def __init__(
        self,
        model_name: str = GATE_MODEL,
        *,
        threshold: float = GATE_THRESHOLD,
        blocked_topics: tuple[str, ...] = GATE_BLOCKED_TOPICS,
        mapping_path: str | Path = GATE_MAPPING_PATH,
        device: str | None = None,
        max_length: int = 128,
    ) -> None:
        """Загружает модель и карту тем.

        Args:
            model_name: Чекпоинт Hugging Face.
            threshold: Порог вероятности темы для блокировки.
            blocked_topics: Какие темы блокировать.
            mapping_path: JSON ``id -> "topic1,topic2"``.
            device: ``cpu``/``cuda``; по умолчанию CPU — так гейт не отнимает
                память у классификатора.
            max_length: Максимальная длина текста в токенах.
        """
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.threshold = float(threshold)
        self.blocked_topics = tuple(blocked_topics)
        self.max_length = max_length
        self.device = torch.device(
            device or os.getenv("FAKE_DETECTOR_GATE_DEVICE", "cpu")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, attn_implementation="eager"
        )
        self.model.to(self.device)
        self.model.eval()

        mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
        self.id2topic: dict[int, str] = {
            int(key): value for key, value in mapping.items()
        }
        self._indexes: dict[str, list[int]] = {
            topic: [
                index
                for index, value in self.id2topic.items()
                if topic in {item.strip() for item in value.split(",")}
            ]
            for topic in self.blocked_topics
        }
        self._index_tensors = {
            topic: torch.tensor(indexes, dtype=torch.long, device=self.device)
            for topic, indexes in self._indexes.items()
        }
        logger.info(
            "Гейт загружен: %s, блокируем %s, порог %.2f",
            model_name,
            self.blocked_topics,
            self.threshold,
        )

    # ── Внутреннее ──────────────────────────────────────────────────────────
    def _class_probabilities(self, texts: list[str]) -> Any:
        """Считает вероятности 393 классов тем."""
        import torch

        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = self.model(**encoded).logits
            return torch.softmax(logits.float(), dim=-1)

    def _topic_scores(self, class_probabilities: Any) -> np.ndarray:
        """Суммирует вероятности классов в вероятности тем."""
        columns = [
            class_probabilities[:, indexes].sum(dim=1).cpu().numpy()
            for indexes in self._index_tensors.values()
        ]
        return np.stack(columns, axis=1)

    # ── Публичный API ───────────────────────────────────────────────────────
    def check_batch(self, texts: list[str]) -> list[GateResult]:
        """Проверяет пачку текстов.

        Args:
            texts: Список текстов.

        Returns:
            Список :class:`GateResult` в том же порядке.
        """
        if not texts:
            return []
        import torch

        class_probabilities = self._class_probabilities(texts)
        topic_scores = self._topic_scores(class_probabilities)
        top = torch.topk(class_probabilities, k=3, dim=1)

        results: list[GateResult] = []
        for row_index, row in enumerate(topic_scores):
            scores = {
                topic: float(value)
                for topic, value in zip(self.blocked_topics, row, strict=True)
            }
            blocked_topic = next(
                (topic for topic, value in scores.items() if value >= self.threshold),
                None,
            )
            top_topics = tuple(
                (
                    self.id2topic[int(index)],
                    float(value),
                )
                for value, index in zip(
                    top.values[row_index], top.indices[row_index], strict=True
                )
            )
            results.append(
                GateResult(
                    blocked=blocked_topic is not None,
                    politics=scores.get("politics", 0.0),
                    religion=scores.get("religion", 0.0),
                    reason=(
                        "Политические и религиозные темы не обсуждаем."
                        if blocked_topic
                        else None
                    ),
                    top_topics=top_topics,
                )
            )
        return results

    def check(self, text: str) -> GateResult:
        """Проверяет один текст.

        Args:
            text: Текст сообщения.

        Returns:
            :class:`GateResult`.
        """
        return self.check_batch([text])[0]

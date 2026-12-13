"""Трансформер с классификационной головой: дообучение RuBERT.

Модуль специально сделан простым: обычный PyTorch-цикл без ``Trainer``.
Так проще контролировать поведение на ROCm (AMD Radeon), где некоторые
операции и оптимизации падают или ведут себя нестабильно.

Все веса ``DeepPavlov/rubert-base-cased`` дообучаются; заморозки слоёв нет.
Внимание включается в режиме ``eager``: на ROCm это надёжнее, чем SDPA.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fake_detector.config import SEED

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "DeepPavlov/rubert-base-cased"


@dataclass(slots=True)
class TransformerConfig:
    """Параметры дообучения трансформера.

    Attributes:
        model_name: Чекпоинт на Hugging Face.
        max_length: Максимальное число токенов (тексты короткие).
        batch_size: Размер батча.
        epochs: Максимальное число эпох (дальше работает early stopping).
        learning_rate: Скорость обучения AdamW.
        weight_decay: L2-регуляризация.
        warmup_ratio: Доля шагов на разогрев learning rate.
        patience: Сколько эпох ждать улучшения macro-F1 на валидации.
        seed: Seed для воспроизводимости.
        device: ``cuda``/``cpu``; по умолчанию выбирается автоматически.
        label_smoothing: Сглаживание меток (регуляризация при шумных метках).
        rdrop_weight: Вес симметричной KL-регуляризации R-Drop (0 — выключено).
        attn_implementation: Реализация внимания (``eager``/``sdpa``).
    """

    model_name: str = DEFAULT_MODEL
    max_length: int = 64
    batch_size: int = 32
    epochs: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    patience: int = 1
    seed: int = SEED
    device: str | None = None
    label_smoothing: float = 0.0
    rdrop_weight: float = 0.0
    attn_implementation: str = "eager"


def resolve_device(device: str | None = None) -> torch.device:
    """Выбирает устройство: явное, GPU при наличии или CPU.

    Args:
        device: Строка ``cuda``/``cpu`` или ``None`` для автовыбора.

    Returns:
        Объект ``torch.device``.
    """
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_everything(seed: int) -> None:
    """Фиксирует seed для Python, NumPy и PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tokenize(
    tokenizer: Any, texts: list[str], max_length: int
) -> dict[str, torch.Tensor]:
    """Токенизирует тексты в тензоры фиксированной длины.

    Args:
        tokenizer: Токенизатор Hugging Face.
        texts: Список текстов.
        max_length: Длина последовательности.

    Returns:
        Словарь с ``input_ids`` и ``attention_mask``.
    """
    encoded = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return {key: value.long() for key, value in encoded.items()}


def _macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Считает macro-F1 без зависимости от sklearn-отчёта."""
    from sklearn.metrics import f1_score

    return float(f1_score(labels, predictions, average="macro", zero_division=0))


class TransformerTextModel:
    """Обёртка над ``AutoModelForSequenceClassification``.

    Умеет обучаться с early stopping по macro-F1 на валидации, выдавать
    вероятность класса «фейк» и сохраняться на диск.
    """

    def __init__(self, config: TransformerConfig | None = None) -> None:
        """Загружает токенизатор и модель.

        Args:
            config: Параметры; по умолчанию — :class:`TransformerConfig`.
        """
        self.config = config or TransformerConfig()
        _seed_everything(self.config.seed)
        self.device = resolve_device(self.config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.config.model_name,
            num_labels=2,
            attn_implementation=self.config.attn_implementation,
        )
        self.model.to(self.device)
        self.threshold: float = 0.5
        self.best_epoch: int = 0
        self.history: list[dict[str, float]] = []

    # ── Обучение ────────────────────────────────────────────────────────────
    def fit(
        self,
        texts: list[str],
        labels: np.ndarray,
        *,
        val_texts: list[str] | None = None,
        val_labels: np.ndarray | None = None,
        class_weight: bool = True,
    ) -> list[dict[str, float]]:
        """Дообучает модель и возвращает историю эпох.

        Args:
            texts: Обучающие тексты.
            labels: Метки 0/1.
            val_texts: Тексты валидации для early stopping.
            val_labels: Метки валидации.
            class_weight: Компенсировать ли дисбаланс классов в функции потерь.

        Returns:
            Список словарей с метриками по эпохам.
        """
        encoded = _tokenize(self.tokenizer, texts, self.config.max_length)
        train_dataset = TensorDataset(
            encoded["input_ids"],
            encoded["attention_mask"],
            torch.tensor(labels, dtype=torch.long),
        )
        generator = torch.Generator().manual_seed(self.config.seed)
        loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )

        weights = None
        if class_weight:
            counts = np.bincount(labels, minlength=2).astype(float)
            frequencies = counts / counts.sum()
            weights = torch.tensor(
                len(labels) / (2 * np.maximum(counts, 1)), dtype=torch.float
            ).to(self.device)
            logger.info(
                "Веса классов: %s (доли %s)",
                weights.detach().cpu().numpy().round(3).tolist(),
                frequencies.round(3).tolist(),
            )
        criterion = nn.CrossEntropyLoss(
            weight=weights, label_smoothing=self.config.label_smoothing
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            foreach=False,
        )
        total_steps = max(1, len(loader) * self.config.epochs)
        warmup_steps = int(total_steps * self.config.warmup_ratio)

        def schedule(step: int) -> float:
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 1.0 - progress)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

        best_state: dict[str, torch.Tensor] | None = None
        best_score = -1.0
        stale_epochs = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            running_loss = 0.0
            for input_ids, attention_mask, batch_labels in loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                batch_labels = batch_labels.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits
                loss = criterion(logits, batch_labels)
                if self.config.rdrop_weight > 0:
                    logits_second = self.model(
                        input_ids=input_ids, attention_mask=attention_mask
                    ).logits
                    loss = 0.5 * (loss + criterion(logits_second, batch_labels))
                    log_first = functional.log_softmax(logits, dim=-1)
                    log_second = functional.log_softmax(logits_second, dim=-1)
                    kl = 0.5 * (
                        functional.kl_div(
                            log_first, log_second.exp(), reduction="batchmean"
                        )
                        + functional.kl_div(
                            log_second, log_first.exp(), reduction="batchmean"
                        )
                    )
                    loss = loss + self.config.rdrop_weight * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.detach())

            metrics: dict[str, float] = {
                "epoch": float(epoch),
                "train_loss": running_loss / max(1, len(loader)),
                "learning_rate": float(scheduler.get_last_lr()[0]),
            }

            if val_texts is not None and val_labels is not None:
                probabilities = self.scores(val_texts)
                predictions = (probabilities >= 0.5).astype(int)
                accuracy = float((predictions == val_labels).mean())
                macro_f1 = _macro_f1(val_labels, predictions)
                metrics.update({"val_accuracy": accuracy, "val_macro_f1": macro_f1})
                logger.info(
                    "Эпоха %d: loss %.4f, val accuracy %.4f, val macro-F1 %.4f",
                    epoch,
                    metrics["train_loss"],
                    accuracy,
                    macro_f1,
                )
                score = macro_f1
                if score > best_score:
                    best_score = score
                    stale_epochs = 0
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.model.state_dict().items()
                    }
                else:
                    stale_epochs += 1
            else:
                logger.info("Эпоха %d: loss %.4f", epoch, metrics["train_loss"])

            history.append(metrics)
            if val_texts is not None and stale_epochs >= self.config.patience:
                logger.info("Early stopping на эпохе %d", epoch)
                break

        self.history = history
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)
            self.best_epoch = (
                int(
                    max(
                        range(len(history)),
                        key=lambda index: history[index].get("val_macro_f1", -1.0),
                    )
                )
                + 1
            )
        return history

    # ── Инференс ────────────────────────────────────────────────────────────
    @torch.no_grad()
    def scores(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        """Возвращает вероятность класса «фейк» для каждого текста.

        Args:
            texts: Список текстов.
            batch_size: Размер батча при инференсе.

        Returns:
            Вектор вероятностей в диапазоне [0, 1].
        """
        self.model.eval()
        batch_size = batch_size or self.config.batch_size
        result: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = _tokenize(self.tokenizer, batch, self.config.max_length)
            logits = self.model(
                input_ids=encoded["input_ids"].to(self.device),
                attention_mask=encoded["attention_mask"].to(self.device),
            ).logits
            probabilities = torch.softmax(logits.float(), dim=-1)[:, 1]
            result.append(probabilities.detach().cpu().numpy())
        return np.concatenate(result) if result else np.array([])

    def choose_threshold(
        self, texts: list[str], labels: np.ndarray
    ) -> tuple[float, float]:
        """Подбирает порог по accuracy на валидации.

        Args:
            texts: Тексты валидации.
            labels: Метки валидации.

        Returns:
            Кортеж ``(порог, accuracy)``.
        """
        probabilities = self.scores(texts)
        best_threshold = 0.5
        best_accuracy = -1.0
        for threshold in np.linspace(0.05, 0.95, 91):
            predictions = (probabilities >= threshold).astype(int)
            accuracy = float((predictions == labels).mean())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = float(threshold)
        self.threshold = best_threshold
        return best_threshold, best_accuracy

    # ── Сохранение ──────────────────────────────────────────────────────────
    def save(self, directory: str | Path) -> Path:
        """Сохраняет модель, токенизатор и порог в каталог.

        Args:
            directory: Каталог назначения.

        Returns:
            Путь к каталогу.
        """
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(target)
        self.tokenizer.save_pretrained(target)
        (target / "threshold.json").write_text(
            json.dumps(
                {"threshold": self.threshold, "config": asdict(self.config)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, directory: str | Path) -> TransformerTextModel:
        """Загружает модель из каталога, сохранённого :meth:`save`.

        Args:
            directory: Каталог с моделью.

        Returns:
            Готовый :class:`TransformerTextModel`.
        """
        source = Path(directory)
        payload = json.loads((source / "threshold.json").read_text(encoding="utf-8"))
        config = TransformerConfig(**payload["config"])
        instance = cls(config)
        instance.model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=2, attn_implementation="eager"
        ).to(instance.device)
        instance.tokenizer = AutoTokenizer.from_pretrained(source)
        instance.threshold = float(payload["threshold"])
        return instance

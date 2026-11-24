"""Компактные нейросетевые классификаторы текста: CNN и GRU.

Модели нужны для сравнения с линейными классификаторами и для ансамбля,
который требует ТЗ. Код вынесен из ноутбуков в модуль, чтобы
``trainer.ipynb`` и ``final_model.ipynb`` обучали **один и тот же** текст
архитектуры, а не две копии, которые со временем разойдутся.

Модуль не импортируется из :mod:`fake_detector.models` автоматически:
PyTorch подключён как необязательная зависимость
(``poetry install --with dataset``), и обычный инференс без него работать
не обязан.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Специальные индексы словаря: padding и неизвестное слово.
PAD_ID = 0
UNK_ID = 1

#: Допустимые архитектуры.
NeuralKind = Literal["cnn", "rnn"]

_DEFAULT_MAX_WORDS = 40_000
_DEFAULT_MAX_LEN = 64
_DEFAULT_EPOCHS = 8
_DEFAULT_BATCH_SIZE = 256
_DEFAULT_PATIENCE = 2
_DEFAULT_LEARNING_RATE = 1e-3
_DEFAULT_EMBEDDING_DIM = 64
_DEFAULT_HIDDEN_SIZE = 64
_DEFAULT_DROPOUT = 0.3


def resolve_device(device: str | None = None) -> torch.device:
    """Выбирает устройство вычислений.

    Args:
        device: Явное имя устройства (``"cpu"``, ``"cuda"``); ``None`` —
            автоматически.

    Returns:
        Объект :class:`torch.device`.
    """
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_accelerator(kind: NeuralKind | None = None) -> None:
    """Настраивает бэкенд под конкретную машину и архитектуру.

    На ROCm 7.2 для gfx1201 (Radeon RX 9070) MIOpen не может собрать ядро
    для рекуррентных слоёв: HIPRTC не находит ``type_traits``, и обучение
    GRU падает с ``miopenStatusUnknownError``. Свёрточные слои на MIOpen,
    наоборот, работают и заметно быстрее, поэтому MIOpen отключается
    **только для RNN**. На CPU и CUDA функция ничего не делает.

    Args:
        kind: Архитектура (``"cnn"`` или ``"rnn"``); ``None`` трактуется
            консервативно, как RNN.
    """
    if torch.version.hip is None:
        return
    torch.backends.cudnn.enabled = kind == "cnn"


def build_vocab(
    texts: Sequence[str], max_words: int = _DEFAULT_MAX_WORDS
) -> dict[str, int]:
    """Строит словарь по частоте слов обучающей выборки.

    Args:
        texts: Очищенные тексты обучающей выборки.
        max_words: Максимальный размер словаря, включая служебные токены.

    Returns:
        Отображение ``слово -> индекс``; индекс 0 — padding, 1 — unknown.
    """
    counts: dict[str, int] = {}
    for text in texts:
        for word in str(text).split():
            counts[word] = counts.get(word, 0) + 1

    vocab: dict[str, int] = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    for word, _ in ordered[: max(0, max_words - len(vocab))]:
        vocab[word] = len(vocab)
    return vocab


def encode_texts(
    texts: Sequence[str],
    vocab: dict[str, int],
    max_len: int = _DEFAULT_MAX_LEN,
) -> np.ndarray:
    """Кодирует тексты в матрицу индексов фиксированной длины.

    Args:
        texts: Очищенные тексты.
        vocab: Словарь из :func:`build_vocab`.
        max_len: Максимальное число токенов; более длинные тексты обрезаются.

    Returns:
        Матрица ``int64`` формы ``(len(texts), max_len)``.
    """
    encoded = np.zeros((len(texts), max_len), dtype=np.int64)
    for row, text in enumerate(texts):
        token_ids = [vocab.get(word, UNK_ID) for word in str(text).split()][:max_len]
        if token_ids:
            encoded[row, : len(token_ids)] = token_ids
    return encoded


class TextCNN(nn.Module):
    """Свёрточная сеть по эмбеддингам слов (Kim, 2014, упрощённая)."""

    def __init__(
        self,
        vocab_size: int,
        *,
        embedding_dim: int = _DEFAULT_EMBEDDING_DIM,
        num_filters: int = _DEFAULT_EMBEDDING_DIM,
        kernel_sizes: tuple[int, ...] = (2, 3, 4),
        dropout: float = _DEFAULT_DROPOUT,
    ) -> None:
        """Инициализирует слои сети.

        Args:
            vocab_size: Размер словаря.
            embedding_dim: Размерность эмбеддинга.
            num_filters: Число фильтров на каждое ядро.
            kernel_sizes: Размеры ядер свёрток.
            dropout: Доля dropout перед выходным слоем.
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, num_filters, kernel) for kernel in kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Считает логит класса «фейк».

        Args:
            inputs: Матрица индексов ``(batch, max_len)``.

        Returns:
            Вектор логитов формы ``(batch,)``.
        """
        hidden = self.embedding(inputs).transpose(1, 2)
        pooled = [torch.relu(conv(hidden)).amax(dim=2) for conv in self.convolutions]
        return self.head(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)


class TextRNN(nn.Module):
    """Двунаправленный GRU с max-pooling по времени."""

    def __init__(
        self,
        vocab_size: int,
        *,
        embedding_dim: int = _DEFAULT_EMBEDDING_DIM,
        hidden_size: int = _DEFAULT_HIDDEN_SIZE,
        dropout: float = _DEFAULT_DROPOUT,
    ) -> None:
        """Инициализирует слои сети.

        Args:
            vocab_size: Размер словаря.
            embedding_dim: Размерность эмбеддинга.
            hidden_size: Размер скрытого состояния GRU (в каждую сторону).
            dropout: Доля dropout перед выходным слоем.
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(
            embedding_dim, hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size * 2, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Считает логит класса «фейк».

        Args:
            inputs: Матрица индексов ``(batch, max_len)``.

        Returns:
            Вектор логитов формы ``(batch,)``.
        """
        hidden, _ = self.gru(self.embedding(inputs))
        mask = (inputs != PAD_ID).unsqueeze(-1)
        hidden = hidden.masked_fill(~mask, -1e9)
        pooled = hidden.amax(dim=1)
        return self.head(self.dropout(pooled)).squeeze(1)


@dataclass(slots=True)
class NeuralTextModel:
    """Обученная нейросеть вместе со словарём и историей обучения."""

    kind: NeuralKind
    net: nn.Module
    vocab: dict[str, int]
    max_len: int
    best_epoch: int
    device: torch.device
    history: list[dict[str, float]] = field(default_factory=list)

    def scores(self, texts: Sequence[str], *, batch_size: int = 512) -> np.ndarray:
        """Возвращает вероятность класса «фейк» для текстов.

        Args:
            texts: Очищенные тексты.
            batch_size: Размер батча при инференсе.

        Returns:
            Массив вероятностей формы ``(len(texts),)``.
        """
        configure_accelerator(self.kind)
        encoded = encode_texts(texts, self.vocab, self.max_len)
        dataset = TensorDataset(torch.from_numpy(encoded))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        self.net.eval()
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for (batch,) in loader:
                logits = self.net(batch.to(self.device))
                chunks.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(chunks) if chunks else np.array([], dtype=float)


def _seed_everything(seed: int) -> None:
    """Фиксирует генераторы случайных чисел NumPy и PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_net(kind: NeuralKind, vocab_size: int) -> nn.Module:
    """Создаёт необученную сеть нужной архитектуры."""
    if kind == "cnn":
        return TextCNN(vocab_size)
    if kind == "rnn":
        return TextRNN(vocab_size)
    raise ValueError(f"Неизвестная архитектура {kind!r}; доступны: 'cnn', 'rnn'")


def _iter_batches(
    encoded: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Собирает загрузчик батчей для обучения или оценки."""
    dataset = TensorDataset(
        torch.from_numpy(encoded),
        torch.from_numpy(labels.astype(np.float32)),
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def _evaluate_logits(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает логиты и истинные метки для всего загрузчика."""
    net.eval()
    logits: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.inference_mode():
        for batch, labels in loader:
            logits.append(net(batch.to(device)).cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(logits), np.concatenate(targets)


def fit_text_model(
    kind: NeuralKind,
    train_texts: Sequence[str],
    y_train: Sequence[int] | np.ndarray,
    *,
    val_texts: Sequence[str] | None = None,
    y_val: Sequence[int] | np.ndarray | None = None,
    seed: int = 42,
    epochs: int = _DEFAULT_EPOCHS,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    max_len: int = _DEFAULT_MAX_LEN,
    max_words: int = _DEFAULT_MAX_WORDS,
    patience: int = _DEFAULT_PATIENCE,
    learning_rate: float = _DEFAULT_LEARNING_RATE,
    device: str | None = None,
) -> NeuralTextModel:
    """Обучает CNN или GRU на очищенных текстах.

    Если передана валидационная выборка, включается early stopping по ROC-AUC
    и восстанавливается лучшая эпоха. Если выборки нет, сеть учится ровно
    ``epochs`` эпох — так финальная модель дообучается на всём train без
    «подглядывания» в тест.

    Args:
        kind: Архитектура: ``"cnn"`` или ``"rnn"``.
        train_texts: Очищенные тексты обучающей части.
        y_train: Метки обучающей части (0/1).
        val_texts: Тексты для early stopping; необязательно.
        y_val: Метки для early stopping; необязательно.
        seed: Seed для воспроизводимости.
        epochs: Максимальное число эпох.
        batch_size: Размер батча.
        max_len: Длина последовательности после обрезки.
        max_words: Ограничение словаря.
        patience: Сколько эпох ждать улучшения ROC-AUC.
        learning_rate: Скорость обучения Adam.
        device: Устройство; ``None`` — автоматически.

    Returns:
        Обученная :class:`NeuralTextModel`.
    """
    if (val_texts is None) != (y_val is None):
        raise ValueError("val_texts и y_val нужно передавать вместе")
    if epochs < 1:
        raise ValueError("epochs должен быть положительным")

    _seed_everything(seed)
    configure_accelerator(kind)
    target_device = resolve_device(device)

    vocab = build_vocab(train_texts, max_words=max_words)
    train_encoded = encode_texts(train_texts, vocab, max_len)
    train_loader = _iter_batches(
        train_encoded,
        np.asarray(y_train),
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    net = _make_net(kind, len(vocab)).to(target_device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    val_loader = None
    if val_texts is not None:
        val_encoded = encode_texts(val_texts, vocab, max_len)
        val_loader = _iter_batches(
            val_encoded,
            np.asarray(y_val),
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
        )

    history: list[dict[str, float]] = []
    best_auc = -np.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        net.train()
        running_loss = 0.0
        seen = 0
        for batch, labels in train_loader:
            batch = batch.to(target_device)
            labels = labels.to(target_device)
            optimizer.zero_grad()
            loss = loss_fn(net(batch), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)

        row = {"epoch": float(epoch), "loss": running_loss / max(seen, 1)}
        if val_loader is not None:
            from sklearn.metrics import roc_auc_score

            logits, targets = _evaluate_logits(net, val_loader, target_device)
            val_auc = float(roc_auc_score(targets.astype(int), logits))
            row["val_auc"] = val_auc
            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in net.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
        history.append(row)

        if val_loader is not None and stale_epochs >= patience:
            break

    if best_state is not None:
        net.load_state_dict(best_state)
    elif val_loader is None:
        best_epoch = len(history)

    return NeuralTextModel(
        kind=kind,
        net=net,
        vocab=vocab,
        max_len=max_len,
        best_epoch=best_epoch,
        device=target_device,
        history=history,
    )

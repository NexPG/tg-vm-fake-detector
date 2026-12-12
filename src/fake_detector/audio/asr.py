"""Распознавание речи: декодирование аудио и модель Vosk (ONNX)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from fake_detector.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-ru"
SAMPLE_RATE = 16_000


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    """Находит каталог модели: аргумент, переменная окружения или стандарт.

    Args:
        model_dir: Явный путь к каталогу модели.

    Returns:
        Путь к каталогу с ``am/`` и ``lang/``.
    """
    if model_dir is not None:
        return Path(model_dir)
    from_env = os.getenv("FAKE_DETECTOR_ASR_DIR")
    return Path(from_env) if from_env else DEFAULT_MODEL_DIR


def decode_audio(source: str | Path | bytes) -> np.ndarray:
    """Декодирует аудио в моно float32 16 кГц.

    Поддерживаются любые форматы, которые читает PyAV (OGG/Opus из Telegram,
    WAV, MP3, M4A). Внешний ffmpeg не нужен: PyAV несёт свои библиотеки.

    Args:
        source: Путь к файлу или байты аудио.

    Returns:
        Одномерный массив сэмплов в диапазоне [-1, 1] на частоте 16 кГц.

    Raises:
        ValueError: Если в файле нет аудиодорожки.
    """
    import av

    if isinstance(source, (str, Path)):
        container = av.open(str(source))
    else:
        import io

        container = av.open(io.BytesIO(source))

    try:
        if not container.streams.audio:
            raise ValueError("В файле нет аудиодорожки")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    finally:
        container.close()

    if not chunks:
        raise ValueError("Не удалось декодировать аудио")
    return np.concatenate(chunks).astype(np.float32)


class VoskTranscriber:
    """Русская модель Vosk в ONNX-формате через ``sherpa-onnx``.

    Классический архив Vosk с ``alphacephei.com`` может быть недоступен из
    сети, поэтому используется та же модель из зеркала на Hugging Face.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        num_threads: int = 4,
    ) -> None:
        """Загружает модель.

        Args:
            model_dir: Каталог модели; по умолчанию — стандартный.
            num_threads: Число потоков ONNX Runtime.

        Raises:
            FileNotFoundError: Если каталог модели не найден.
        """
        import sherpa_onnx

        self.model_dir = resolve_model_dir(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Нет модели ASR: {self.model_dir}. "
                "Запустите `python scripts/download_vosk.py`."
            )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(self.model_dir / "am" / "encoder.onnx"),
            decoder=str(self.model_dir / "am" / "decoder.onnx"),
            joiner=str(self.model_dir / "am" / "joiner.onnx"),
            tokens=str(self.model_dir / "lang" / "tokens.txt"),
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            decoding_method="greedy_search",
        )

    def transcribe_samples(self, samples: np.ndarray) -> str:
        """Распознаёт готовый массив сэмплов 16 кГц.

        Args:
            samples: Моно float32 в диапазоне [-1, 1].

        Returns:
            Распознанный текст (может быть пустым).
        """
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        return str(stream.result.text).strip()

    def transcribe(self, source: str | Path | bytes) -> str:
        """Декодирует аудио и распознаёт речь.

        Args:
            source: Путь к файлу или байты аудио.

        Returns:
            Распознанный текст.
        """
        text = self.transcribe_samples(decode_audio(source))
        logger.info("ASR: %r", text)
        return text

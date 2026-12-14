"""Распознавание речи: декодирование аудио и модель Vosk (ONNX)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from fake_detector.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-ru"
DEFAULT_EN_MODEL_DIR = PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-en"
SAMPLE_RATE = 16_000


def _resolve_files(model_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Находит ONNX-файлы модели в двух раскладках.

    Русская модель лежит как ``am/encoder.onnx`` + ``lang/tokens.txt``,
    английская — плоским набором ``encoder-epoch-*.onnx`` + ``tokens.txt``.

    Args:
        model_dir: Каталог модели.

    Returns:
        Кортеж ``(encoder, decoder, joiner, tokens)``.

    Raises:
        FileNotFoundError: Если файлы не найдены.
    """
    if (model_dir / "am" / "encoder.onnx").exists():
        return (
            model_dir / "am" / "encoder.onnx",
            model_dir / "am" / "decoder.onnx",
            model_dir / "am" / "joiner.onnx",
            model_dir / "lang" / "tokens.txt",
        )
    encoder = model_dir / "encoder-epoch-99-avg-1.onnx"
    if encoder.exists():
        return (
            encoder,
            model_dir / "decoder-epoch-99-avg-1.onnx",
            model_dir / "joiner-epoch-99-avg-1.onnx",
            model_dir / "tokens.txt",
        )
    raise FileNotFoundError(
        f"В {model_dir} нет ONNX-файлов модели. "
        "Запустите `python scripts/download_vosk.py`."
    )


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
        language: str = "ru",
        num_threads: int = 4,
    ) -> None:
        """Загружает модель.

        Args:
            model_dir: Каталог модели; по умолчанию — стандартный.
            language: Код языка модели (``ru``/``en``).
            num_threads: Число потоков ONNX Runtime.

        Raises:
            FileNotFoundError: Если каталог модели не найден.
        """
        import sherpa_onnx

        self.model_dir = resolve_model_dir(model_dir)
        self.language = language
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Нет модели ASR: {self.model_dir}. "
                "Запустите `python scripts/download_vosk.py`."
            )
        encoder, decoder, joiner, tokens = _resolve_files(self.model_dir)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            decoding_method="greedy_search",
        )

    def transcribe_samples_with_score(self, samples: np.ndarray) -> tuple[str, float]:
        """Распознаёт сэмплы и возвращает текст вместе с уверенностью.

        Уверенность — средняя лог-вероятность выходных токенов: чем ближе
        к нулю, тем увереннее модель. По ней выбирается язык между двумя
        моделями.

        Args:
            samples: Моно float32 в диапазоне [-1, 1].

        Returns:
            Кортеж ``(текст, средняя лог-вероятность)``.
        """
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        result = stream.result
        log_probabilities = list(result.ys_log_probs)
        score = (
            float(np.mean(log_probabilities)) if log_probabilities else float("-inf")
        )
        return str(result.text).strip(), score

    def transcribe_samples(self, samples: np.ndarray) -> str:
        """Распознаёт готовый массив сэмплов 16 кГц.

        Args:
            samples: Моно float32 в диапазоне [-1, 1].

        Returns:
            Распознанный текст (может быть пустым).
        """
        text, _ = self.transcribe_samples_with_score(samples)
        return text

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


class BilingualVoskTranscriber:
    """Русская и английская модели Vosk с выбором языка по уверенности.

    Обе модели распознают один и тот же аудиофрагмент; выбирается та, у
    которой средняя лог-вероятность токенов выше. Это позволяет принимать
    голосовые на русском и английском без ручного переключателя.
    """

    def __init__(
        self,
        ru_model_dir: str | Path | None = None,
        en_model_dir: str | Path | None = None,
        *,
        num_threads: int = 4,
    ) -> None:
        """Загружает обе модели.

        Args:
            ru_model_dir: Каталог русской модели.
            en_model_dir: Каталог английской модели.
            num_threads: Число потоков ONNX Runtime для каждой модели.
        """
        from_env = os.getenv("FAKE_DETECTOR_ASR_EN_DIR")
        en_dir = (
            Path(en_model_dir)
            if en_model_dir is not None
            else Path(from_env) if from_env else DEFAULT_EN_MODEL_DIR
        )
        self.ru = VoskTranscriber(ru_model_dir, language="ru", num_threads=num_threads)
        self.en = VoskTranscriber(en_dir, language="en", num_threads=num_threads)

    def transcribe_samples_with_language(
        self, samples: np.ndarray
    ) -> tuple[str, str, float]:
        """Выбирает язык по уверенности моделей на готовых сэмплах.

        Args:
            samples: Моно float32 16 кГц.

        Returns:
            Кортеж ``(текст, язык, уверенность)``.
        """
        ru_text, ru_score = self.ru.transcribe_samples_with_score(samples)
        en_text, en_score = self.en.transcribe_samples_with_score(samples)
        if en_score > ru_score:
            logger.info("ASR выбрал en: %.3f против %.3f", en_score, ru_score)
            return en_text.lower(), "en", en_score
        logger.info("ASR выбрал ru: %.3f против %.3f", ru_score, en_score)
        return ru_text, "ru", ru_score

    def transcribe_with_language(
        self, source: str | Path | bytes
    ) -> tuple[str, str, float]:
        """Распознаёт аудио и выбирает язык.

        Args:
            source: Путь к файлу или байты аудио.

        Returns:
            Кортеж ``(текст, язык, уверенность)``.
        """
        return self.transcribe_samples_with_language(decode_audio(source))

    def transcribe(self, source: str | Path | bytes) -> str:
        """Распознаёт аудио, возвращая текст на определённом языке.

        Args:
            source: Путь к файлу или байты аудио.

        Returns:
            Распознанный текст.
        """
        text, _, _ = self.transcribe_with_language(source)
        return text

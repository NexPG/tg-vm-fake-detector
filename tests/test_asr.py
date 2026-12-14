"""Тесты декодирования аудио."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from fake_detector.audio.asr import (
    SAMPLE_RATE,
    BilingualVoskTranscriber,
    decode_audio,
    resolve_model_dir,
)


def _write_wav(path: Path, seconds: float = 0.5) -> None:
    """Пишет тестовый моно-WAV 16 кГц."""
    samples = 0.3 * np.sin(2 * np.pi * 440 * np.arange(int(SAMPLE_RATE * seconds)))
    pcm = (samples * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def test_decode_audio_wav(tmp_path: Path) -> None:
    """WAV декодируется в моно float32 16 кГц."""
    pytest.importorskip("av")
    path = tmp_path / "sample.wav"
    _write_wav(path)
    samples = decode_audio(path)
    assert samples.dtype == np.float32
    assert abs(len(samples) - SAMPLE_RATE * 0.5) < 100
    assert samples.min() >= -1.0
    assert samples.max() <= 1.0


def test_decode_audio_without_stream(tmp_path: Path) -> None:
    """Файл без аудиодорожки даёт понятную ошибку."""
    pytest.importorskip("av")
    path = tmp_path / "broken.bin"
    path.write_bytes(b"not audio")
    with pytest.raises(Exception):  # noqa: B017
        decode_audio(path)


def test_model_dir_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Путь к модели берётся из переменной окружения."""
    monkeypatch.setenv("FAKE_DETECTOR_ASR_DIR", str(tmp_path))
    assert resolve_model_dir() == tmp_path


class DummyRecognizer:
    """Распознаватель с фиксированным текстом и уверенностью."""

    def __init__(self, text: str, score: float) -> None:
        self.text = text
        self.score = score

    def transcribe_samples_with_score(self, samples: np.ndarray) -> tuple[str, float]:
        return self.text, self.score


def test_bilingual_picks_english() -> None:
    """Английская модель с более высокой уверенностью выигрывает."""
    transcriber = object.__new__(BilingualVoskTranscriber)
    transcriber.ru = DummyRecognizer("русский текст", -0.62)
    transcriber.en = DummyRecognizer("ENGLISH TEXT", -0.17)
    text, language, _ = transcriber.transcribe_samples_with_language(
        np.zeros(100, dtype=np.float32)
    )
    assert language == "en"
    assert text == "english text"


def test_bilingual_picks_russian() -> None:
    """Русская модель выигрывает на русской речи."""
    transcriber = object.__new__(BilingualVoskTranscriber)
    transcriber.ru = DummyRecognizer("русский текст", -0.06)
    transcriber.en = DummyRecognizer("english text", -0.27)
    text, language, _ = transcriber.transcribe_samples_with_language(
        np.zeros(100, dtype=np.float32)
    )
    assert language == "ru"
    assert text == "русский текст"

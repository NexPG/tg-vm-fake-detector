"""Аудио: распознавание речи."""

from fake_detector.audio.asr import (
    SAMPLE_RATE,
    VoskTranscriber,
    decode_audio,
    resolve_model_dir,
)

__all__ = ["SAMPLE_RATE", "VoskTranscriber", "decode_audio", "resolve_model_dir"]

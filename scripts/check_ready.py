"""Проверяет, готово ли окружение к запуску бота.

Example:
    python scripts/check_ready.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

REQUIRED_MODULES = [
    "fastapi",
    "uvicorn",
    "aiogram",
    "httpx",
    "sherpa_onnx",
    "av",
    "transformers",
    "torch",
    "sklearn",
    "langdetect",
    "dotenv",
]

problems: list[str] = []
notes: list[str] = []


def check(condition: bool, message: str) -> None:
    """Печатает результат проверки."""
    print(("  OK   " if condition else "  FAIL ") + message)
    if not condition:
        problems.append(message)


print("Python:", sys.version.split()[0])
check(sys.version_info >= (3, 11), "Python >= 3.11")

print("\nЗависимости:")
for module in REQUIRED_MODULES:
    check(importlib.util.find_spec(module) is not None, module)

print("\nМодели:")
transformer_dir = ROOT / "artifacts" / "transformer_rubert_2.0.0"
svc_path = ROOT / "artifacts" / "fake_news_detector_2.0.0.joblib"
check(
    transformer_dir.exists() or svc_path.exists(),
    "есть RuBERT или SVC-артефакт (artifacts/)",
)
if not transformer_dir.exists():
    notes.append(
        "RuBERT не найден: обучите `python scripts/train_transformer.py --search` "
        "или запустите сервер с FAKE_DETECTOR_MODEL_KIND=svc."
    )
check(
    (ROOT / "models" / "vosk" / "vosk-model-small-ru" / "am" / "encoder.onnx").exists(),
    "русская Vosk-модель (python scripts/download_vosk.py)",
)
check(
    (
        ROOT / "models" / "vosk" / "vosk-model-small-en" / "encoder-epoch-99-avg-1.onnx"
    ).exists(),
    "английская Vosk-модель (python scripts/download_vosk.py --lang en)",
)

gate_cache = Path.home() / ".cache" / "huggingface" / "hub"
gate_present = any(gate_cache.glob("models--apanc--russian-sensitive-topics*"))
check(gate_present, "гейт apanc/russian-sensitive-topics в кэше HF")
if not gate_present:
    notes.append("Гейт скачается при первом старте сервера (≈700 МБ).")

translator_present = any(gate_cache.glob("models--Helsinki-NLP--opus-mt-en-ru*"))
check(translator_present, "переводчик Helsinki-NLP/opus-mt-en-ru в кэше HF")
if not translator_present:
    notes.append("Переводчик скачается при первом старте сервера (≈300 МБ).")

print("\nTelegram:")
token = os.getenv("BOT_TOKEN")
check(bool(token), "BOT_TOKEN задан")
if not token:
    notes.append("Создайте бота у @BotFather и задайте BOT_TOKEN.")

server_url = os.getenv("FAKE_DETECTOR_SERVER_URL", "http://127.0.0.1:8000")
print("  INFO  FAKE_DETECTOR_SERVER_URL =", server_url)

print("\nOpenCode vision:")
check(bool(os.getenv("OPENCODE_API_KEY")), "OPENCODE_API_KEY задан")
if not os.getenv("OPENCODE_API_KEY"):
    notes.append(
        "Без OPENCODE_API_KEY бот не сможет описывать картинки; "
        "ключ добавляется в .env."
    )
print(
    "  INFO  OPENCODE_VISION_MODEL =",
    os.getenv("OPENCODE_VISION_MODEL", "mimo-v2.6-flash-free"),
)

print("\nИтог:")
if problems:
    print("  Не хватает:", ", ".join(problems))
else:
    print("  Всё готово.")
for note in notes:
    print("  •", note)

print(
    "\nЗапуск:\n"
    "  1) python -m uvicorn fake_detector.server.app:app --port 8000\n"
    "  2) $env:BOT_TOKEN='...'; python -m fake_detector.bot.main\n"
)

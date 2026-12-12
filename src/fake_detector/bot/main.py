"""Telegram-бот: принимает текст или голосовое и зовёт сервер.

Запуск::

    export BOT_TOKEN=...
    export FAKE_DETECTOR_SERVER_URL=http://127.0.0.1:8000
    python -m fake_detector.bot.main
"""

from __future__ import annotations

import asyncio
import io
import logging
import os

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.types import Message

logger = logging.getLogger(__name__)

SERVER_URL = os.getenv("FAKE_DETECTOR_SERVER_URL", "http://127.0.0.1:8000")
DISCLAIMER = "Это оценка правдоподобности текста, а не фактчекинг."


def format_answer(payload: dict[str, object]) -> str:
    """Превращает ответ сервера в сообщение для пользователя.

    Args:
        payload: JSON-ответ ``/classify``.

    Returns:
        Текст ответа.
    """
    status = payload.get("status")
    if status == "blocked":
        return str(payload.get("reason") or "Эту тему не обсуждаем.")
    if status == "unsupported_language":
        return "Поддерживаются только русский и английский."
    if status in {"translation_unavailable", "translation_failed"}:
        return str(payload.get("reason") or "Не удалось перевести текст.")
    if status == "empty_transcript":
        return "Не удалось распознать речь. Пришлите текст."

    label = "фейк" if payload.get("class_name") == "fake" else "правда"
    confidence = payload.get("confidence")
    lines = [f"Класс: {label}"]
    if payload.get("translated"):
        lines.append("Язык: английский → русский")
    if isinstance(confidence, (int, float)):
        lines.append(f"Уверенность: {confidence:.2f}")
    transcript = payload.get("transcript")
    if transcript:
        lines.append(f"Расшифровка: {transcript}")
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


async def request_text(client: httpx.AsyncClient, text: str) -> dict[str, object]:
    """Отправляет текст на сервер."""
    response = await client.post(f"{SERVER_URL}/classify", data={"text": text})
    response.raise_for_status()
    return response.json()


async def request_audio(client: httpx.AsyncClient, audio: bytes) -> dict[str, object]:
    """Отправляет аудио на сервер."""
    response = await client.post(
        f"{SERVER_URL}/classify",
        files={"file": ("voice.ogg", audio, "audio/ogg")},
    )
    response.raise_for_status()
    return response.json()


def build_dispatcher() -> Dispatcher:
    """Собирает диспетчер и обработчики."""
    dispatcher = Dispatcher()

    @dispatcher.message(F.text == "/start")
    async def start(message: Message) -> None:
        await message.answer(
            "Пришлите текст или голосовое сообщение — я оценю, "
            "похоже ли оно на фейк.\n\n" + DISCLAIMER
        )

    @dispatcher.message(F.text)
    async def on_text(message: Message) -> None:
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                payload = await request_text(client, message.text or "")
        except httpx.HTTPError:
            await message.answer("Сервер недоступен, попробуйте позже.")
            return
        await message.answer(format_answer(payload))

    @dispatcher.message(F.voice)
    async def on_voice(message: Message) -> None:
        file = await message.bot.get_file(message.voice.file_id)
        buffer = io.BytesIO()
        await message.bot.download_file(file.file_path, destination=buffer)
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                payload = await request_audio(client, buffer.getvalue())
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 413:
                await message.answer("Голосовое слишком большое.")
            else:
                await message.answer("Не удалось обработать голосовое.")
            return
        except httpx.HTTPError:
            await message.answer("Сервер недоступен, попробуйте позже.")
            return
        await message.answer(format_answer(payload))

    return dispatcher


async def main() -> None:
    """Запускает long polling."""
    token = os.getenv("BOT_TOKEN")
    if not token:
        raise SystemExit("Не задан BOT_TOKEN")
    bot = Bot(token=token)
    dispatcher = build_dispatcher()
    logger.info("Бот запущен, сервер: %s", SERVER_URL)
    await dispatcher.start_polling(bot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())

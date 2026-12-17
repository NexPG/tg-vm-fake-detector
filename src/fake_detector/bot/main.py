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
from pathlib import Path

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.types import FSInputFile, Message
from dotenv import load_dotenv

from fake_detector.config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)

SERVER_URL = os.getenv("FAKE_DETECTOR_SERVER_URL", "http://127.0.0.1:8000")
DISCLAIMER = "Это оценка правдоподобности текста, а не фактчекинг."
START_MESSAGE = (
    "Привет! У меня есть шестое чувство и я умею определять абсурд!\n"
    "Скажи, напиши или отправь мне картинку и я покажу!"
)
VERDICT_IMAGES = {
    "fake": PROJECT_ROOT / "assets" / "fake.png",
    "real": PROJECT_ROOT / "assets" / "true.png",
}


def verdict_image(payload: dict[str, object]) -> Path | None:
    """Возвращает картинку с вердиктом FAKE!/TRUE! для ответа модели.

    Args:
        payload: JSON-ответ ``/classify``.

    Returns:
        Путь к картинке или ``None``, если вердикта нет.
    """
    if payload.get("status") != "classified":
        return None
    key = "fake" if payload.get("class_name") == "fake" else "real"
    path = VERDICT_IMAGES[key]
    return path if path.exists() else None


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
    if status == "vision_unavailable":
        return "Описание изображений недоступно: не настроен OpenCode."
    if status == "vision_error":
        return str(payload.get("reason") or "Не удалось описать изображение.")
    if status == "vision_empty":
        return "Не удалось получить описание изображения."

    label = "фейк" if payload.get("class_name") == "fake" else "правда"
    confidence = payload.get("confidence")
    if isinstance(confidence, (int, float)):
        lines = [f"С вероятностью {confidence:.2f} я чувствую, что это {label}!"]
    else:
        lines = [f"Я чувствую, что это {label}!"]
    prob_fake = payload.get("prob_fake")
    if isinstance(prob_fake, (int, float)):
        lines.append(f"P(фейк): {prob_fake:.2f}")
    transcript = payload.get("transcript")
    if transcript:
        lines.append(f"Расшифровка: {transcript}")
    if payload.get("uncertain"):
        lines.append("Вердикт пограничный: текст можно прочитать и так, и так.")
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def format_description(description: str) -> str:
    """Форматирует описание изображения для отдельного сообщения.

    Args:
        description: Текст от vision-модели.

    Returns:
        Сообщение с описанием, обрезанное под лимит Telegram.
    """
    text = description.strip()
    if len(text) > 3000:
        text = text[:3000].rstrip() + "…"
    return f"Я вижу тут:\n{text}"


def format_transcript(transcript: str) -> str:
    """Форматирует расшифровку голосового для отдельного сообщения.

    Args:
        transcript: Текст расшифровки (на русском, если переведён).

    Returns:
        Сообщение «Я услышал: …».
    """
    return f"Я услышал:\n{transcript.strip()}"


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


async def request_image(client: httpx.AsyncClient, image: bytes) -> dict[str, object]:
    """Отправляет изображение на сервер."""
    response = await client.post(
        f"{SERVER_URL}/classify",
        files={"file": ("photo.jpg", image, "image/jpeg")},
    )
    response.raise_for_status()
    return response.json()


async def send_answer(message: Message, payload: dict[str, object]) -> None:
    """Отправляет текст вердикта и картинку FAKE!/TRUE!.

    Args:
        message: Сообщение пользователя.
        payload: JSON-ответ ``/classify``.
    """
    await message.answer(format_answer(payload))
    image = verdict_image(payload)
    if image is not None:
        await message.answer_photo(FSInputFile(image))


def build_dispatcher() -> Dispatcher:
    """Собирает диспетчер и обработчики."""
    dispatcher = Dispatcher()

    @dispatcher.message(F.text == "/start")
    async def start(message: Message) -> None:
        await message.answer(START_MESSAGE)

    @dispatcher.message(F.text)
    async def on_text(message: Message) -> None:
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                payload = await request_text(client, message.text or "")
        except httpx.HTTPError:
            await message.answer("Сервер недоступен, попробуйте позже.")
            return
        await send_answer(message, payload)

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
        transcript = payload.get("transcript")
        if transcript:
            heard = payload.get("transcript_ru") or transcript
            await message.answer(format_transcript(str(heard)))
        await send_answer(message, payload)

    @dispatcher.message(F.photo)
    async def on_photo(message: Message) -> None:
        photo = message.photo[-1]
        file = await message.bot.get_file(photo.file_id)
        buffer = io.BytesIO()
        await message.bot.download_file(file.file_path, destination=buffer)
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                payload = await request_image(client, buffer.getvalue())
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 413:
                await message.answer("Картинка слишком большая.")
            else:
                await message.answer("Не удалось обработать картинку.")
            return
        except httpx.HTTPError:
            await message.answer("Сервер недоступен, попробуйте позже.")
            return
        description = payload.get("image_description")
        if payload.get("status") == "classified" and description:
            await message.answer(format_description(str(description)))
        await send_answer(message, payload)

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

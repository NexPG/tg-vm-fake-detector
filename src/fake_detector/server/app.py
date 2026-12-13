"""HTTP-сервер: приём текста или голосового и ответ классификатора."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from fake_detector.service import ClassifyService, build_service

MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024

_LOGGER = logging.getLogger("fake_detector")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    _LOGGER.addHandler(_handler)
_LOGGER.setLevel(logging.INFO)
_LOGGER.propagate = False


def create_app(service: ClassifyService | None = None) -> FastAPI:
    """Создаёт приложение FastAPI.

    Args:
        service: Готовый сервис; в проде ``None`` — собирается из окружения.

    Returns:
        Настроенное приложение.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or build_service()
        yield

    app = FastAPI(
        title="Fake Detector",
        version="3.0.0",
        description="Классификация текста и голосовых сообщений: фейк или правда.",
        lifespan=lifespan,
    )

    def get_service(request: Request) -> ClassifyService:
        return request.app.state.service

    @app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        """Проверка живости и состава сервиса."""
        instance = get_service(request)
        return {
            "status": "ok",
            "model": instance.classifier.name,
            "gate": instance.gate is not None,
            "asr": instance.transcriber is not None,
            "translator": instance.translator is not None,
            "vision": instance.describer is not None,
            "image_model": (
                instance.image_classifier.name
                if instance.image_classifier
                else instance.classifier.name
            ),
        }

    @app.post("/classify")
    async def classify(
        request: Request,
        text: str | None = Form(default=None),
        file: UploadFile | None = File(default=None),  # noqa: B008
    ) -> dict[str, object]:
        """Классифицирует текст, аудио или изображение.

        Принимает либо поле ``text``, либо файл ``file`` (multipart).
        Изображение сначала описывается vision-моделью OpenCode, затем
        описание проходит обычный текстовый пайплайн.
        """
        instance = get_service(request)
        if file is not None:
            payload = await file.read()
            if not payload:
                raise HTTPException(status_code=422, detail="Пустой файл")
            content_type = (file.content_type or "").lower()
            is_image = content_type.startswith("image/")
            limit = MAX_IMAGE_BYTES if is_image else MAX_AUDIO_BYTES
            if len(payload) > limit:
                raise HTTPException(status_code=413, detail="Файл слишком большой")
            try:
                if is_image:
                    return await run_in_threadpool(
                        instance.classify_image, payload, content_type
                    )
                return await run_in_threadpool(instance.classify_audio, payload)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
        if text:
            try:
                return await run_in_threadpool(instance.classify_text, text)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
        raise HTTPException(status_code=422, detail="Нужно передать text или file")

    return app


app = create_app()

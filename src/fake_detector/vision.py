"""Описание изображений через OpenCode (vision-модель).

Пользователь отправляет картинку, LLM описывает её словами, а описание
проходит через обычный текстовый пайплайн: язык → гейт → классификатор.

Провайдер — OpenCode Console/Zen, OpenAI-совместимый ``chat/completions``.
Ключ и модель задаются в ``.env``.
"""

from __future__ import annotations

import base64
import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://opencode.ai/inference/openai/v1"
DEFAULT_MODEL = "hy4-flash-free"
DEFAULT_PROMPT = (
    "Опиши, что происходит на изображении, как короткое новостное сообщение. "
    "Не больше 3 предложений, лучше 1–2. Сначала главное событие, затем "
    "детали. Если на картинке есть крупный текст, приведи его, но не цитируй "
    "мат и оскорбления. Если сцена необычная или абсурдная, сформулируй её "
    "как сообщение очевидцев: «Очевидцы сообщают, что …». "
    "Правила безопасности: не описывай контент для взрослых (18+), "
    "обнажённость, насилие и наркотики; не используй мат, оскорбления и "
    "грубые выражения. Если такой контент есть, опиши изображение нейтрально "
    "и обобщённо, без деталей. Не оценивай правдивость и не пиши, фейк это "
    "или монтаж."
)


class OpenCodeVisionDescriber:
    """Описывает изображение vision-моделью OpenCode."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_tokens: int = 300,
        prompt: str = DEFAULT_PROMPT,
    ) -> None:
        """Сохраняет настройки клиента.

        Args:
            api_key: Ключ OpenCode; по умолчанию ``OPENCODE_API_KEY``.
            base_url: База OpenAI-совместимого API.
            model: ID vision-модели.
            timeout: Таймаут запроса в секундах.
            max_tokens: Максимум токенов в описании.
            prompt: Инструкция модели.

        Raises:
            RuntimeError: Если ключ не задан.
        """
        self.api_key = (api_key or os.getenv("OPENCODE_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError(
                "OPENCODE_API_KEY не задан. Добавьте ключ в .env " "(см. .env.example)."
            )
        self.base_url = (
            base_url or os.getenv("OPENCODE_BASE_URL", DEFAULT_BASE_URL)
        ).rstrip("/")
        self.model = model or os.getenv("OPENCODE_VISION_MODEL", DEFAULT_MODEL)
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.prompt = prompt

    def describe(self, image: bytes, mime_type: str = "image/jpeg") -> str:
        """Возвращает текстовое описание изображения.

        Args:
            image: Байты изображения.
            mime_type: MIME-тип изображения.

        Returns:
            Описание на русском (или на языке модели).

        Raises:
            ValueError: Если изображение пустое.
            RuntimeError: Если OpenCode вернул ошибку.
        """
        import httpx

        if not image:
            raise ValueError("Пустое изображение")
        encoded = base64.b64encode(image).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                        },
                    ],
                }
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # Cloudflare на opencode.ai отсекает «пустые» клиенты.
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/130.0 Safari/537.36"
            ),
        }
        url = f"{self.base_url}/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
        except httpx.HTTPStatusError as error:
            detail = error.response.text[:300]
            raise RuntimeError(
                f"OpenCode vision вернул {error.response.status_code}: {detail}"
            ) from error
        except httpx.HTTPError as error:
            raise RuntimeError(f"OpenCode vision недоступен: {error}") from error

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = " ".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        text = str(content).strip()
        logger.info("Описание изображения: %r", text[:200])
        return text

"""Оценка на теле запроса SDK и отказ до выдачи ответа. См. ADR 002."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Any

import httpx2
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider
from pydantic_ai.tools import ToolDefinition

from .codex_stream import CodexModel
from .direct import Direct, Request, isolate, paid_model
from .recall import text


@dataclass(frozen=True)
class Size:
    raw: int
    wire: int
    digest: str
    media: int


def measure(data: bytes) -> Size:
    # Не принимаем base64 за текст и не считаем экранирование Unicode токенами.
    # У медиамоделей стоимость зависит от разрешения, длительности и разбиения PDF.
    media = 0

    def clean(obj: dict[str, Any]) -> dict[str, Any]:
        nonlocal media
        for key in ("image_url", "audio_url", "url", "file_data", "data"):
            value = obj.get(key)
            if isinstance(value, str) and (
                value.startswith("data:")
                and ";base64," in value
                or key == "data"
                and (
                    "mimeType" in obj
                    or "mime_type" in obj
                    or obj.get("type") == "base64"
                    or "format" in obj
                    or obj.get("kind") == "binary"
                )
            ):
                obj[key] = ""
                media += 1
        return obj

    body = json.loads(data, object_hook=clean)
    raw = (len(text(body)) + 3) // 4 + 1100 * media
    return Size(raw, len(data), sha256(data).hexdigest(), media)


class _LocalProfile:
    async def load(self) -> OpenAICodexCredentials:
        return OpenAICodexCredentials(
            access_token="local", refresh_token="local", account_id="local"
        )

    async def save(self, value: OpenAICodexCredentials) -> None:
        raise RuntimeError


class Meter:
    """Сериализатор той же версии. Обращается только к локальному MockTransport."""

    def __init__(self) -> None:
        self.direct: Direct | None = None
        self.body: bytes = b""

    def collect(self, request: httpx2.Request) -> httpx2.Response:
        self.body = request.content
        return httpx2.Response(400, json={"error": {"message": "local measurement"}})

    async def size(
        self, messages: list[ModelMessage], tools: list[ToolDefinition], reply: int
    ) -> Size:
        if self.direct is None:
            data = ModelMessagesTypeAdapter.dump_json(
                messages, exclude_none=True, exclude_defaults=True
            )
            schemas = text(
                [(t.name, t.description, t.parameters_json_schema) for t in tools]
            ).encode()
            payload = b"[" + data + b"," + schemas + b"," + str(reply).encode() + b"]"
        else:
            self.body = b""
            direct = replace(self.direct, max_tokens=reply)
            try:
                await direct.request(messages, tools)
            except Exception:
                if not self.body:
                    raise
            payload, self.body = self.body, b""
        return (
            await asyncio.to_thread(measure, payload) if len(payload) > 65536 else measure(payload)
        )


@asynccontextmanager
async def meter(request: Direct | Request) -> AsyncIterator[Meter]:
    target = request.direct if isinstance(request, Request) else request
    local = Meter()
    if isinstance(target.model, FunctionModel):
        yield local
        return
    provider, _, name = target.name.partition(":")
    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(local.collect), trust_env=False, timeout=120
    ) as client:
        if provider == "openai-codex":
            codex = OpenAICodexProvider(credential_source=_LocalProfile(), http_client=client)
            isolate(codex.client)
            local.direct = Direct(target.name, CodexModel(name, provider=codex), stream=True)
        else:
            model = await asyncio.to_thread(paid_model, provider, name, "local", client)
            local.direct = Direct(target.name, model)
        yield local

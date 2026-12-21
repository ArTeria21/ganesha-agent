"""Адаптер одного запроса. Инструменты выполняет хост."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter
from pydantic_ai.direct import model_request, model_request_stream
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.providers.openai_codex import (
    OpenAICodexCredentials,
    OpenAICodexDeviceOAuthFlow,
    OpenAICodexProvider,
)
from pydantic_ai.tools import ToolDefinition

from .codex_stream import CodexModel
from .config import Settings
from .files import atomic_write, checksum

credentials = TypeAdapter(OpenAICodexCredentials)


@dataclass
class CodexProfile:
    path: Path

    def check_file(self) -> None:
        if self.path.is_symlink() or self.path.stat().st_mode & 0o077 or not self.path.is_file():
            raise PermissionError("Требуется приватный профиль Codex с правами 600")

    async def load(self) -> OpenAICodexCredentials:
        def read() -> OpenAICodexCredentials:
            self.check_file()
            return credentials.validate_json(self.path.read_bytes())

        return await asyncio.to_thread(read)

    async def save(self, value: OpenAICodexCredentials) -> None:
        def write() -> None:
            previous = None
            if self.path.exists():
                self.check_file()
                previous = checksum(self.path)
            atomic_write(self.path, credentials.dump_json(value), previous=previous)

        await asyncio.to_thread(write)


async def login(settings: Settings, show: Callable[[str], None]) -> None:
    flow = OpenAICodexDeviceOAuthFlow()
    try:
        challenge = await flow.start()
        show(f"Откройте {challenge.verification_uri} и введите код {challenge.user_code}")
        result = await flow.wait_for_authorization()
    except (RuntimeError, ValueError, OSError) as exc:
        raise RuntimeError(f"Вход в Codex не завершён ({type(exc).__name__})") from None
    await CodexProfile(settings.home / "codex.json").save(result)


@dataclass(frozen=True)
class Direct:
    name: str
    model: Model
    stream: bool = False

    async def request(
        self, messages: list[ModelMessage], tools: list[ToolDefinition]
    ) -> ModelResponse:
        params = ModelRequestParameters(function_tools=tools)
        if not self.stream:
            return await model_request(self.model, messages, model_request_parameters=params)
        async with model_request_stream(
            self.model, messages, model_request_parameters=params
        ) as stream:
            async for _ in stream:
                pass
            return stream.get()


@asynccontextmanager
async def connect(settings: Settings) -> AsyncIterator[Direct]:
    provider, _, name = settings.model.partition(":")
    if provider != "openai-codex" or not name:
        raise ValueError("Недоступный маршрут модели")
    profile = CodexProfile(settings.home / "codex.json")
    try:
        await profile.load()
    except FileNotFoundError as e:
        raise RuntimeError("Выполните ganesha login для отдельного профиля Codex") from e
    codex = OpenAICodexProvider(credential_source=profile)
    async with codex.client:
        yield Direct(settings.model, CodexModel(name, provider=codex), stream=True)

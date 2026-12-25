"""Адаптер одного запроса. Инструменты выполняет хост."""

import asyncio
import hmac
import json
import re
import sqlite3
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx2
from openai import AsyncOpenAI
from pydantic import TypeAdapter
from pydantic_ai.direct import model_request, model_request_stream
from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelRequestRejectedError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.providers.openai_codex import (
    OpenAICodexCredentials,
    OpenAICodexDeviceOAuthFlow,
    OpenAICodexProvider,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from . import tracing
from .codex_stream import CONTEXT_CODES, AmbiguousStream, CodexModel
from .config import Settings
from .costs import Unavailable, account, reserve, settle_cost
from .db import Database
from .files import atomic_write, checksum
from .routing import available, selected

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


async def mark_sent(request: httpx2.Request) -> None:
    # Вызывается после авторизации, прямо перед отправкой. Обновление OAuth идёт на другой адрес.
    if request.url.path.endswith("/responses"):
        tracing.sent()


@dataclass(frozen=True)
class Direct:
    name: str
    model: Model
    stream: bool = False
    max_tokens: int | None = None

    async def request(
        self, messages: list[ModelMessage], tools: list[ToolDefinition]
    ) -> ModelResponse:
        # Собственный клиент Codex отметит отправку сам. До неё он может читать и обновлять профиль.
        marked = (
            isinstance(self.model, CodexModel)
            and mark_sent in self.model.client._client.event_hooks["request"]
        )
        tracing.model_request(self.stream, self.max_tokens, started=not marked)
        params = ModelRequestParameters(function_tools=tools)
        if not self.stream:
            options = ModelSettings(max_tokens=self.max_tokens) if self.max_tokens else None
            response = await model_request(
                self.model, messages, model_settings=options, model_request_parameters=params
            )
            if self.name.startswith("openrouter:"):
                native = (response.provider_details or {}).get("finish_reason")
                reason = str(native).lower() if native else ""
                if reason in {"max_tokens", "max_output_tokens", "length"}:
                    response.finish_reason = "length"
                elif reason and reason not in {
                    "stop",
                    "end_turn",
                    "tool_calls",
                    "tool_use",
                    "function_call",
                    "stop_sequence",
                    "completed",
                    "eos",
                    "eos_token",
                }:
                    response.finish_reason = "error"
            return response
        async with model_request_stream(
            self.model, messages, model_request_parameters=params
        ) as stream:
            async for event in stream:
                if event.event_kind == "part_start":
                    tracing.first_token()
            return stream.get()


def isolate(client: AsyncOpenAI) -> AsyncOpenAI:
    # SDK подмешивает OPENAI_CUSTOM_HEADERS даже к чужому base_url.
    # Меняем только новый клиент этого профиля, без изменений os.environ.
    client._custom_headers = {}
    client.organization = client.project = None
    client.max_retries = 0
    return client


def paid_model(provider: str, name: str, key: str, client: httpx2.AsyncClient) -> Model:
    """Ровно один запрос через выбранный API. Запрещены скрытые повторы и fallback."""
    if provider == "google":
        from google.genai.types import ContentUnionDict, GenerateContentConfigDict, HttpRetryOptions
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider

        class SingleRequestGoogle(GoogleModel):
            # В Google GenAI автоматическое продолжение тратит ещё один запрос.
            async def _build_content_and_config(
                self, *args: Any, **kwargs: Any
            ) -> tuple[list[ContentUnionDict], GenerateContentConfigDict]:
                contents, config = await super()._build_content_and_config(*args, **kwargs)
                config["automatic_continuation"] = False
                return contents, config

        google = GoogleProvider(
            api_key=key,
            http_client=client,
            retry_options=HttpRetryOptions(attempts=1),
            base_url="https://generativelanguage.googleapis.com/",
        )
        return SingleRequestGoogle(name, provider=google)
    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        anthropic = AsyncAnthropic(
            api_key=key, http_client=client, max_retries=0, base_url="https://api.anthropic.com"
        )
        anthropic._custom_headers = {}
        return AnthropicModel(name, provider=AnthropicProvider(anthropic_client=anthropic))
    if provider == "openrouter":
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        router = AsyncOpenAI(
            api_key=key, http_client=client, max_retries=0, base_url="https://openrouter.ai/api/v1"
        )
        return OpenRouterModel(name, provider=OpenRouterProvider(openai_client=isolate(router)))
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
        from pydantic_ai.providers.openai import OpenAIProvider

        api = AsyncOpenAI(
            api_key=key, http_client=client, max_retries=0, base_url="https://api.openai.com/v1"
        )
        return OpenAIResponsesModel(
            name,
            provider=OpenAIProvider(openai_client=isolate(api)),
            settings=OpenAIResponsesModelSettings(openai_store=False),
        )
    raise Unavailable("Неизвестный маршрут API.")


# Адаптация классификации context_budget Ouroboros, см. prompts/LICENSE-Ouroboros.
LIMIT = re.compile(
    r"(?:(context (?:window|length)|maximum (?:input|prompt) (?:length|tokens?))\s*(?:of|is|:)?"
    r"\s*\(?\s*([\d,]+)\s*tokens?\b|tokens\s*>\s*([\d,]+)\s*maximum"
    r"|maximum number of tokens allowed\s*\(([\d,]+)\)"
    r"|input length and max_tokens exceed context limit:\s*[\d,]+\s*\+\s*[\d,]+\s*>\s*([\d,]+))"
)


@dataclass(frozen=True)
class Refusal:
    kind: str
    limit: int | None = None


def refused(exc: Exception) -> Refusal | None:
    if isinstance(exc, TooLarge):
        return exc.reason
    if not isinstance(
        exc, (ModelContextWindowExceededError, ModelRequestRejectedError, ModelHTTPError)
    ):
        return None
    status = getattr(exc, "status_code", None) or getattr(exc.__cause__, "status_code", None)
    if status not in (400, 413, 422, None) or exc.in_stream:
        return None
    body = exc.body
    if isinstance(body, dict):
        body = body.get("error", body)
    obj = body if isinstance(body, dict) else {}
    code = str(exc.provider_error_code or obj.get("code", "")).lower()
    message = str(obj.get("message", getattr(exc, "message", ""))).lower()
    if code == "string_above_max_length":
        return Refusal("string")
    match = LIMIT.search(message)
    if code not in CONTEXT_CODES:
        if status == 413 or "body too large" in message:
            return Refusal("body")
        if "input length and max_tokens exceed context limit" not in message and any(
            t in message
            for t in ("max_tokens", "maximum output", "output tokens", "max_output_tokens")
        ):
            return None
        if not (
            match
            or isinstance(exc, ModelContextWindowExceededError)
            or any(
                t in message
                for t in (
                    "context length",
                    "maximum context",
                    "context window",
                    "exceed context limit",
                    "prompt is too long",
                    "input is too long",
                    "input token count exceeds",
                )
            )
        ):
            return None
    if match:
        n = (match[2] or match[3] or match[4] or match[5]).replace(",", "")
        if n and len(n) <= 10:
            kind = "total" if match[5] or (match[1] or "").startswith("context") else "input"
            return Refusal(kind, int(n) or None)
    return Refusal("total")


class TooLarge(Unavailable):
    def __init__(self, reason: Refusal):
        self.reason = reason
        super().__init__("Модель отклонила размер запроса.")


def explain(exc: Exception) -> str:
    code = getattr(exc, "status_code", None)
    if code in (401, 403):
        return "Доступ отклонён. Проверьте авторизацию профиля."
    if code == 429:
        return "Провайдер ограничил частоту или исчерпан лимит."
    if code == 404:
        return "Модель недоступна на этом маршруте."
    if code in (400, 422):
        return "Модель отклонила формат, инструменты или размер запроса."
    if isinstance(exc, (TimeoutError, httpx2.RequestError, ModelConnectionError)):
        return "Нет подтверждённого ответа модели. Проверьте соединение."
    if isinstance(exc, AmbiguousStream):
        return "Ошибка в потоке Codex. Команды из этого ответа не выполнены."
    return f"Ошибка модели ({type(exc).__name__})."


def cache_key(db: sqlite3.Connection, job: int) -> str | None:
    """Ключ беседы, у фона ключ плана. Адресат и тема из него не восстанавливаются."""
    row = db.execute(
        "SELECT installation,route,session,actor FROM memory_state,inbox WHERE id=?", (job,)
    ).fetchone()
    if not row:
        return None
    installation, route, session, actor = row
    # У каждого фонового запуска своя session, общий у них только план.
    scope = [route, actor] if actor == "background" else [route, session, actor]
    digest = hmac.digest(bytes.fromhex(installation), json.dumps(scope).encode(), "sha256")
    return str(UUID(bytes=digest[:16]))


@dataclass(frozen=True)
class Request:
    name: str
    direct: Direct
    store: Database
    settings: Settings
    job: int | None
    profile: str
    key: str | None = None

    async def request(
        self, messages: list[ModelMessage], tools: list[ToolDefinition]
    ) -> ModelResponse:
        number = await self.store.run(
            lambda db: reserve(db, self.settings, self.job, self.profile, self.name)
        )
        tracing.bill(self.store, number)
        if self.key and tools:
            # Только ход агента. SDK берёт из копии сообщения заголовки и prompt_cache_key.
            messages = [*messages[:-1], replace(messages[-1], conversation_id=self.key)]
        try:
            response = await self.direct.request(messages, tools)
        except asyncio.CancelledError:
            await self.store.run(
                lambda db: settle_cost(db, number, "unknown", None, error="Отмена")
            )
            raise
        except Exception as exc:  # noqa: BLE001 — SDK может включить токен в сообщение
            message = explain(exc)
            limit = refused(exc)
            denied = limit is not None or getattr(exc, "status_code", None) in (
                400,
                401,
                403,
                404,
                413,
                422,
                429,
            )
            await self.store.run(
                lambda db: settle_cost(
                    db,
                    number,
                    "rejected" if denied else "unknown",
                    0 if denied else None,
                    error=message,
                )
            )
            provider = self.name.partition(":")[0]
            if provider != "openai-codex" and getattr(exc, "status_code", None) == 401:
                await self.store.execute(
                    """INSERT INTO catalogs(provider,denied,error) VALUES (?,1,?)
                                          ON CONFLICT(provider) DO UPDATE SET denied=1,error=excluded.error""",
                    provider,
                    message,
                )
            if limit:
                raise TooLarge(limit) from None
            raise Unavailable(message) from None
        await self.store.run(lambda db: account(db, self.settings, number, self.name, response))
        return response


class Router(AsyncExitStack):
    """Совместное обновление OAuth в одном процессе. Модель фиксируется на запрос."""

    def __init__(self, settings: Settings, store: Database):
        super().__init__()
        self.settings = settings
        self.store = store
        self.lock = asyncio.Lock()
        self.codex: OpenAICodexProvider | None = None
        self.clients: dict[str, httpx2.AsyncClient] = {}
        self.models: dict[str, Direct] = {}

    async def select(
        self, job: int | None, profile: str = "chat", route: str | None = None
    ) -> Request:
        route = route or await self.store.run(lambda db: selected(db, self.settings, profile))
        if not route:
            raise Unavailable("Модель фона выключена.")
        provider, name = await self.store.run(lambda db: available(db, self.settings, route))
        async with self.lock:
            if route not in self.models:
                self.models[route] = await self._open(provider, name, route)
            model = self.models[route]
        key = None
        if provider == "openai-codex" and job is not None:
            key = await self.store.run(lambda db: cache_key(db, job))
        return Request(route, model, self.store, self.settings, job, profile, key)

    async def _open(self, provider: str, name: str, route: str) -> Direct:
        if provider == "openai-codex":
            if self.codex is None:
                source = CodexProfile(self.settings.home / "codex.json")
                try:
                    await source.load()
                except (ValueError, OSError) as exc:
                    raise Unavailable(
                        "Выполните ganesha login для отдельного профиля Codex."
                    ) from exc
                codex = OpenAICodexProvider(credential_source=source)
                await self.enter_async_context(isolate(codex.client))
                codex.client._client.event_hooks["request"].append(mark_sent)
                self.codex = codex
            return Direct(route, CodexModel(name, provider=self.codex), stream=True)
        if provider not in self.clients:
            self.clients[provider] = await self.enter_async_context(
                httpx2.AsyncClient(timeout=120, trust_env=False)
            )
        model = await asyncio.to_thread(
            paid_model, provider, name, self.settings.api_key(provider), self.clients[provider]
        )
        return Direct(route, model, max_tokens=self.settings.max_tokens)


async def probe(router: Router, route: str) -> str:
    """Синтетический ход без истории, доступа к файлам и внешних действий."""
    from secrets import token_hex

    from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart

    from .turns import arguments, problem

    if route not in {r.strip() for r in router.settings.live_tests.split(",")}:
        raise Unavailable("Для этой пробы нет разрешения в GANESHA_LIVE_TESTS.")
    model = await router.select(None, "live", route)
    tools = [
        ToolDefinition(
            name="read_sample",
            description="Получить короткое проверочное слово.",
            parameters_json_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        )
    ]
    messages: list[ModelMessage] = [
        ModelRequest(
            [
                UserPromptPart(
                    "Вызови read_sample без параметров один раз. В ответе напиши только полученное проверочное слово."
                )
            ]
        )
    ]
    response = await model.request(messages, tools)
    if problem(response) or len(response.tool_calls) != 1:
        raise Unavailable("Проба не пройдена. Нужен один завершённый вызов.")
    call = response.tool_calls[0]
    if call.tool_name != "read_sample" or arguments(call):
        raise Unavailable("Неподходящий вызов в пробе.")
    word = token_hex(5)
    messages.extend(
        [response, ModelRequest([ToolReturnPart(call.tool_name, word, call.tool_call_id)])]
    )
    answer = await model.request(messages, tools)
    if problem(answer) or answer.tool_calls or (answer.text or "").strip() != word:
        raise Unavailable("Модель не вернула результат инструмента.")
    await router.store.execute(
        """INSERT INTO probes(model,operation) VALUES (?,'chat')
        ON CONFLICT(model,operation) DO UPDATE SET checked=unixepoch()""",
        route,
    )
    return f"{route} · вызов инструмента и ответ проверены"

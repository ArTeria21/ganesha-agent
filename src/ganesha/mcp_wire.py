"""Одна короткая сессия MCP. До вызова сверяем именно то, что предложил этот сервер."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from typing import TYPE_CHECKING, Any

import httpx2
from pydantic import BaseModel, ConfigDict

from . import public_web, sandbox
from .config import Settings
from .packages import Files
from .recall import text
from .tools import Rejected, ToolFailure

if TYPE_CHECKING:
    from mcp import Client

LIMIT = 1_000_000
CHANGED = "Каталог MCP изменился. Подключение выключено, нужно явное обновление."
type Catalog = dict[str, dict[str, Any]]


class Connection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: str
    credential: str = ""
    ref: str = ""
    files: Files = {}
    script: str = ""
    args: list[str] = []


def credential(settings: Settings, url: str) -> str:
    token = settings.mcp_tokens.get(url)
    return sha256(token.get_secret_value().encode()).hexdigest() if token else ""


def endpoint(value: str) -> httpx2.URL:
    site = public_web.public_url(value)
    if site.scheme != "https" or site.query or site.fragment or str(site) != value:
        raise ValueError("Нужен точный публичный адрес MCP по HTTPS без параметров и ключей.")
    return site


def prepare() -> None:
    # Первый импорт SDK и валидатора тяжёлый. Не задерживаем другие беседы.
    import jsonschema  # noqa: F401
    import mcp.client.stdio
    import mcp.client.streamable_http  # noqa: F401

    # Библиотека пишет в лог session ID и необработанные данные сервера.
    logger = logging.getLogger("mcp")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    logger.propagate = False


@asynccontextmanager
async def session(settings: Settings, server: Connection) -> AsyncIterator[tuple[Client, str]]:
    await asyncio.to_thread(prepare)
    from mcp import Client, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client

    token = ""
    async with AsyncExitStack() as stack:
        if server.script:
            argv = await stack.enter_async_context(
                sandbox.package(settings, server.files, server.script, server.args)
            )
            options = StdioServerParameters(
                command=argv[0],
                args=argv[1:],
                cwd="/tmp",
                encoding_error_handler="strict",
                env={
                    "HOME": "/tmp",
                    "PATH": os.defpath,
                    "LOGNAME": "agent",
                    "USER": "agent",
                    "TERM": "dumb",
                    "SHELL": "/bin/sh",
                },
            )
            errors = stack.enter_context(await asyncio.to_thread(open, os.devnull, "w"))
            link = stdio_client(options, errlog=errors)
        else:
            site = endpoint(server.url)
            profile = settings.mcp_tokens.get(server.url)
            if credential(settings, server.url) != server.credential:
                raise Rejected("Изменился доступ MCP. Попроси владельца обновить подключение.")
            token = profile.get_secret_value() if profile else ""
            http = await stack.enter_async_context(
                httpx2.AsyncClient(
                    transport=public_web.Pinned(site, await public_web.destination(site), token),
                    trust_env=False,
                    follow_redirects=False,
                    timeout=12,
                )
            )
            link = streamable_http_client(server.url, http_client=http, max_sse_event_size=LIMIT)
        client = await stack.enter_async_context(
            Client(
                link, mode="auto", cache=None, validate_tool_results=False, read_timeout_seconds=14
            )
        )
        yield client, token


class UnsupportedSchema(ValueError):
    """Только локальная причина отказа, без фрагментов ответа сервера."""


def validate_schema(spec: dict[str, Any]) -> None:
    from jsonschema import Draft202012Validator

    def plain(data: object, depth: int) -> None:
        if depth > 12:
            raise UnsupportedSchema("глубина схемы больше 12")
        if isinstance(data, dict):
            for key in ("$ref", "$dynamicRef", "$id", "$recursiveRef", "patternProperties"):
                if key in data:
                    raise UnsupportedSchema(f"не поддерживается {key}")
            # Один класс символов с якорями. Проверка строки линейна, даже при отказе.
            if "pattern" in data:
                pattern = data["pattern"]
                if not isinstance(pattern, str) or not re.fullmatch(
                    r"\^\[[a-zA-Z0-9._ -]{1,128}\][+*?]?\$", pattern
                ):
                    raise UnsupportedSchema(
                        "неподдерживаемый pattern, нужен один класс символов с ^ и $"
                    )
            for key, value in data.items():
                if key in ("properties", "$defs", "dependentSchemas") and isinstance(value, dict):
                    for schema in value.values():
                        plain(schema, depth + 1)
                else:
                    plain(value, depth + 1)
        if isinstance(data, list):
            for value in data:
                plain(value, depth + 1)

    if spec.get("type") != "object":
        raise UnsupportedSchema("нужен объект верхнего уровня")
    plain(spec, 0)
    Draft202012Validator.check_schema(spec)


def check_schema(tools: Catalog) -> None:
    from jsonschema.exceptions import SchemaError

    for name, item in tools.items():
        for field in ("inputSchema", "outputSchema"):
            if field == "outputSchema" and field not in item:
                continue
            try:
                validate_schema(item[field])
            except SchemaError:
                raise Rejected(f"MCP {name} · {field} · некорректная JSON Schema.") from None
            except UnsupportedSchema as exc:
                raise Rejected(f"MCP {name} · {field} · {exc}.") from None


async def inventory(client: Client, secret: str) -> Catalog:
    tools: Catalog = {}
    cursors: set[str] = set()
    cursor = None
    while True:
        page = await client.list_tools(cursor=cursor)
        for t in page.tools:
            if (
                not re.fullmatch(r"[a-zA-Z0-9._-]{1,60}", t.name)
                or t.name in tools
                or len(tools) >= 64
            ):
                raise Rejected("Нужны уникальные имена и не более 64 инструментов на MCP-сервер.")
            tools[t.name] = t.model_dump(mode="json", by_alias=True, exclude_none=True)
        raw = text(tools)
        if len(raw.encode()) > 128_000 or (secret and secret in raw):
            raise Rejected("Список MCP слишком велик или содержит ключ подключения.")
        cursor = page.next_cursor
        if cursor is None:
            break
        if not cursor or cursor in cursors or len(cursors) >= 31:
            raise Rejected("Не удалось прочитать все страницы каталога MCP.")
        cursors.add(cursor)
    if not tools:
        raise Rejected("Сервер не предоставил инструменты.")
    return tools


def fingerprint(protocol: str, tools: Catalog) -> str:
    return sha256(
        json.dumps([protocol, tools], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def failure(exc: Exception, stage: str) -> Rejected:
    # AnyIO может завернуть прикладной отказ в несколько ExceptionGroup.
    while isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    if isinstance(exc, Rejected):
        return exc
    reason = (
        "истекло время ожидания"
        if isinstance(exc, (TimeoutError, httpx2.TimeoutException))
        else "сбой"
    )
    return Rejected(f"MCP · {stage} · {reason}. Инструмент не вызывался.")


async def discover(settings: Settings, server: Connection) -> tuple[str, Catalog]:
    stage = "открытие сессии"
    try:
        async with asyncio.timeout(35), session(settings, server) as (client, secret):
            stage = "чтение tools/list"
            catalog = await inventory(client, secret)
            stage = "проверка схем"
            await asyncio.to_thread(check_schema, catalog)
            stage = "закрытие сессии"
            return str(client.protocol_version), catalog
    except Exception as exc:  # noqa: BLE001 — SDK и транспорт не поставляют текст в чат
        raise failure(exc, stage) from None


def valid(schema: dict[str, Any], value: Any) -> bool:
    from jsonschema import Draft202012Validator

    return Draft202012Validator(schema).is_valid(value)


async def call(
    settings: Settings,
    server: Connection,
    expected: str,
    name: str,
    args: dict[str, Any],
    authorize: Callable[[bool], Awaitable[None]],
) -> str:
    sent = False
    stage = "открытие сессии"
    try:
        async with asyncio.timeout(40), session(settings, server) as (client, secret):
            stage = "чтение tools/list"
            tools = await inventory(client, secret)
            stage = "сверка каталога и аргументов"
            changed = fingerprint(str(client.protocol_version), tools) != expected
            if changed:
                await authorize(False)
                raise Rejected(CHANGED)
            entry = tools[name]
            if not await asyncio.to_thread(valid, entry["inputSchema"], args):
                raise Rejected("Проверь аргументы по схеме выбранного инструмента MCP.")
            await authorize(True)
            sent = True
            # Client.call_tool повторяет вызов после HEADER_MISMATCH. Используем сессию напрямую.
            result = await client.session.call_tool(name, args)
            structured = result.structured_content
            values = [part.text for part in result.content if part.type == "text"]
            error = result.is_error
            if (
                not error
                and "outputSchema" in entry
                and not await asyncio.to_thread(valid, entry["outputSchema"], structured)
            ):
                raise ValueError
            if not values and structured is None and not error:
                raise ValueError
            payload = text({"text": values, "structured": structured})
            if secret and secret in payload:
                raise ValueError
    except Exception as exc:  # noqa: BLE001 — не раскрываем исключения транспорта
        if sent:
            raise ToolFailure(
                "Не удалось получить подтверждённый ответ MCP. Вызов не повторялся."
            ) from None
        raise failure(exc, stage) from None
    if error:
        raise ToolFailure("Ошибка инструмента MCP. Внешние данные · " + payload[:1200])
    return text({"tool": name, "external": payload[:24000], "length": len(payload)})

"""Собрать все страницы профиля и заменить только полный снимок."""

import asyncio
import sqlite3
from functools import partial
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx2
from pydantic import BaseModel

from .codex_cli import app_server, occupied
from .config import Settings
from .db import Database
from .routing import PROVIDERS, split_model

OPENROUTER = "https://openrouter.ai/api/v1"
URLS = {
    "google": "https://generativelanguage.googleapis.com/v1beta/models",
    "openai": "https://api.openai.com/v1/models",
    "anthropic": "https://api.anthropic.com/v1/models",
    "openrouter": OPENROUTER + "/models",
}


class Entry(BaseModel):
    model: str
    operation: str = "chat"
    visible: bool | None = None
    inputs: list[str] | None = None
    outputs: list[str] | None = None
    tools: bool | None = None
    context: int | None = None
    output_limit: int | None = None
    pricing: dict[str, Any] | None = None
    efforts: list[str] | None = None


async def codex_models(settings: Settings) -> list[Entry]:
    entries = []
    seen = set()
    async with app_server(settings) as server:
        await server.call("account/read", {"refreshToken": False})
        cursor = None
        while True:
            page = await server.call(
                "model/list", {"cursor": cursor, "limit": 100, "includeHidden": True}
            )
            for row in page["data"]:
                if not row.get("hidden"):
                    entries.append(
                        Entry(
                            model=row["id"],
                            inputs=row.get("inputModalities"),
                            efforts=[
                                v["reasoningEffort"]
                                for v in row.get("supportedReasoningEfforts", [])
                            ],
                        )
                    )
            cursor = page.get("nextCursor")
            if not cursor:
                return entries
            if cursor in seen:
                raise ValueError("Повтор страницы CLI")
            seen.add(cursor)


async def pages(
    client: httpx2.AsyncClient, provider: str, url: str, headers: dict[str, str]
) -> list[dict[str, Any]]:
    rows = []
    initial = urlsplit(url)
    seen = set()
    while True:
        if url in seen or urlsplit(url)[:3] != initial[:3]:
            raise ValueError("Адрес страницы каталога")
        seen.add(url)
        response = await client.get(url, headers=headers, follow_redirects=False)
        response.raise_for_status()
        data = response.json()
        page = data["models" if provider == "google" else "data"]
        if not isinstance(page, list) or not page:
            raise ValueError("Пустая страница каталога")
        rows.extend(page)
        if provider == "google" and data.get("nextPageToken"):
            url = str(httpx2.URL(initial.geturl(), params={"pageToken": data["nextPageToken"]}))
        elif data.get("has_more"):
            url = str(httpx2.URL(initial.geturl(), params={"after_id": data["last_id"]}))
        elif link := (data.get("links") or {}).get("next"):
            url = urljoin(url, link)
        else:
            if data.get("total_count", len(rows)) != len(rows):
                raise ValueError("Не все модели получены")
            return rows


def router_entry(row: dict[str, Any], operation: str, visible: bool | None) -> Entry:
    arch = row["architecture"]
    outputs = arch.get("output_modalities")
    if operation == "chat" and outputs and "text" not in outputs:
        operation = "other"
    return Entry(
        model=row["id"],
        operation=operation,
        visible=visible,
        inputs=arch.get("input_modalities"),
        outputs=outputs,
        tools="tools" in row["supported_parameters"] if "supported_parameters" in row else None,
        context=row.get("context_length"),
        pricing=row.get("pricing"),
    )


async def api_models(client: httpx2.AsyncClient, provider: str, key: str | None) -> list[Entry]:
    base = URLS[provider]
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if provider == "openrouter":
        public = await pages(client, provider, base, {})
        allowed = None
        if key:
            personal = await pages(client, provider, base + "/user", headers)
            allowed = {m["id"] for m in personal}
            public = list({m["id"]: m for m in public + personal}.values())
        images = await pages(client, provider, OPENROUTER + "/images/models", {})
        return [
            router_entry(m, "chat", m["id"] in allowed if allowed is not None else None)
            for m in public
        ] + [router_entry(m, "image", None) for m in images]
    if not key:
        raise ValueError("Нет ключа")
    if provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif provider == "google":
        headers = {"x-goog-api-key": key}
    rows = await pages(client, provider, base, headers)
    if provider == "google":
        return [
            Entry(
                model=r["name"].removeprefix("models/"),
                visible=True,
                operation="chat"
                if "generateContent" in r.get("supportedGenerationMethods", [])
                else "other",
                context=r.get("inputTokenLimit"),
                output_limit=r.get("outputTokenLimit"),
            )
            for r in rows
        ]
    operation = "unknown" if provider == "openai" else "chat"
    return [
        Entry(
            model=r["id"],
            operation=operation,
            visible=True,
            context=r.get("max_input_tokens"),
            output_limit=r.get("max_output_tokens"),
        )
        for r in rows
    ]


def publish(db: sqlite3.Connection, provider: str, entries: list[Entry]) -> None:
    if not entries:
        raise ValueError("Пустой каталог")
    db.execute(
        """INSERT INTO catalogs(provider,updated) VALUES (?,unixepoch())
         ON CONFLICT(provider) DO UPDATE SET updated=unixepoch(),denied=0,error=NULL""",
        (provider,),
    )
    db.execute("DELETE FROM models WHERE provider=?", (provider,))
    for row in entries:
        split_model(f"{provider}:{row.model}")
        db.execute(
            "INSERT INTO models VALUES (?,?,?,?)",
            (provider, row.model, row.operation, row.model_dump_json(exclude_none=True)),
        )


async def refresh(store: Database, settings: Settings, provider: str) -> str:
    try:
        async with asyncio.timeout(40):
            if provider == "openai-codex":
                async with store.cli:
                    if await occupied(store):
                        return "Профиль CLI занят. Повторите обновление после остановки процесса."
                    rows = await codex_models(settings)
            else:
                key = (
                    settings.api_key(provider)
                    if provider != "openrouter" or settings.openrouter_api_key
                    else None
                )
                async with httpx2.AsyncClient(timeout=15, trust_env=False) as client:
                    rows = await api_models(client, provider, key)
        await store.run(partial(publish, provider=provider, entries=rows))
        return f"{provider} · получено {len(rows)}"
    except (
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        OSError,
        TimeoutError,
        RuntimeError,
        httpx2.HTTPError,
        sqlite3.IntegrityError,
    ) as exc:
        denied = isinstance(exc, httpx2.HTTPStatusError) and exc.response.status_code in (401, 403)
        failure = (
            "доступ отклонён"
            if denied
            else (
                "нет Codex CLI, доступен ручной ID"
                if isinstance(exc, FileNotFoundError)
                else f"не обновлён ({type(exc).__name__})"
            )
        )
        await store.execute(
            """INSERT INTO catalogs(provider,error,denied) VALUES (?,?,?)
               ON CONFLICT(provider) DO UPDATE SET error=excluded.error,denied=max(denied,excluded.denied)""",
            provider,
            failure,
            int(denied),
        )
        return provider + " · " + failure


def configured(settings: Settings) -> list[str]:
    return [
        p
        for p in PROVIDERS
        if p in ("openai-codex", "openrouter") or getattr(settings, p + "_api_key")
    ]


async def refresh_all(store: Database, settings: Settings) -> list[str]:
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(refresh(store, settings, p)) for p in configured(settings)]
    return [t.result() for t in tasks]


async def catalogs(store: Database, settings: Settings) -> None:
    """Первый запуск и явный запрос. Плановые обновления используют тот же refresh_all."""
    first = True
    while True:
        changed = store.changed
        if first or await store.rows("SELECT 1 FROM catalogs WHERE requested LIMIT 1"):
            first = False
            await store.execute("UPDATE catalogs SET requested=0 WHERE requested")
            await refresh_all(store, settings)
            continue
        await changed.wait()

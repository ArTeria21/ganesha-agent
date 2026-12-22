"""Профили Google. Секреты остаются между приложением, OAuth и выбранным API."""

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal
from urllib.parse import quote

import httpx2

from . import google_auth as auth
from .config import Settings
from .db import Database
from .tools import Context, Tool, ToolFailure

GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me/"
CALENDAR = "https://www.googleapis.com/calendar/v3/"
REVOKE = "https://oauth2.googleapis.com/revoke"
DISCONNECT = re.compile(r"/disconnect ([0-9a-f]{24})")
Data = dict[str, Any]


def part(value: str) -> str:
    if not value or value in {".", ".."} or any(ord(char) < 32 for char in value):
        raise ToolFailure("Укажите точный идентификатор объекта.")
    return quote(value, safe="")


def transport() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(trust_env=False, timeout=30, follow_redirects=False)


def profile_id(path: Path) -> str:
    return path.stem.removeprefix("profile-")


def choose(home: Path, ref: str) -> tuple[Path, auth.Account]:
    found = auth.accounts(home)
    if not found:
        raise ToolFailure("Нет профиля Google. Для подключения используй connect_google.")
    candidates = [
        (path, account)
        for path, account in found.items()
        if not ref or ref.casefold() in {profile_id(path), account.email.casefold()}
    ]
    if len(candidates) != 1:
        raise ToolFailure("Уточни аккаунт по списку google_accounts. Не выбирай за владельца.")
    return candidates[0]


def client_for(settings: Settings, account: auth.Account) -> str:
    if settings.google_client_id == account.client_id and settings.google_client_secret:
        return settings.google_client_secret.get_secret_value()
    try:
        local = auth.desktop(settings.home, None)["installed"]
        if account.client_id == local["client_id"]:
            return str(local["client_secret"])
    except (OSError, ValueError):
        pass
    raise ToolFailure("Недоступен клиент Google для этого подключения. Нужен повторный вход.")


class Inconclusive(ToolFailure):
    """Нет ответа об авторизации. Не переотправлять уже начатый запрос."""


class RetryLater(ToolFailure):
    """Сервер временно недоступен. Не означает, что владелец потерял доступ."""


async def refresh(
    http: httpx2.AsyncClient, settings: Settings, account: auth.Account
) -> auth.Account:
    secret = await asyncio.to_thread(client_for, settings, account)
    try:
        response = await http.post(
            auth.TOKEN,
            data={
                "grant_type": "refresh_token",
                "client_id": account.client_id,
                "client_secret": secret,
                "refresh_token": account.refresh_token,
            },
        )
        if response.status_code == 429 or response.status_code >= 500:
            raise RetryLater("Сервер авторизации Google временно недоступен.")
        if response.status_code in (400, 401, 403):
            raise ToolFailure("Google отклонил обновление доступа. Нужен повторный вход.")
        response.raise_for_status()
        token = response.json()
        if "scope" in token and set(token["scope"].split()) != set(account.scope):
            raise ToolFailure("Права профиля изменились. Проверьте подключение Google.")
        if token.get("token_type", "").lower() != "bearer" or int(token["expires_in"]) <= 0:
            raise ValueError
        updated = auth.Account.model_validate(
            account.model_dump()
            | {
                "access_token": token["access_token"],
                "refresh_token": token.get("refresh_token", account.refresh_token),
                "expires_at": int(time.time()) + int(token["expires_in"]),
            }
        )
    except (httpx2.ConnectError, httpx2.ConnectTimeout):
        raise RetryLater("Нет соединения с сервером авторизации Google.") from None
    except (httpx2.HTTPError, KeyError, ValueError, TypeError, AttributeError):
        raise Inconclusive(
            "Не удалось проверить доступ Google. Повторите проверку позже."
        ) from None
    return updated


class ApiError(ToolFailure):
    def __init__(self, status: int):
        self.status = status
        detail = {
            401: "Нужен повторный вход.",
            403: "Проверьте права профиля.",
            404: "Объект не найден в выбранном аккаунте.",
            412: "Объект изменился. Сначала перечитайте его.",
            429: "Лимит запросов.",
        }.get(status, "Проверьте запрос и подключение.")
        super().__init__(f"Google HTTP {status}. {detail}")


def check_connected(db: sqlite3.Connection, profile: str) -> None:
    if db.execute(
        """SELECT 1 FROM inbox WHERE actor='control' AND status='queued'
           AND json_extract(payload,'$.text')=? LIMIT 1""",
        ("/disconnect " + profile,),
    ).fetchone():
        raise ToolFailure("Владелец отключает этот профиль Google.")


@dataclass
class Session:
    store: Database
    http: httpx2.AsyncClient
    profile: str
    account: auth.Account = field(repr=False)

    async def get(self, url: str, **params: str | int) -> Data:
        if not url.startswith((GMAIL, CALENDAR)):
            raise ValueError
        await self.store.run(lambda db: check_connected(db, self.profile))
        headers = {"Authorization": "Bearer " + self.account.access_token}
        response = await self.http.get(url, params=params, headers=headers)
        if response.status_code != 200:
            raise ApiError(response.status_code)
        data = response.json()
        if not isinstance(data, dict) or "error" in data:
            raise ToolFailure("Google вернул неполные данные.")
        return data


def clear_alert(db: sqlite3.Connection, profile: str) -> None:
    """Закрыть инцидент при восстановлении доступа, включая ручную диагностику."""
    db.execute(
        """UPDATE outbox SET state='cancelled' WHERE state='pending' AND
                  job IN (SELECT job FROM runs WHERE alert_profile=?)""",
        (profile,),
    )
    db.execute("UPDATE runs SET alert_profile=NULL WHERE alert_profile=?", (profile,))


@asynccontextmanager
async def session(
    settings: Settings, store: Database, ref: str, scopes: set[str], *, check: bool = False
) -> AsyncIterator[Session]:
    path, known = await asyncio.to_thread(choose, settings.home, ref)
    async with store.credentials[known.sub]:
        # Отключение, перевход или обновление могли закончиться во время ожидания.
        key = profile_id(path)
        _, account = await asyncio.to_thread(choose, settings.home, key)
        if account.sub != known.sub or not scopes.issubset(account.granted()):
            raise ToolFailure("Не хватает прав Google. Объясни нужный доступ и предложи вход.")
        async with transport() as http:
            if check or account.expires_at <= time.time() + 60:
                await store.run(lambda db: check_connected(db, key))
                account = await refresh(http, settings, account)
                await store.run(lambda db: auth.save(settings.home, account))
                await store.run(lambda db: clear_alert(db, key))
            yield Session(store, http, key, account)


async def disconnect(store: Database, settings: Settings, key: str) -> str:
    """Вызывается только командой владельца. Сначала закрываем локальный доступ."""
    try:
        path, account = await asyncio.to_thread(choose, settings.home, key)
        if key != profile_id(path):
            raise ToolFailure
        async with store.credentials[account.sub]:
            _, account = await asyncio.to_thread(choose, settings.home, key)
            from .google_login import invalidate

            def remove(db: sqlite3.Connection) -> None:
                invalidate(db, account.email)
                path.unlink(missing_ok=True)

            await store.run(remove)
            try:
                async with transport() as http:
                    result = await http.post(REVOKE, data={"token": account.refresh_token})
                if result.status_code == 200:
                    return "Профиль отключён. Google подтвердил отзыв доступа."
            except httpx2.HTTPError:
                pass
            return "Профиль отключён локально. Отзыв не подтверждён, проверьте доступ в Google."
    except ToolFailure:
        return "Такой профиль недоступен. Проверьте отзыв в Google."


async def check_access(settings: Settings, store: Database, profile: str) -> str:
    async with session(settings, store, profile, set(), check=True):
        return "Проверка доступа Google прошла. Письма и события не запрашивались."


class AccountRead(Tool):
    effect: ClassVar[Literal["read", "write"]] = "read"
    account: str = ""


class Accounts(AccountRead):
    """Профили и права Google. check=true обновляет указанный доступ без чтения почты и событий."""

    name = "google_accounts"
    check: bool = False

    async def execute(self, ctx: Context) -> str:
        if ctx.message.actor != "owner":
            raise ToolFailure("Профили доступны владельцу.")
        if self.check:
            return await check_access(ctx.settings, ctx.store, self.account)
        found = await asyncio.to_thread(auth.accounts, ctx.settings.home)
        return json.dumps(
            [
                {"id": profile_id(p), "email": a.email, "access": a.access()}
                for p, a in found.items()
            ],
            ensure_ascii=False,
        )

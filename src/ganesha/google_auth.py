"""Google OAuth Desktop. Для входа достаточно профиля и согласия на чтение."""

import asyncio
import json
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aiohttp import web
from google_auth_oauthlib.flow import Flow  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field

from .files import atomic_write, checksum, read_regular
from .installation import private_bytes
from .json_data import json_object

AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN = "https://oauth2.googleapis.com/token"
IDENTITY = "https://openidconnect.googleapis.com/v1/userinfo"
SCOPE = "https://www.googleapis.com/auth/"
BASIC = {"openid", SCOPE + "userinfo.email"}
GMAIL = SCOPE + "gmail.readonly"
CALENDARS = SCOPE + "calendar.calendarlist.readonly"
EVENTS = SCOPE + "calendar.events.readonly"
READ = BASIC | {GMAIL, CALENDARS, EVENTS}
CALLBACK = "/oauth/google"


class Account(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True, strict=True, extra="forbid")
    sub: str = Field(min_length=1, repr=False)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+$", repr=False)
    scope: list[str]
    refresh_token: str = Field(min_length=1, repr=False)
    access_token: str = Field(min_length=1, repr=False)
    expires_at: int
    client_id: str = Field(min_length=1, repr=False)

    def access(self) -> str:
        items = []
        if GMAIL in self.scope:
            items.append("Gmail")
        if CALENDARS in self.scope and EVENTS in self.scope:
            items.append("Календарь")
        return " и ".join(items) or "нет доступа для чтения"


def accounts(home: Path) -> dict[Path, Account]:
    folder = home / "google"
    if folder.is_symlink():
        raise PermissionError("Папка Google не может быть ссылкой")
    return {
        path: Account.model_validate_json(private_bytes(path))
        for path in sorted(folder.glob("profile-*.json"))
    }


def save(
    home: Path,
    account: Account,
    *,
    client: dict[str, Any] | None = None,
    replace_client: bool = False,
) -> None:
    folder = home / "google"
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise PermissionError("Нужна приватная папка Google")
    target = folder / "client.json"
    if client is not None and not target.exists():
        atomic_write(target, json.dumps(client).encode())
    for path, existing in accounts(home).items():
        if existing.sub == account.sub:
            if (not replace_client and existing.client_id != account.client_id) or set(
                existing.scope
            ) - set(account.scope):
                raise ValueError("Другой клиент или потеря прав. Существующий профиль сохранён.")
            atomic_write(path, account.model_dump_json().encode(), previous=checksum(path))
            return
    path = home / "google" / f"profile-{secrets.token_hex(12)}.json"
    atomic_write(path, account.model_dump_json().encode())


def desktop(home: Path, source: Path | None) -> dict[str, Any]:
    folder = home / "google"
    target = folder / "client.json"
    if target.exists() or target.is_symlink():
        data = private_bytes(target)
    else:
        if source is None:
            raise FileNotFoundError("Нужен JSON приложения Desktop из Google Cloud")
        path = source.expanduser().absolute()
        data = read_regular(path.parent.resolve(strict=True) / path.name, 16384)
    item = json_object(data.decode("utf-8")).get("installed")
    if not (
        isinstance(item, dict)
        and isinstance(item.get("client_id"), str)
        and item["client_id"].endswith(".apps.googleusercontent.com")
        and isinstance(item.get("client_secret"), str)
        and item["client_secret"]
    ):
        raise ValueError("Ожидается клиент Google Desktop")
    return {
        "installed": {
            "client_id": item["client_id"],
            "client_secret": item["client_secret"],
            "auth_uri": AUTH,
            "token_uri": TOKEN,
            "redirect_uris": ["http://localhost"],
        }
    }


def oauth(
    config: dict[str, Any], redirect: str, scopes: set[str], *, verifier: str | None = None
) -> Flow:
    flow = Flow.from_client_config(
        config,
        scopes=sorted(scopes),
        redirect_uri=redirect,
        autogenerate_code_verifier=verifier is None,
        code_verifier=verifier,
    )
    flow.oauth2session.trust_env = False
    # fetch_token передаёт неизвестные параметры в форму, а не HTTP-клиенту.
    flow.oauth2session.max_redirects = 0
    return flow


def authorize(config: dict[str, Any], redirect: str, scopes: set[str]) -> tuple[Flow, str, str]:
    flow = oauth(config, redirect, scopes)
    url, state = flow.authorization_url(access_type="offline", prompt="select_account consent")
    if not url.startswith(AUTH + "?") or not state:
        raise ValueError("Некорректная ссылка входа")
    return flow, url, state


def exchange(flow: Flow, code: str, scopes: set[str]) -> Account:
    token = flow.fetch_token(code=code, timeout=25, include_client_id=True)
    granted = set(token.get("scope") or ())
    if granted != scopes or not token.get("refresh_token"):
        raise ValueError("Google не выдал запрошенные права и постоянный доступ")
    response = flow.oauth2session.get(IDENTITY, timeout=20, allow_redirects=False)
    if response.status_code != 200:
        raise PermissionError("Не удалось проверить аккаунт")
    profile = response.json()
    if profile.get("email_verified") is not True:
        raise PermissionError("Google не подтвердил адрес")
    return Account(
        sub=profile["sub"],
        email=profile["email"],
        scope=sorted(granted),
        refresh_token=token["refresh_token"],
        access_token=token["access_token"],
        expires_at=int(token["expires_at"]),
        client_id=flow.client_config["client_id"],
    )


async def desktop_login(home: Path, source: Path | None, show: Callable[[str], None]) -> Account:
    """Однократная локальная ссылка. Никаких кодов в командной строке и журнале."""
    config = await asyncio.to_thread(desktop, home, source)
    code = asyncio.get_running_loop().create_future()
    start = "/login/" + secrets.token_urlsafe(24)
    headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
    deadline = time.monotonic() + 600
    host = url = state = ""

    async def serve(request: web.Request) -> web.Response:
        if request.host != host or not state or code.done() or time.monotonic() >= deadline:
            return web.Response(status=404)
        if request.path == start:
            return web.Response(status=302, headers=headers | {"Location": url})
        if request.path != CALLBACK or request.query.getall("state", []) != [state]:
            return web.Response(status=400)
        values = request.query.getall("code", [])
        code.set_result(values[0] if len(values) == 1 and "error" not in request.query else "")
        return web.Response(
            text="Ganesha · Вернитесь в терминал, чтобы проверить результат входа.",
            headers=headers,
        )

    app = web.Application()
    app.router.add_get("/{path:.*}", serve, allow_head=False)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=2)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host = f"127.0.0.1:{runner.addresses[0][1]}"
        base = f"http://{host}"
        flow, url, state = authorize(config, base + CALLBACK, READ)
        show(base + start)
        async with asyncio.timeout(600):
            value = await code
    finally:
        await runner.cleanup()
    if not value:
        raise PermissionError("Вход отменён")
    account = await asyncio.to_thread(exchange, flow, value, READ)
    await asyncio.to_thread(save, home, account, client=config)
    return account

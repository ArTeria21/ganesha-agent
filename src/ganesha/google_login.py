"""Вход из лички. Только одноразовая кнопка получает ссылку, модель видит итог."""

import asyncio
import re
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, ClassVar, Literal
from urllib.parse import urlsplit

from aiohttp import web

from . import google_auth as auth
from .config import Settings
from .db import Database
from .inbox import Input, insert
from .tools import Context, ToolFailure, TransactionTool
from .work import finish

LOCAL = (
    "Для входа на компьютере откройте ganesha setup → Входы и проверка доступа → Google. "
    "Для входа по ссылке из Telegram нужен Web-клиент Google с настроенным HTTPS callback. "
    "Не присылайте коды, ключи или ссылки с кодом."
)


def application(s: Settings) -> dict[str, Any]:
    if not (s.google_client_id and s.google_client_secret and s.google_redirect_uri):
        raise ToolFailure(LOCAL)
    url = urlsplit(s.google_redirect_uri)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.path != auth.CALLBACK
        or url.query
        or url.fragment
    ):
        raise ToolFailure("Нужен адрес https://ваш-домен/oauth/google для Web-клиента Google.")
    return {
        "web": {
            "client_id": s.google_client_id,
            "client_secret": s.google_client_secret.get_secret_value(),
            "auth_uri": auth.AUTH,
            "token_uri": auth.TOKEN,
            "redirect_uris": [s.google_redirect_uri],
        }
    }


def pending(db: sqlite3.Connection) -> bool:
    return bool(db.execute("SELECT 1 FROM sqlite_temp_schema WHERE name='google_login'").fetchone())


def invalidate(db: sqlite3.Connection, email: str) -> None:
    if pending(db):
        db.execute("DELETE FROM google_login WHERE email IN ('',?)", (email.casefold(),))


def link(db: sqlite3.Connection, job: int) -> str | None:
    if pending(db):
        row = db.execute(
            "SELECT url FROM google_login WHERE job=? AND expires>unixepoch() AND used=0", (job,)
        ).fetchone()
        if row:
            return str(row[0])
    return None


class Connect(TransactionTool):
    """Дать ссылку Google. По умолчанию чтение. По явной просьбе добавь send, drafts (включает отправку) или events для изменения событий. Для перевхода укажи email."""

    name = "connect_google"
    # Ссылка живёт только до отмены задания. Её нельзя перенести в новое.
    effect: ClassVar[Literal["read", "write"]] = "read"
    service: Literal["gmail", "calendar", "both"]
    email: str = ""
    access: Literal["read", "send", "drafts", "events"] = "read"

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        if ctx.message.actor != "owner":
            raise ToolFailure("Только владелец может подключить Google.")
        config = application(ctx.settings)
        redirect = ctx.settings.google_redirect_uri
        if not (
            redirect
            and pending(db)
            and db.execute(
                """SELECT 1 FROM inbox i JOIN routes r USING(route) JOIN telegram t
               WHERE i.id=? AND i.actor='owner' AND i.generation=r.generation AND i.stop IS NULL
               AND i.source='telegram:'||t.bot AND i.route LIKE i.source||':'||t.owner||':%'""",
                (ctx.job,),
            ).fetchone()
        ):
            raise ToolFailure(LOCAL)
        email = self.email.strip().casefold()
        if email and not re.fullmatch(r"[^@\s]+@[^@\s]+", email):
            raise ToolFailure("Укажите адрес аккаунта Google.")
        scopes = auth.BASIC.copy()
        if self.service != "calendar":
            scopes.add(auth.GMAIL)
        if self.service != "gmail":
            scopes.update({auth.CALENDARS, auth.EVENTS})
        if self.access in ("send", "drafts"):
            if auth.GMAIL not in scopes:
                raise ToolFailure("Запрошено почтовое разрешение без Gmail.")
            scopes.add(auth.SEND if self.access == "send" else auth.COMPOSE)
        if self.access == "events":
            if auth.EVENTS not in scopes:
                raise ToolFailure("Запрошено изменение событий без календаря.")
            scopes.add(auth.EDIT)
        try:
            known = auth.accounts(ctx.settings.home)
        except (OSError, ValueError):
            raise ToolFailure("Проверьте приватную папку профилей Google.") from None
        for account in known.values():
            if account.email.casefold() == email:
                scopes.update(account.scope)
        if auth.COMPOSE in scopes:
            scopes.discard(auth.SEND)
        if db.execute("SELECT 1 FROM outbox WHERE job=? AND kind='google'", (ctx.job,)).fetchone():
            raise ToolFailure("Для следующего подключения дождись отдельного запроса владельца.")
        flow, url, state = auth.authorize(config, redirect, scopes)
        db.execute("DELETE FROM google_login WHERE expires<=unixepoch() OR email=?", (email,))
        db.execute(
            """INSERT INTO google_login VALUES(?,?,?,?,?,?,unixepoch()+600,0)""",
            (ctx.job, state, url, flow.code_verifier, email, " ".join(sorted(scopes))),
        )
        granted = []
        if auth.GMAIL in scopes:
            granted.append("чтение Gmail")
        if auth.EVENTS in scopes:
            granted.append("чтение календарей и событий")
        granted.extend(label for scope, label in auth.RIGHTS.items() if scope in scopes)
        body = (
            f"Вход Google · {email or 'выберите новый аккаунт'}\n"
            f"Разрешения · проверка адреса, {', '.join(granted)}. "
            "Доступ сохраняется для следующих обращений. Вход не разрешает отправку "
            "и изменения. Ссылка действует 10 минут. Остановить · /stop"
        )
        db.execute(
            "INSERT INTO outbox(job,part,route,kind,body) VALUES(?,-2,?,'google',?)",
            (ctx.job, ctx.message.route, body),
        )
        return "Кнопка входа поставлена в очередь. Дождись входа и нового сообщения владельца."


def valid(db: sqlite3.Connection, state: str) -> sqlite3.Row | None:
    row: sqlite3.Row | None = db.execute(
        """SELECT g.*,i.route,i.session,i.generation FROM google_login g
           JOIN inbox i ON i.id=g.job JOIN routes r ON r.route=i.route
           JOIN outbox o ON o.job=i.id AND o.kind='google' AND o.state='sent'
           JOIN telegram t ON i.source='telegram:'||t.bot AND i.route LIKE i.source||':'||t.owner||':%'
           WHERE g.state=? AND g.expires>unixepoch() AND i.actor='owner'
             AND i.generation=r.generation AND i.session=r.session AND i.stop IS NULL
             AND i.status IN ('running','done')""",
        (state,),
    ).fetchone()
    return row


def claim(db: sqlite3.Connection, state: str) -> sqlite3.Row | None:
    row = valid(db, state)
    if row and not row["used"]:
        db.execute("UPDATE google_login SET used=1 WHERE state=?", (state,))
        return row
    return None


def conclude(
    db: sqlite3.Connection, settings: Settings, state: str, account: auth.Account | None
) -> str:
    row = valid(db, state)
    if not row:
        return "Вход больше не действует."
    db.execute("DELETE FROM google_login WHERE state=?", (state,))
    result = "Вход Google не завершён. Проверьте выбранный аккаунт и разрешения."
    if account:
        try:
            if row["email"] and account.email.casefold() != row["email"]:
                raise ValueError
            for old in auth.accounts(settings.home).values():
                if (
                    old.sub == account.sub or old.email.casefold() == account.email.casefold()
                ) and (not row["email"] or old.sub != account.sub):
                    raise ValueError
            auth.save(settings.home, account, replace_client=bool(row["email"]))
            result = (
                f"Google подключён · {account.email} · {account.access()}. "
                "Теперь можно вернуться к исходному вопросу."
            )
        except (OSError, ValueError):
            pass
    job, _ = insert(
        db,
        "google",
        Input(
            route=row["route"],
            actor="control",
            external_id=str(row["job"]),
            text="Результат входа Google",
        ),
    )
    db.execute(
        "UPDATE inbox SET session=?,generation=? WHERE id=?",
        (row["session"], row["generation"], job),
    )
    finish(db, job, "done", result)
    return result


async def callback(request: web.Request, store: Database, settings: Settings) -> web.Response:
    redirect = settings.google_redirect_uri or ""
    headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
    states = request.query.getall("state", [])
    if len(states) != 1 or request.host != urlsplit(redirect).netloc:
        return web.Response(status=400, headers=headers)
    state = states[0]
    row = await store.run(lambda db: claim(db, state))
    if not row:
        return web.Response(status=400, headers=headers, text="Ссылка не действует.")
    account = None
    codes = request.query.getall("code", [])
    if len(codes) == 1 and codes[0] and "error" not in request.query:
        try:
            scopes = set(row["scope"].split())
            flow = auth.oauth(application(settings), redirect, scopes, verifier=row["verifier"])
            account = await asyncio.to_thread(auth.exchange, flow, codes[0], scopes)
        except Exception:  # noqa: BLE001 — не выводить ответы OAuth и приватные адреса
            account = None
    if account:
        async with store.credentials[account.sub]:
            await store.run(lambda db: conclude(db, settings, state, account))
    else:
        await store.run(lambda db: conclude(db, settings, state, None))
    return web.Response(text="Вернитесь в Telegram для проверки результата.", headers=headers)


class GoogleConfigError(RuntimeError):
    pass


@asynccontextmanager
async def web_login(settings: Settings, store: Database) -> AsyncIterator[None]:
    if not settings.google_redirect_uri:
        yield
        return
    try:
        application(settings)
    except (ToolFailure, ValueError):
        raise GoogleConfigError(
            "Проверьте настройки Web-клиента Google и HTTPS callback."
        ) from None
    await store.execute("""CREATE TEMP TABLE google_login(
        job INTEGER PRIMARY KEY,state TEXT UNIQUE,url TEXT,verifier TEXT,
        email TEXT,scope TEXT,expires INTEGER,used INTEGER)""")

    async def handle(request: web.Request) -> web.Response:
        return await callback(request, store, settings)

    app = web.Application()
    app.router.add_get(auth.CALLBACK, handle, allow_head=False)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=5)
    try:
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", settings.google_port).start()
        except OSError:
            raise GoogleConfigError(
                f"Не удалось открыть порт Google {settings.google_port}. Проверьте GANESHA_GOOGLE_PORT."
            ) from None
        yield
    finally:
        await runner.cleanup()
        await store.execute("DROP TABLE IF EXISTS temp.google_login")

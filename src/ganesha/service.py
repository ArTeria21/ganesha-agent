"""Жизненным циклом получателя, исполнителей и доставки владеет служба."""

import asyncio
import os
import signal
import sqlite3
import sys
from dataclasses import replace
from functools import partial

from aiogram import Bot
from aiogram.exceptions import (
    AiogramError,
    ClientDecodeError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
    TelegramUnauthorizedError,
)

from . import a2a, a2a_server, memory_files, office, research, schedule, scheduler, telegram_update
from .artifacts import AttachFile
from .catalog import catalogs
from .coding import CODING_TOOLS
from .coding_worker import supervise
from .config import Settings
from .db import Database
from .delivery import sender
from .direct import Router
from .engine import Engine
from .google_api import DISCONNECT, disconnect
from .google_login import GoogleConfigError, web_login
from .inbox import Input
from .mcp_tools import MCP_TOOLS
from .media import OpenMedia, RememberVoice
from .media_api import GenerateImage
from .memory import MEMORY_TOOLS
from .skills import SKILL_TOOLS
from .telegram import Address, TelegramSession, download, identify, poll
from .tools import LOCAL_TOOLS, Tool
from .tracing import exporting
from .work import finish, recover


async def worker(engine: Engine, route: str) -> None:
    while True:
        event = engine.store.changed
        jobs = await engine.store.rows(
            """SELECT id,actor FROM inbox WHERE route=? AND status='queued'
               AND actor IN ('owner','control') ORDER BY id LIMIT 1""",
            route,
        )
        if jobs and jobs[0]["actor"] == "owner":
            await engine.run(jobs[0]["id"])
        else:
            await event.wait()


async def controls(store: Database, settings: Settings, address: Address) -> None:
    """Единственный исполнитель команд. Отзыв не ждёт завершения беседы."""
    while True:
        event = store.changed
        pending = await store.rows(
            """SELECT id,payload FROM inbox WHERE actor='control' AND status='queued'
               AND source=? AND route LIKE ? ORDER BY id LIMIT 1""",
            address.source,
            f"{address.source}:{address.owner}:%",
        )
        if not pending:
            await event.wait()
            continue
        job, raw = pending[0]
        item = Input.model_validate_json(raw)
        command = DISCONNECT.fullmatch(item.text)
        result = "Команда недоступна."
        if telegram_update.RELEASE.fullmatch(item.text):
            result = await telegram_update.release(store, settings, job, item)
        elif command:
            try:
                result = await disconnect(store, settings, command[1])
            except (OSError, ValueError):
                result = "Не удалось отключить Google. Проверьте локальный профиль."
        await store.run(partial(finish, job=job, state="done", answer=result))


async def serve(engine: Engine, bot: Bot, address: Address, username: str) -> None:
    engine = replace(engine, download=engine.download or partial(download, bot))
    store = engine.store
    store.retry_transient = True
    await store.run(recover)
    await store.run(telegram_update.recover)
    started = set()
    async with (
        exporting(engine.settings),
        web_login(engine.settings, store),
        a2a_server.listen(engine.settings, store, engine.model),
        asyncio.TaskGroup() as tasks,
    ):
        if isinstance(engine.model, Router):
            tasks.create_task(catalogs(store, engine.settings), name="catalogs")
        tasks.create_task(memory_files.watch(store, engine.settings.home), name="memory")
        tasks.create_task(scheduler.serve(engine), name="scheduler")
        tasks.create_task(supervise(engine.settings, store), name="coding")
        tasks.create_task(controls(store, engine.settings, address), name="controls")
        tasks.create_task(telegram_update.serve(store, engine.settings), name="update")
        tasks.create_task(poll(bot, username, store, engine.settings), name="getUpdates")
        while True:
            event = store.changed
            for row in await store.rows(
                "SELECT route FROM routes WHERE route LIKE ?", f"{address.source}:{address.owner}:%"
            ):
                route = row["route"]
                if route not in started:
                    started.add(route)
                    tasks.create_task(worker(engine, route), name=f"worker {route}")
                    tasks.create_task(sender(bot, store, address, route), name=f"sender {route}")
            await event.wait()


async def telegram(store: Database, settings: Settings, *, pair: bool) -> None:
    if not settings.telegram_bot_token:
        raise RuntimeError("Укажите GANESHA_TELEGRAM_BOT_TOKEN отдельного бота")
    async with Bot(
        token=settings.telegram_bot_token.get_secret_value(), session=TelegramSession()
    ) as bot:
        if pair:
            await identify(bot, store, settings, True)
            return
        loop = asyncio.get_running_loop()
        parent = asyncio.current_task()
        assert parent is not None
        terminated = False

        def stop() -> None:
            nonlocal terminated
            if not terminated:
                terminated = True
                parent.cancel()

        loop.add_signal_handler(signal.SIGTERM, stop)
        try:
            delay = 3
            while True:
                try:
                    address, username = await identify(bot, store, settings, False)
                    break
                except TelegramUnauthorizedError as exc:
                    raise RuntimeError("Telegram отклонил токен. Проверьте настройки.") from exc
                except (
                    TelegramNetworkError,
                    TelegramServerError,
                    TelegramRetryAfter,
                    ClientDecodeError,
                    UnicodeDecodeError,
                    TimeoutError,
                ) as exc:
                    wait = exc.retry_after if isinstance(exc, TelegramRetryAfter) else delay
                    print(
                        f"Нет связи с Telegram. Следующая проверка через {wait} с.", file=sys.stderr
                    )
                    await asyncio.sleep(wait)
                    delay = min(60, delay * 2)
            if settings._build and (settings.home / "manager/gate.pyz").exists():
                await asyncio.to_thread(running, settings, True)
            async with Router(settings, store) as model:
                from . import evolution

                tools: tuple[type[Tool], ...] = (
                    *LOCAL_TOOLS,
                    *MEMORY_TOOLS,
                    *SKILL_TOOLS,
                    *MCP_TOOLS,
                    *schedule.TOOLS,
                    *a2a.tools(settings),
                    *evolution.tools(settings),
                    *(CODING_TOOLS if settings.coder != "off" else ()),
                    *office.owner_tools(),
                    AttachFile,
                    OpenMedia,
                    RememberVoice,
                    *research.tools(settings),
                )
                engine = Engine(
                    settings,
                    store,
                    model,
                    (*tools, GenerateImage) if settings.image_model else tools,
                )
                try:
                    await serve(engine, bot, address, username)
                except* sqlite3.Error:
                    raise RuntimeError("Ошибка хранилища. Проверьте ganesha status.") from None
                except* (GoogleConfigError, a2a_server.ServerError) as errors:
                    raise RuntimeError(str(errors.exceptions[0])) from None
                except* (AiogramError, RuntimeError, TimeoutError):
                    raise RuntimeError(
                        "Приём остановлен. Проверьте бота, сеть и отсутствие второго poller."
                    ) from None
        except asyncio.CancelledError:
            if not terminated:
                raise
        finally:
            loop.remove_signal_handler(signal.SIGTERM)


def running(settings: Settings, online: bool) -> None:
    from . import releases, rollout

    rollout.save(
        settings.home / "manager/running.json",
        releases.encode({"pid": os.getpid(), "build": settings._build, "telegram": online}),
    )


def check_queue(db: sqlite3.Connection) -> None:
    """Прочитать очередь кодом загруженной версии, не забирая работу из неё."""
    from .artifacts import document_info
    from .formatting import markup
    from .turns import decode

    for (payload,) in db.execute("SELECT payload FROM inbox WHERE status IN ('queued','running')"):
        Input.model_validate_json(payload)
    for row in db.execute(
        """SELECT t.response,t.digest FROM turns t JOIN inbox i ON i.id=t.job
           WHERE i.status IN ('queued','running') AND t.problem IS NULL"""
    ):
        decode(row)
    for kind, body, style in db.execute(
        "SELECT kind,body,markup FROM outbox WHERE state IN ('pending','sending')"
    ):
        if kind in ("document", "answer"):
            document_info(kind, body)
        if style and kind == "text":
            markup.validate_json(style)


async def local_probe(store: Database, settings: Settings) -> None:
    """Запуск загруженного движка без провайдера, внешних инструментов или доставки."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from uuid import uuid4

    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    from . import releases, rollout, snapshots
    from .direct import Direct
    from .inbox import accept
    from .installation import check_bot, current
    from .routing import selected, split_model
    from .schema import VERSION

    def inspect(db: sqlite3.Connection) -> None:
        pair = current(db)
        check_bot(pair, settings)
        releases.require(pair.owner and settings.telegram_bot_token, "Нужны токен и привязка бота")
        snapshots.inspect(db, VERSION)
        try:
            check_queue(db)
        except (ValueError, TypeError):
            raise releases.Invalid("Загруженная версия не может прочитать очередь") from None
        split_model(selected(db, settings, "chat"))
        if background := selected(db, settings, "background"):
            split_model(background)

    await store.run(inspect)
    signal = uuid4().hex

    async def echo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        releases.require(signal in str(messages[-1]), "Пробный вопрос не доставлен")
        return ModelResponse([TextPart(signal)], finish_reason="stop")

    with TemporaryDirectory() as tmp:
        test = settings.model_copy(update={"home": Path(tmp) / "probe"})
        await asyncio.to_thread(test.prepare)
        async with Database(test.database, create=True) as db:
            item = Input(external_id=signal, route="local", actor="owner", text=signal)
            (job,) = await accept(db, "probe", [item])
            await Engine(test, db, Direct("synthetic:probe", FunctionModel(echo)), ()).run(job)
            releases.require(
                await db.rows(
                    "SELECT 1 FROM outbox WHERE job=? AND route='local' AND body=? AND state='pending'",
                    job,
                    signal,
                ),
                "Не прошёл локальный пробный запрос",
            )
    build = await asyncio.to_thread(releases.load, settings.releases, settings._build)
    await asyncio.to_thread(rollout.ready, settings.releases.parent, build)
    await asyncio.to_thread(running, settings, False)

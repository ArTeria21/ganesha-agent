"""Жизненным циклом получателя, исполнителей и доставки владеет служба."""

import asyncio
import signal
import sqlite3
from dataclasses import replace
from functools import partial

from aiogram import Bot
from aiogram.exceptions import AiogramError

from . import research
from .artifacts import AttachFile
from .catalog import catalogs
from .config import Settings
from .db import Database
from .delivery import sender
from .direct import Router
from .engine import Engine
from .media import OpenMedia, RememberVoice
from .media_api import GenerateImage
from .memory import MEMORY_TOOLS
from .telegram import Address, download, identify, poll
from .tools import LOCAL_TOOLS, Tool
from .work import recover


async def worker(engine: Engine, route: str) -> None:
    while True:
        event = engine.store.changed
        jobs = await engine.store.rows(
            """SELECT id FROM inbox WHERE route=? AND status='queued'
               AND actor='owner' ORDER BY id LIMIT 1""",
            route,
        )
        if jobs:
            await engine.run(jobs[0]["id"])
        else:
            await event.wait()


async def serve(engine: Engine, bot: Bot, address: Address, username: str) -> None:
    engine = replace(engine, download=engine.download or partial(download, bot))
    store = engine.store
    store.retry_transient = True
    await store.run(recover)
    started = set()
    async with asyncio.TaskGroup() as tasks:
        if isinstance(engine.model, Router):
            tasks.create_task(catalogs(store, engine.settings), name="catalogs")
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
    async with Bot(token=settings.telegram_bot_token.get_secret_value()) as bot:
        address, username = await identify(bot, store, settings, pair)
        if pair:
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
            async with Router(settings, store) as model:
                tools: tuple[type[Tool], ...] = (
                    *LOCAL_TOOLS,
                    *MEMORY_TOOLS,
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
                except* (AiogramError, RuntimeError, TimeoutError):
                    raise RuntimeError(
                        "Приём остановлен. Проверьте бота, сеть и отсутствие второго poller."
                    ) from None
        except asyncio.CancelledError:
            if not terminated:
                raise
        finally:
            loop.remove_signal_handler(signal.SIGTERM)

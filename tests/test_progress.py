import asyncio
from functools import partial
from typing import Any, cast

import pytest
from aiogram import Bot
from aiogram.methods import AnswerCallbackQuery, EditMessageText, TelegramMethod
from aiogram.types import InlineKeyboardMarkup, Message, Update
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_telegram import ADDRESS, BOT, USER, Wire, bind, message, packet, running, update, wait_db

from ganesha import progress
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver, take
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.progress import Card, details
from ganesha.telegram import extract
from ganesha.work import claim, finish, recover, settle


class ProgressWire(Wire):
    def __init__(self) -> None:
        super().__init__()
        self.alerts: asyncio.Queue[AnswerCallbackQuery] = asyncio.Queue()
        self.edits: asyncio.Queue[EditMessageText] = asyncio.Queue()
        self.edit_errors: list[int] = []

    async def make_request[T](
        self,
        bot: Bot,
        method: TelegramMethod[T],
        timeout: int | None = None,  # noqa: ASYNC109 — интерфейс клиента
    ) -> T:
        if isinstance(method, AnswerCallbackQuery):
            self.alerts.put_nowait(method)
            return cast(T, True)
        if isinstance(method, EditMessageText):
            self.edits.put_nowait(method)
            assert method.message_id and method.chat_id == 42 and method.text
            if self.edit_errors:
                if self.edit_errors[-1] == 0:
                    self.edit_errors.pop()
                    raise TimeoutError
                self.check_response(
                    bot,
                    method,
                    self.edit_errors.pop(),
                    '{"ok":false,"error_code":429,"description":"again","parameters":{"retry_after":2}}',
                )
            result = message(method.message_id, method.text, 17, **{"from": BOT})
            return cast(T, Message.model_validate(result))
        return await super().make_request(bot, method, timeout)


def click(n: int, **changes: Any) -> Update:
    origin = message(1001, "card", 17, **{"from": BOT})
    return Update.model_validate(
        {
            "update_id": n,
            "callback_query": {
                "id": f"query-{n}",
                "from": USER,
                "chat_instance": "test",
                "message": origin,
                "data": "progress:1",
                **changes,
            },
        }
    )


async def test_progress_and_real_details(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = ProgressWire()
    monkeypatch.setattr(progress, "SHOW_AFTER", 0)
    monkeypatch.setattr("ganesha.delivery.EDIT_INTERVAL", 0)
    await bind(store)
    (settings.workspace / "private").write_text("private-body")
    start = asyncio.Event()
    release = asyncio.Event()

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "ToolReturnPart" not in repr(messages):
            await start.wait()
            return ModelResponse(
                [ThinkingPart("private-reason"), ToolCallPart("read_file", {"path": "private"})],
                finish_reason="tool_call",
            )
        assert "private-body" in repr(messages)
        await release.wait()
        return ModelResponse([TextPart("Итог")], finish_reason="stop")

    async with running(Engine(settings, store, Direct("test", FunctionModel(reply))), wire):
        wire.input.put_nowait([update(2, "Вопрос", 17)])
        first = await wire.sent.get()
        assert first.message_thread_id == 17 and first.disable_notification
        assert isinstance(first.reply_markup, InlineKeyboardMarkup)
        assert first.reply_markup.inline_keyboard[0][0].callback_data == "progress:1"
        await wait_db(store, "SELECT 1 FROM outbox WHERE kind='progress' AND state='sent'")
        start.set()
        await wait_db(store, "SELECT 1 FROM calls WHERE state='done'")
        await wait_db(
            store, "SELECT 1 FROM outbox WHERE body LIKE 'Чтение файла%' AND state='sent'"
        )
        wire.input.put_nowait([click(3), click(3)])
        alert = await wire.alerts.get()
        assert alert.text and "Чтение файла · готово" in alert.text and "private" not in alert.text
        assert (
            len(await store.rows("SELECT id FROM inbox WHERE external_id LIKE 'callback:%'")) == 1
        )
        release.set()
        assert (await wire.sent.get()).text == "Итог"
        await wait_db(store, "SELECT 1 FROM outbox WHERE kind='summary' AND state='sent'")
        assert wire.edits.qsize() >= 2
        while not wire.edits.empty():
            item = wire.edits.get_nowait()
            assert item.message_id == 1001 and item.text and "private" not in item.text
        assert item.text == "Ответ готов"
        assert wire.sent.empty() and wire.alerts.empty()
        assert (await store.rows("SELECT position FROM offsets"))[0][0] == 4


def test_bad_callbacks_rejected_before_receipt() -> None:
    for event in (
        click(1, **{"from": dict(USER, id=73)}),
        click(1, message=None, inline_message_id="m"),
        click(1, message=message(2, "a", 17)),
        click(1, message=message(2, "a", 17, date=0, **{"from": BOT})),
        click(1, message=message(2, "a", 17, forward_date=123, **{"from": BOT})),
    ):
        assert extract(event, 321, "bot") is None


async def test_card_edit_after_restart_and_stop(settings: Settings) -> None:
    wire = ProgressWire()
    route = ADDRESS.route(17)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "долго", 17))
        await db.run(lambda c: claim(c, 1))
        await db.execute("UPDATE inbox SET received=received-10")
        await deliver(wire.bot, db, ADDRESS, route)
        assert wire.sent.qsize() == 1
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.run(lambda c: claim(c, 1))
        assert await deliver(wire.bot, db, ADDRESS, route) is None
        await packet(db, update(3, "уточняю", 17))
        await db.run(lambda c: settle(c, 1))
        await db.run(lambda c: claim(c, 3))
        await db.execute("UPDATE outbox SET retry_at=0")
        assert await deliver(wire.bot, db, ADDRESS, route) is None
        for address, ident, data in (
            (ADDRESS.route(18), 1001, "progress:1"),
            (route, 1002, "progress:1"),
            (route, 1001, "progress:2"),
        ):
            assert "устарела" in await db.run(
                partial(details, route=address, message=ident, data=data)
            )
        assert "Задание 1" in await db.run(lambda c: details(c, route, 1001, "progress:1"))
        await packet(db, update(4, "/stop", 17))
        assert "устарела" in await db.run(lambda c: details(c, route, 1001, "progress:1"))
        await db.run(lambda c: settle(c, 3))
        await deliver(wire.bot, db, ADDRESS, route)
        wire.edit_errors.append(429)
        await deliver(wire.bot, db, ADDRESS, route)
        assert (await deliver(wire.bot, db, ADDRESS, route) or 0) > 0
        await db.execute("UPDATE outbox SET retry_at=0")
        await deliver(wire.bot, db, ADDRESS, route)
        assert wire.sent.qsize() == 2 and wire.edits.qsize() == 2
        assert all(wire.edits.get_nowait().message_id == 1001 for _ in range(2))
        assert (await db.rows("SELECT state FROM outbox WHERE kind='summary'"))[0][0] == "sent"


@pytest.mark.parametrize("reason", ["timeout", "crash", "rate", "short"])
async def test_progress_never_swallows_answer(store: Database, reason: str) -> None:
    route = ADDRESS.route(17)
    wire = ProgressWire()
    await bind(store, update(2, "вопрос", 17))
    await store.run(lambda c: claim(c, 1))
    if reason != "short":
        await store.execute("UPDATE inbox SET received=received-10")
    if reason == "crash":
        assert isinstance(await store.run(lambda c: take(c, ADDRESS, route)), Card)
        await store.run(recover)
        await store.run(lambda c: claim(c, 1))
        assert await deliver(wire.bot, store, ADDRESS, route) is None
    else:
        if reason != "short":
            wire.errors.append(429 if reason == "rate" else 0)
        await deliver(wire.bot, store, ADDRESS, route)
    await store.run(lambda c: finish(c, 1, "done", "финиш"))
    await deliver(wire.bot, store, ADDRESS, route)
    await deliver(wire.bot, store, ADDRESS, route)
    assert wire.sent.qsize() == (2 if reason in ("timeout", "rate") else 1)
    if wire.sent.qsize() == 2:
        wire.sent.get_nowait()
    assert wire.sent.get_nowait().text == "финиш"


@pytest.mark.parametrize("crash", [True, False])
async def test_interrupted_edit_same_card(store: Database, crash: bool) -> None:
    route = ADDRESS.route(17)
    wire = ProgressWire()
    await bind(store, update(2, "Вопрос", 17))
    await store.run(lambda c: claim(c, 1))
    await store.execute("UPDATE inbox SET received=received-10")
    await deliver(wire.bot, store, ADDRESS, route)
    await store.run(lambda c: finish(c, 1, "done", "финиш"))
    await deliver(wire.bot, store, ADDRESS, route)
    await store.execute("UPDATE outbox SET retry_at=0")
    if crash:
        assert isinstance(await store.run(lambda c: take(c, ADDRESS, route)), Card)
        await store.run(recover)
    else:
        wire.edit_errors.append(0)
        await deliver(wire.bot, store, ADDRESS, route)
        assert (await deliver(wire.bot, store, ADDRESS, route) or 0) > 0
    await store.execute("UPDATE outbox SET retry_at=0")
    await deliver(wire.bot, store, ADDRESS, route)
    assert wire.sent.qsize() == 2 and wire.edits.qsize() == (1 if crash else 2)
    item = wire.edits.get_nowait()
    assert item.message_id == 1001 and item.text == "Ответ готов"
    assert (await store.rows("SELECT state FROM outbox WHERE kind='summary'"))[0][0] == "sent"

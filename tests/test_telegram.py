import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import pytest
from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.methods import (
    GetMe,
    GetUpdates,
    SendMessage,
    SetChatMenuButton,
    SetMyCommands,
    TelegramMethod,
)
from aiogram.types import BotCommandScopeChat, BotFullInfo, MenuButtonCommands, Update
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ganesha.cli import status
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver, take
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.formatting import split_text
from ganesha.inbox import Input, position
from ganesha.service import serve
from ganesha.telegram import Address, extract, identify, poll, save_packet
from ganesha.turns import history
from ganesha.work import finish, recover

USER = {"id": 42, "first_name": "Тест", "is_bot": False}
BOT = {"id": 321, "first_name": "Бот", "is_bot": True, "username": "synthetic_bot"}
ADDRESS = Address(321, 42)
CODE = "local-one-time"
UTC = ZoneInfo("UTC")


def message(i: int, text: str, topic: int | None = None, **change: Any) -> dict[str, Any]:
    return {
        "message_id": i,
        "from": USER,
        "chat": {"id": 42, "type": "private"},
        "date": 1797854301,
        "message_thread_id": topic,
        "text": text,
        **change,
    }


def update(i: int, text: str, topic: int | None = None, **change: Any) -> Update:
    return Update.model_validate(
        {"update_id": i, "message": message(i * 10, text, topic, **change)}
    )


class Wire(AiohttpSession):
    """Настоящий клиент и типы aiogram, транспорт только в памяти."""

    def __init__(self) -> None:
        super().__init__()
        self.bot = Bot("321:TEST_ONLY", session=self)
        self.input: asyncio.Queue[list[Update]] = asyncio.Queue()
        self.offsets: asyncio.Queue[int | None] = asyncio.Queue()
        self.sent: asyncio.Queue[SendMessage] = asyncio.Queue()
        self.errors: list[int] = []
        self.ident = 1000
        self.retry_after = 17
        self.menu: list[SetMyCommands | SetChatMenuButton] = []

    async def make_request[T](
        self,
        bot: Bot,
        method: TelegramMethod[T],
        timeout: int | None = None,  # noqa: ASYNC109 — интерфейс aiogram
    ) -> T:
        if isinstance(method, GetMe):
            flags = {
                k: False
                for k, f in BotFullInfo.model_fields.items()
                if f.is_required() and f.annotation is bool
            }
            return cast(T, BotFullInfo.model_validate({**flags, **BOT, "has_topics_enabled": True}))
        if isinstance(method, SetMyCommands | SetChatMenuButton):
            self.menu.append(method)
            return cast(T, True)
        if isinstance(method, GetUpdates):
            assert method.allowed_updates == ["message", "callback_query"]
            self.offsets.put_nowait(method.offset)
            return cast(T, await self.input.get())
        assert isinstance(method, SendMessage)
        self.sent.put_nowait(method)
        code = self.errors.pop(0) if self.errors else 200
        if code == 0:
            raise TimeoutError("synthetic-secret")
        self.ident += 1
        data: dict[str, Any] = {
            "ok": True,
            "result": message(self.ident, method.text, method.message_thread_id, **{"from": BOT}),
        }
        if code >= 400:
            data = {"ok": False, "error_code": code, "description": "synthetic-secret"}
            if code == 429:
                data["parameters"] = {"retry_after": self.retry_after}
        return cast(T, self.check_response(bot, method, code, json.dumps(data)).result)


async def packet(store: Database, *updates: Update, pair: bool = False) -> None:
    events = tuple(e for u in updates if (e := extract(u, 321, "synthetic_bot")))
    bound = await store.run(
        partial(
            save_packet,
            bot=321,
            owner=42,
            code=CODE if pair else None,
            events=events,
            offset=updates[-1].update_id + 1,
            zone=UTC,
        )
    )
    assert bound == ADDRESS


async def bind(store: Database, *updates: Update) -> None:
    await packet(store, update(1, f"/start {CODE}"), *updates, pair=True)


@asynccontextmanager
async def running(engine: Engine, wire: Wire) -> AsyncIterator[None]:
    task = asyncio.create_task(serve(engine, wire.bot, ADDRESS, "synthetic_bot"))
    try:
        async with asyncio.timeout(6):
            yield
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def wait_db(store: Database, sql: str) -> None:
    async with asyncio.timeout(5):
        while True:
            changed = store.changed
            if await store.rows(sql):
                break
            await changed.wait()


async def test_bind_only_after_challenge(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.telegram_owner_id = 42
    wire = Wire()
    monkeypatch.setattr("ganesha.telegram.secrets.token_urlsafe", lambda n: CODE)
    with pytest.raises(RuntimeError, match="pair"):
        await identify(wire.bot, store, settings, False)
    assert not wire.menu
    secret = f"/start {CODE}"
    other: dict[str, Any] = {"from": dict(USER, id=44), "chat": {"id": 44, "type": "private"}}
    wire.input.put_nowait(
        [update(2, secret, **other), update(3, "Раньше"), update(4, secret, via_bot=BOT)]
    )
    wire.input.put_nowait([update(5, secret), update(6, "Позже", 11), update(7, secret)])
    async with asyncio.timeout(4):
        assert await identify(wire.bot, store, settings, True) == (ADDRESS, "synthetic_bot")
    assert [await wire.offsets.get(), await wire.offsets.get()] == [None, 5]
    assert await position(store, ADDRESS.source) == 8
    entries = await store.rows("SELECT * FROM inbox ORDER BY id")
    assert len(entries) == 2 and entries[0]["route"] == ADDRESS.route(11)
    assert [j["actor"] for j in entries] == ["owner", "control"]
    assert all(CODE not in j["payload"] for j in entries)
    commands, button = wire.menu
    assert isinstance(commands, SetMyCommands) and isinstance(commands.scope, BotCommandScopeChat)
    assert commands.scope.chat_id == ADDRESS.owner
    assert [c.command for c in commands.commands] == [
        "new",
        "resume",
        "model",
        "jobs",
        "check",
        "update",
        "stop",
    ]
    assert all(c.description for c in commands.commands)
    assert isinstance(button, SetChatMenuButton) and button.chat_id == ADDRESS.owner
    assert isinstance(button.menu_button, MenuButtonCommands)
    assert await identify(wire.bot, store, settings, True) == (ADDRESS, "synthetic_bot")
    wire.menu.clear()
    settings.telegram_owner_id = 44
    with pytest.raises(RuntimeError, match="владелец"):
        await identify(wire.bot, store, settings, False)
    with pytest.raises(RuntimeError, match="бота"):
        await identify(Bot("654:FAKE", session=wire), store, settings, False)
    assert not wire.menu


@pytest.mark.parametrize(
    ("ident", "thread", "plain"), [(7, None, True), (7, 8, False), (91, 7, True)]
)
def test_topic_creation_reply(ident: int, thread: int | None, plain: bool) -> None:
    anchor = message(ident, "", thread, forum_topic_created={"name": "Тема", "icon_color": 123})
    incoming = update(12, "/check", 7, is_topic_message=True, reply_to_message=anchor)
    event = extract(incoming, 321, "synthetic_bot")
    assert event and (event.reply is None) == plain and (event.owner_reply is None) == plain


async def test_menu_retries_on_start_after_timeout(
    settings: Settings,
    store: Database,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    wire = Wire()
    await bind(store)

    async def unavailable(*args: Any, **kwargs: Any) -> None:
        raise TimeoutError("synthetic-secret")

    with monkeypatch.context() as patch:
        patch.setattr(wire.bot, "set_chat_menu_button", unavailable)
        assert await identify(wire.bot, store, settings, False) == (ADDRESS, "synthetic_bot")
        assert "меню" in caplog.text and "synthetic-secret" not in caplog.text
    wire.menu.clear()
    await identify(wire.bot, store, settings, False)
    assert len(wire.menu) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"chat": {"id": 42, "type": "group"}},
        {"from": dict(USER, id=41)},
        {"from": dict(USER, is_bot=True)},
        {"from": None},
        {"chat": {"id": 41, "type": "private"}},
        {"sender_chat": {"id": 42, "type": "channel"}},
        {"via_bot": BOT},
        {"forward_origin": {"type": "hidden_user", "date": 1797854301, "sender_user_name": "X"}},
        {"forward_date": 1797854301},
        {"guest_query_id": "q"},
        {"business_connection_id": "x"},
        {"is_topic_message": True},
        {"message_thread_id": 0},
    ],
)
def test_untrusted_control_denied(change: dict[str, Any]) -> None:
    assert extract(update(2, "/stop", **change), 321, "synthetic_bot") is None


async def test_other_sender_and_other_bot_have_no_authority(store: Database) -> None:
    other: dict[str, Any] = {"from": dict(USER, id=44), "chat": {"id": 44, "type": "private"}}
    await bind(store, update(2, "owner"), update(3, "/stop", **other), update(4, "/new@other_bot"))
    assert [tuple(r) for r in await store.rows("SELECT external_id,status FROM inbox")] == [
        ("20", "queued")
    ]
    with pytest.raises(RuntimeError):
        await store.run(lambda db: save_packet(db, 654, 42, None, (), 7, UTC))
    assert await position(store, ADDRESS.source) == 5


async def test_updates_to_tool_to_delivery_then_restart(settings: Settings) -> None:
    wire = Wire()
    packet1 = [update(20, "Запиши", 17)]
    wire.input.put_nowait(packet1)
    calls = 0

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                [ToolCallPart("shell", {"command": "echo once >> count"}, "step")],
                finish_reason="tool_call",
            )
        assert isinstance(messages[-1].parts[0], ToolReturnPart)
        return ModelResponse([TextPart("Записано")], finish_reason="stop")

    direct = Direct("synthetic", FunctionModel(model))
    async with Database(settings.database, create=True) as db:
        await bind(db)
        async with running(Engine(settings, db, direct), wire):
            assert await wire.offsets.get() == 2
            assert await wire.offsets.get() == 21
            assert await position(db, ADDRESS.source) == 21
            sent = await wire.sent.get()
            assert (sent.chat_id, sent.message_thread_id, sent.text) == (42, 17, "Записано")
            await wait_db(db, "SELECT * FROM outbox WHERE state='sent' AND message_id='1001'")
    async with Database(settings.database) as db:
        wire.input.put_nowait(packet1)
        async with running(Engine(settings, db, direct), wire):
            assert await wire.offsets.get() == 21
            assert await wire.offsets.get() == 21
            await packet(db, *packet1)
            assert len(await db.rows("SELECT * FROM inbox")) == 1
            assert len(await db.rows("SELECT * FROM outbox")) == 1
    assert (settings.workspace / "count").read_text() == "once\n"
    assert calls == 2 and wire.sent.empty()


@pytest.mark.parametrize("command", ["/stop", "/new@synthetic_bot"])
async def test_topic_control_during_request(
    settings: Settings, store: Database, command: str
) -> None:
    await bind(store)
    wire = Wire()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "долгая" in repr(messages[-1]):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                return ModelResponse([TextPart("опоздал")], finish_reason="stop")
        return ModelResponse([TextPart("быстро")], finish_reason="stop")

    wire.input.put_nowait([update(3, "долгая", 10), update(4, "другая", 11)])
    async with running(Engine(settings, store, Direct("test", FunctionModel(model))), wire):
        await started.wait()
        other = await wire.sent.get()
        assert (other.text, other.message_thread_id) == ("быстро", 11)
        wire.input.put_nowait([update(5, command, 10)])
        await cancelled.wait()
        control = await wire.sent.get()
        assert control.message_thread_id == 10 and control.text != "опоздал"
        await wait_db(store, "SELECT * FROM inbox WHERE external_id='30' AND status='cancelled'")
        if command.startswith("/new"):
            wire.input.put_nowait([update(6, "новая", 10)])
            assert (await wire.sent.get()).text == "быстро"
        assert not await store.rows("SELECT * FROM outbox WHERE body='опоздал'")


async def test_resume_snapshot_survives_other_topics_and_restart(settings: Settings) -> None:
    wire = Wire()
    route = ADDRESS.route(12)
    target = ADDRESS.route(11)
    async with Database(settings.database, create=True) as db:
        await bind(
            db,
            update(2, "первая", 11),
            update(3, "/new", 11),
            update(4, "вторая", 11),
            update(5, "/new", 11),
            update(6, "третья", 11),
            update(7, "/resume", 12),
        )
        assert await deliver(wire.bot, db, ADDRESS, route) == 0
        menu = await wire.sent.get()
        assert "3. первая" in menu.text and "1. третья" in menu.text and "тема 11" in menu.text
        active = await db.rows("SELECT session FROM routes WHERE route=?", route)
        await packet(db, update(8, "другая", 13), update(9, "ещё", 14))
    async with Database(settings.database) as db:
        await db.run(recover)
        await packet(db, update(10, "3", 12), update(11, "продолжай", 11))
        await packet(db, update(10, "3", 12), update(11, "продолжай", 11))
        restored = await db.rows("SELECT * FROM routes WHERE route=?", target)
        rows = await db.rows(
            "SELECT * FROM inbox WHERE actor='owner' AND route=? ORDER BY id", target
        )
        assert restored[0]["session"] == rows[0]["session"] == rows[-1]["session"]
        assert rows[-1]["generation"] != rows[0]["generation"]
        assert (await db.rows("SELECT session FROM routes WHERE route=?", route)) == active
        assert (await db.rows("SELECT status FROM inbox WHERE external_id='90'"))[0][0] == "queued"
        job = rows[-1]["id"]
        messages, _ = await db.run(lambda c: history(c, job, "synthetic"))
        transcript = repr(messages)
        assert "первая" in transcript and "продолжай" in transcript
        assert not any(
            word in transcript for word in ("вторая", "третья", "/new", "/resume", "другая")
        )
        await packet(db, update(12, "/resume 3", 12))
        assert (
            "Сначала" in (await db.rows("SELECT answer FROM inbox WHERE external_id='120'"))[0][0]
        )


async def test_menu_not_accepted_before_sent_or_twice(store: Database) -> None:
    await bind(
        store,
        update(2, "старая"),
        update(3, "/new"),
        update(4, "новая"),
        update(5, "/resume"),
        update(6, "/resume 2"),
    )
    rows = await store.rows("SELECT * FROM routes")
    assert rows[0]["session"] == 2
    assert "Сначала" in (await store.rows("SELECT answer FROM inbox WHERE external_id='60'"))[0][0]
    await packet(store, update(7, "/new"), update(7, "/new"))
    assert (await store.rows("SELECT menu FROM routes"))[0][0] is None
    assert (await store.rows("SELECT count(*) FROM inbox WHERE external_id='70'"))[0][0] == 1
    assert (await store.rows("SELECT state FROM outbox WHERE job=4"))[0][0] == "cancelled"


async def queue_answer(store: Database, text: str, topic: int | None = None) -> int:
    await bind(store, update(2, "сделай", topic))
    job = (await store.rows("SELECT id FROM inbox"))[0][0]
    await store.run(lambda c: finish(c, job, "done", text))
    return int(job)


async def test_reply_links_only_to_original_address(store: Database) -> None:
    wire = Wire()
    job = await queue_answer(store, "Публикация #7", 12)
    assert await deliver(wire.bot, store, ADDRESS, ADDRESS.route(12)) == 0
    original = message(wire.ident, "Публикация #7", 12, **{"from": BOT})
    await packet(
        store,
        update(3, "/new", 12),
        update(4, "Что это?", 12, reply_to_message=original),
        update(5, "другой адрес", 15, reply_to_message=original),
        update(6, "чужой", 15, reply_to_message=message(wire.ident, "подмена")),
    )
    prompts = await store.rows("SELECT * FROM inbox WHERE actor='owner' ORDER BY id")
    assert [Input.model_validate_json(i["payload"]).reply_to for i in prompts] == [
        None,
        job,
        None,
        None,
    ]
    transcript = await store.run(lambda c: history(c, prompts[1]["id"], "test"))
    assert "Публикация #7" in repr(transcript) and "сделай" not in repr(transcript)


async def test_long_text_ack_one_part_and_restart(settings: Settings) -> None:
    wire = Wire()
    text = "Семья 👨‍👩‍👧‍👦, дом 🏡.\n" * 680
    route = ADDRESS.route(None)
    pieces = split_text(text)
    assert len(pieces) > 2 and "".join(pieces) == text
    assert sum(s.count("👨‍👩‍👧‍👦") for s in pieces) == 680
    assert all(len(s.encode("utf-16-le")) <= 8192 for s in pieces)
    async with Database(settings.database, create=True) as db:
        await queue_answer(db, text)
        assert await deliver(wire.bot, db, ADDRESS, route) == 0
        assert (await db.rows("SELECT answer FROM inbox"))[0][0] == text
    async with Database(settings.database) as db:
        await db.run(recover)
        while await deliver(wire.bot, db, ADDRESS, route) == 0:
            pass
        rows = await db.rows("SELECT * FROM outbox ORDER BY job,part")
        assert [r["state"] for r in rows] == ["sent"] * len(pieces)
        assert len({r["message_id"] for r in rows}) == len(rows)
    sent = [wire.sent.get_nowait() for _ in range(wire.sent.qsize())]
    assert [m.text for m in sent] == pieces and all(m.message_thread_id is None for m in sent)


@pytest.mark.parametrize(
    "code,state", [(400, "failed"), (403, "failed"), (500, "unknown"), (0, "unknown")]
)
async def test_delivery_uncertainty_never_falls_back(
    store: Database, code: int, state: str
) -> None:
    wire = Wire()
    wire.errors = [code]
    await queue_answer(store, "т" * 6000, 7)
    route = ADDRESS.route(7)
    assert await deliver(wire.bot, store, ADDRESS, route) == 0
    await store.run(recover)
    assert await deliver(wire.bot, store, ADDRESS, route) is None
    assert wire.sent.qsize() == 1 and wire.sent.get_nowait().message_thread_id == 7
    assert [r[0] for r in await store.rows("SELECT state FROM outbox ORDER BY part")] == [
        state,
        "cancelled",
    ]
    report = await store.run(status)
    assert state in report and "synthetic-secret" not in report


async def test_crash_in_send_prevents_tail_and_repeated_effect(store: Database) -> None:
    await queue_answer(store, "x" * 8200)
    route = ADDRESS.route(None)
    await store.run(lambda db: take(db, ADDRESS, route))
    await store.run(recover)
    assert not await store.rows("SELECT * FROM outbox WHERE state='pending'")
    assert (await store.rows("SELECT state FROM outbox WHERE part=0"))[0][0] == "unknown"
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "done"


async def test_retry_after_restarts_before_delivery(settings: Settings) -> None:
    wire = Wire()
    wire.errors = [429]
    route = ADDRESS.route(None)
    async with Database(settings.database, create=True) as db:
        await queue_answer(db, "z" * 5000)
        assert await deliver(wire.bot, db, ADDRESS, route) == 17
    async with Database(settings.database) as db:
        await db.run(recover)
        delay = await deliver(wire.bot, db, ADDRESS, route)
        assert delay and 0 < delay <= 17 and wire.sent.qsize() == 1
        await db.execute("UPDATE outbox SET retry_at=0")
        assert await deliver(wire.bot, db, ADDRESS, route) == 0
        assert await deliver(wire.bot, db, ADDRESS, route) == 0
        assert wire.sent.qsize() == 3
        assert [r[0] for r in await db.rows("SELECT state FROM outbox ORDER BY part")] == [
            "sent",
            "sent",
        ]


async def test_stale_offset_after_week_and_full_disk(store: Database, settings: Settings) -> None:
    wire = Wire()
    await bind(store, update(100000, "/new"))
    await store.execute("UPDATE telegram SET received=unixepoch()-8*86400")
    await store.run(lambda db: db.execute("PRAGMA max_page_count=1").fetchone())
    attempted = asyncio.Event()
    loop = asyncio.get_running_loop()

    def trace(sql: str) -> None:
        if sql.lstrip().startswith("INSERT INTO inbox"):
            loop.call_soon_threadsafe(attempted.set)

    await store.run(lambda db: db.set_trace_callback(trace))
    wire.input.put_nowait([update(i, "а" * 4000) for i in range(50, 56)])
    task = asyncio.create_task(poll(wire.bot, "synthetic_bot", store, settings))
    try:
        async with asyncio.timeout(7):
            assert await wire.offsets.get() is None
            await attempted.wait()
            assert await position(store, ADDRESS.source) == 100001
            assert not await store.rows("SELECT * FROM inbox WHERE actor='owner'")
            assert wire.offsets.empty()
            await store.run(lambda db: db.execute("PRAGMA max_page_count=1000").fetchone())
            assert await wire.offsets.get() == 56
            assert await position(store, ADDRESS.source) == 56
            assert len(await store.rows("SELECT * FROM inbox WHERE actor='owner'")) == 6
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("command", ["/stop", "/new"])
async def test_rate_limit_after_stop_does_not_restart_send(store: Database, command: str) -> None:
    from ganesha.delivery import mark

    route = ADDRESS.route(12)
    job = await queue_answer(store, "прошлая версия", 12)
    await store.run(lambda c: take(c, ADDRESS, route))
    await packet(store, update(3, command, 12))
    await store.run(lambda c: mark(c, job, 0, "pending", retry=0))
    wire = Wire()
    while await deliver(wire.bot, store, ADDRESS, route) == 0:
        pass
    assert (await store.rows("SELECT state FROM outbox WHERE job=?", job))[0][0] == "cancelled"
    assert wire.sent.qsize() == 1
    assert wire.sent.get_nowait().text != "прошлая версия"


async def test_absolute_path_is_text_and_service_events_stay_quiet(store: Database) -> None:
    await bind(
        store,
        update(2, "/tmp/example@home/file.txt"),
        update(3, "/tmp/run.py"),
        update(4, "", forum_topic_created={"name": "Тема", "icon_color": 123}),
    )
    assert [
        (r["external_id"], r["actor"])
        for r in await store.rows("SELECT external_id,actor FROM inbox ORDER BY id")
    ] == [("20", "owner"), ("30", "owner")]


def test_settings_hide_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GANESHA_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("GANESHA_TELEGRAM_OWNER_ID", raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "654:OTHER")
    monkeypatch.setenv("TELEGRAM_OWNER_ID", "75")
    initial = Settings(home=tmp_path / "d")
    assert initial.telegram_bot_token is None and initial.telegram_owner_id is None
    (tmp_path / ".env").write_text(
        "GANESHA_TELEGRAM_BOT_TOKEN=321:LOCAL_ONLY\nGANESHA_TELEGRAM_OWNER_ID=123456789012\n"
    )
    config = Settings(home=tmp_path / "d")
    assert (
        config.telegram_bot_token
        and config.telegram_bot_token.get_secret_value() == "321:LOCAL_ONLY"
    )
    assert config.telegram_owner_id == 123456789012
    assert "LOCAL_ONLY" not in repr(config)


async def test_random_update_after_idle_new_message_survives(store: Database) -> None:
    await bind(store, update(10, "до простоя", message_id=2))
    await store.execute("UPDATE telegram SET received=unixepoch()-86400*8")
    await packet(
        store, update(10, "после простоя", message_id=3), update(11, "дубль", message_id=3)
    )
    assert [
        Input.model_validate_json(i[0]).text
        for i in await store.rows("SELECT payload FROM inbox ORDER BY id")
    ] == ["до простоя", "после простоя"]
    assert await position(store, ADDRESS.source) == 12


async def test_only_current_menu_can_switch_and_never_appears_in_prompt(store: Database) -> None:
    wire = Wire()
    route = ADDRESS.route(8)
    await bind(store, update(2, "заголовок из темы семь", 7), update(3, "/resume", 8))
    await deliver(wire.bot, store, ADDRESS, route)
    old = message(wire.ident, "меню", 8, **{"from": BOT})
    await packet(
        store,
        update(4, "что выбрать?", 8, reply_to_message=old),
        update(5, "ещё тема", 9),
        update(6, "/resume", 8),
    )
    await deliver(wire.bot, store, ADDRESS, route)
    await packet(store, update(7, "1", 8, reply_to_message=old))
    transcript = repr(await store.run(lambda c: history(c, 3, "test")))
    assert "заголовок из темы семь" not in transcript and "/resume" not in transcript
    assert (await store.rows("SELECT status FROM inbox WHERE id=4"))[0][0] == "queued"
    assert "устарел" in (await store.rows("SELECT answer FROM inbox WHERE id=6"))[0][0]


@pytest.mark.parametrize("reply", [True, False])
async def test_numeric_answer_after_chat_preserves_menu_for_explicit_choice(
    store: Database, reply: bool
) -> None:
    wire = Wire()
    route = ADDRESS.route(12)
    await bind(
        store,
        update(2, "старая", 11),
        update(3, "/new", 11),
        update(4, "текущая", 11),
        update(5, "/resume", 12),
    )
    await deliver(wire.bot, store, ADDRESS, route)
    menu_message = message(wire.ident, "список", 12, **{"from": BOT})
    await packet(store, update(6, "билеты", 12))
    await store.run(lambda c: finish(c, 5, "done", "Сколько штук?"))
    await deliver(wire.bot, store, ADDRESS, route)
    question = message(wire.ident, "Сколько штук?", 12, **{"from": BOT})
    await packet(store, update(7, "2", 12, reply_to_message=question if reply else None))
    assert (await store.rows("SELECT actor FROM inbox WHERE id=6"))[0][0] == "owner"
    assert (await store.rows("SELECT session FROM routes WHERE route=?", ADDRESS.route(11)))[0][
        0
    ] == 2
    await packet(
        store,
        update(
            8, "2" if reply else "/resume 2", 12, reply_to_message=menu_message if reply else None
        ),
    )
    assert (await store.rows("SELECT session FROM routes WHERE route=?", ADDRESS.route(11)))[0][
        0
    ] == 1


async def test_selecting_already_open_topic_keeps_worker(store: Database) -> None:
    from ganesha.work import claim

    wire = Wire()
    await bind(store, update(2, "запрос", 11), update(3, "/resume", 12))
    await store.run(lambda c: claim(c, 1))
    await deliver(wire.bot, store, ADDRESS, ADDRESS.route(12))
    await packet(store, update(4, "1", 12))
    assert tuple((await store.rows("SELECT status,stop FROM inbox WHERE id=1"))[0]) == (
        "running",
        None,
    )
    assert (await store.rows("SELECT generation FROM routes WHERE route=?", ADDRESS.route(11)))[0][
        0
    ] == 1


@pytest.mark.parametrize("code", [0, 400])
async def test_missing_menu_does_not_consume_number(store: Database, code: int) -> None:
    wire = Wire()
    wire.errors = [code]
    await bind(store, update(2, "одна", 11), update(3, "/resume"))
    await deliver(wire.bot, store, ADDRESS, ADDRESS.route(None))
    await packet(store, update(4, "1"))
    assert (await store.rows("SELECT actor FROM inbox WHERE id=3"))[0][0] == "owner"


async def test_reply_quotes_only_selected_confirmed_piece(store: Database) -> None:
    wire = Wire()
    route = ADDRESS.route(17)
    wire.errors = [200, 400]
    await queue_answer(store, "Показано " + "x" * 4087 + "Скрытый хвост", 17)
    await deliver(wire.bot, store, ADDRESS, route)
    seen = message(wire.ident, "ответ", 17, **{"from": BOT})
    await deliver(wire.bot, store, ADDRESS, route)
    await packet(store, update(3, "/new", 17), update(4, "что это?", 17, reply_to_message=seen))
    prompt = repr(await store.run(lambda db: history(db, 3, "test")))
    assert "Показано" in prompt and "Скрытый хвост" not in prompt


@pytest.mark.parametrize("command", ["/new", "/resume"])
async def test_menu_revoked_during_429(store: Database, command: str) -> None:
    from ganesha.delivery import mark

    route = ADDRESS.route(None)
    await bind(store, update(2, "тема", 12), update(3, "/resume"))
    await store.run(lambda c: take(c, ADDRESS, route))
    await packet(store, update(4, command))
    await store.run(lambda c: mark(c, 2, 0, "pending"))
    await store.run(lambda c: take(c, ADDRESS, route))
    assert (await store.rows("SELECT state FROM outbox WHERE job=2"))[0][0] == "cancelled"


async def test_rate_limit_measured_from_actual_error(store: Database) -> None:
    import time

    wire = Wire()
    wire.errors = [429]
    wire.retry_after = 1
    await queue_answer(store, "факт")
    started = time.time()
    await deliver(wire.bot, store, ADDRESS, ADDRESS.route(None))
    retry_at = (await store.rows("SELECT retry_at FROM outbox"))[0][0]
    assert retry_at >= started + 1


async def test_status_shows_unknown_after_many_failures(store: Database) -> None:
    job = await queue_answer(store, "ответ")
    await store.execute("UPDATE outbox SET state='failed'")
    for i in range(1, 12):
        await store.execute(
            "INSERT INTO outbox(job,part,route,body,state) VALUES (?,?,?,'part',?)",
            job,
            i,
            ADDRESS.route(None),
            "unknown" if i == 11 else "failed",
        )
    assert f"{job}/12 unknown" in await store.run(status)


async def test_worker_retries_record_only_when_full(settings: Settings, store: Database) -> None:
    wire = Wire()
    await bind(store, update(2, "проверка"))
    await store.run(lambda db: db.execute("PRAGMA max_page_count=1").fetchone())
    loop = asyncio.get_running_loop()
    attempted = asyncio.Event()
    calls = 0

    def trace(sql: str) -> None:
        if sql.startswith("INSERT INTO turns"):
            loop.call_soon_threadsafe(attempted.set)

    await store.run(lambda c: c.set_trace_callback(trace))

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse([TextPart("a" * 12000)], finish_reason="stop")

    async with running(Engine(settings, store, Direct("test", FunctionModel(model))), wire):
        await attempted.wait()
        assert not await store.rows("SELECT * FROM turns")
        await store.run(lambda db: db.execute("PRAGMA max_page_count=1000").fetchone())
        await wait_db(store, "SELECT * FROM outbox WHERE part=2 AND state='sent'")
        assert calls == 1 and wire.sent.qsize() == 3


async def test_repeated_pair_message_never_creates_work(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, f"/start {CODE}", message_id=10))
        assert not await db.rows("SELECT id FROM inbox")
    async with Database(settings.database) as db:
        await packet(db, update(3, f"/start {CODE}", message_id=10))
        assert not await db.rows("SELECT id FROM inbox")
        assert not await db.rows("SELECT job FROM outbox")
        assert await position(db, ADDRESS.source) == 4


@pytest.mark.parametrize("shutdown", [True, False], ids=["service", "one-topic"])
async def test_stop_with_full_disk_never_repeats_action(
    settings: Settings, shutdown: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha.tools import Context, Shell

    running_tool = asyncio.Event()
    attempts: asyncio.Queue[None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    effects: list[int] = []

    async def hold(self: Shell, ctx: Context) -> str:
        effects.append(ctx.job)
        if len(effects) == 1:
            running_tool.set()
            await asyncio.Event().wait()
        return "записано"

    monkeypatch.setattr(Shell, "execute", hold)

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1].parts[0], ToolReturnPart):
            return ModelResponse([TextPart("готово")], finish_reason="stop")
        return ModelResponse(
            [ToolCallPart("shell", {"command": "echo 1 >> count"}, "step")],
            finish_reason="tool_call",
        )

    def record_attempt() -> None:
        loop.call_soon_threadsafe(attempts.put_nowait, None)

    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "запиши", 17))
        await db.run(lambda c: c.create_function("attempt", 0, record_attempt))
        await db.execute("""CREATE TRIGGER exhaust BEFORE UPDATE OF state ON calls
             WHEN new.state='unknown' BEGIN SELECT attempt(); UPDATE inbox SET answer=zeroblob(1000000); END""")
        engine = Engine(settings, db, Direct("test", FunctionModel(model)))
        task = asyncio.create_task(serve(engine, Wire().bot, ADDRESS, "synthetic_bot"))
        try:
            async with asyncio.timeout(7):
                await running_tool.wait()
                await db.run(lambda c: c.execute("PRAGMA max_page_count=1").fetchone())
                if shutdown:
                    task.cancel()
                    done, _ = await asyncio.wait({task}, timeout=1)
                    assert done and task.cancelled()
                else:
                    await packet(db, update(3, "/stop", 17))
                    # Первая запись результата и вторая попытка при закрытии задания.
                    await attempts.get()
                    await attempts.get()
                assert (await db.rows("SELECT state FROM calls"))[0][0] == "started"
                await db.run(lambda c: c.execute("PRAGMA max_page_count=1000").fetchone())
                await db.execute("DROP TRIGGER exhaust")
                if not shutdown:
                    await packet(db, update(4, "запиши", 18))
                    await wait_db(
                        db, "SELECT id FROM inbox WHERE id=3 AND status IN ('failed','done')"
                    )
                    assert effects == [1]
                    assert "сверьте" in (await db.rows("SELECT answer FROM inbox WHERE id=3"))[0][0]
                    await wait_db(db, "SELECT id FROM inbox WHERE id=1 AND status='uncertain'")
        finally:
            if not task.done():
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    async with Database(settings.database) as db:
        await db.run(recover)
        assert (await db.rows("SELECT state FROM calls WHERE call_id='step' ORDER BY turn"))[0][
            0
        ] == "unknown"
        assert (await db.rows("SELECT status FROM inbox WHERE id=1"))[0][0] == "uncertain"

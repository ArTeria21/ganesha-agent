"""Приём Telegram и сверка доставки на транспорте в памяти."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, call

import pytest
from aiogram.exceptions import (
    ClientDecodeError,
    TelegramConflictError,
    TelegramServerError,
    TelegramUnauthorizedError,
)
from aiogram.methods import GetFile, GetMe, GetUpdates, SendMessage
from aiogram.types import InlineKeyboardMarkup, Update
from pydantic import SecretStr
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_delivery import Documents, prepare_job
from test_evolution import PATH, env, repo
from test_media import DownloadWire
from test_memory import erase
from test_progress import ProgressWire, click
from test_telegram import ADDRESS, BOT, Wire, bind, message, packet, queue_answer, running, update

from ganesha import releases, service, telegram
from ganesha.cli import check_build, main, status
from ganesha.config import Settings
from ganesha.consent import display
from ganesha.context import capture
from ganesha.db import Database
from ganesha.delivery import deliver, retry_delivery, show_card, take
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.inbox import position
from ganesha.progress import Card, feed
from ganesha.recall import read
from ganesha.schema import VERSION
from ganesha.telegram import TelegramSession, download, poll
from ganesha.turns import history, record
from ganesha.work import claim, recover

ROUTE = ADDRESS.route(17)
ANSWER = "А" * 4096 + "Б" * 4096 + "Недоставленный хвост"


def test_read_status_preserved_for_unexpected_response() -> None:
    bot, session = Wire().bot, TelegramSession()
    for content in ("<html>CANARY", '{"ok":false}'):
        with pytest.raises(TelegramServerError, match="HTTP 502"):
            session.check_response(bot, GetUpdates(), 502, content)
    with pytest.raises(TelegramUnauthorizedError):
        session.check_response(bot, GetMe(), 401, "<html>")
    with pytest.raises(TelegramConflictError):
        session.check_response(bot, GetUpdates(), 409, "<html>")
    with pytest.raises(ClientDecodeError):
        session.check_response(bot, SendMessage(chat_id=42, text="x"), 502, "<html>")


async def test_bad_gateway(
    store: Database,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wire = Wire()
    await bind(store, update(2, "Вопрос", 17))
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    attempts = []
    reports = []

    async def receive(**kwargs: Any) -> list[Update]:
        attempts.append(kwargs["offset"])
        if len(attempts) == 1:
            wire.check_response(wire.bot, GetUpdates(), 502, "<html>CANARY</html>")
        reports.append(await store.run(status))
        if len(attempts) == 2:
            wire.check_response(wire.bot, GetUpdates(), 503, '{"ok":false,"description":"CANARY"}')
        if len(attempts) == 3:
            wire.check_response(
                wire.bot,
                GetUpdates(),
                429,
                '{"ok":false,"description":"CANARY","parameters":{"retry_after":8}}',
            )
        if len(attempts) == 4:
            return []
        if len(attempts) == 5:
            return [update(3, "Следующий вопрос", 17)]
        raise asyncio.CancelledError

    monkeypatch.setattr(wire.bot, "get_updates", receive)
    with pytest.raises(asyncio.CancelledError):
        await poll(wire.bot, "synthetic_bot", store, settings)
    assert attempts == [3, 3, 3, 3, 3, 4]
    assert sleep.await_args_list == [call(3), call(3), call(8)]
    assert await position(store, ADDRESS.source) == 4
    assert "Процесс · PID" in reports[0] and "Доставка Telegram" in reports[0]
    assert "ClientDecodeError" in reports[0]
    assert "ClientDecodeError · 3" in reports[2]
    assert "восстановлен" in reports[3]
    err = capsys.readouterr().err
    assert "CANARY" not in err + str(reports)
    assert err.count("Ошибка приёма") == err.count("восстановлен") == 1


async def test_poll_failure_does_not_cancel_generation(
    store: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = Wire()
    await bind(store, update(2, "Вопрос", 17))
    started = asyncio.Event()
    recovered = asyncio.Event()
    attempts = 0

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert not started.is_set()
        started.set()
        await recovered.wait()
        return ModelResponse([TextPart("Ответ")], finish_reason="stop")

    async def receive(**kwargs: Any) -> list[Update]:
        nonlocal attempts
        assert kwargs["offset"] == 3
        attempts += 1
        await started.wait()
        if attempts == 1:
            wire.check_response(wire.bot, GetUpdates(), 502, "<html>")
        if attempts == 2:
            return []
        recovered.set()
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(wire.bot, "get_updates", receive)
    monkeypatch.setattr(
        telegram, "asyncio", SimpleNamespace(to_thread=asyncio.to_thread, sleep=AsyncMock())
    )
    # Даже отказ записи диагностического снимка не прерывает опрос.
    store.path.with_name("telegram-poll.json").mkdir()
    async with running(Engine(settings, store, Direct("test", FunctionModel(model))), wire):
        assert (await wire.sent.get()).text == "Ответ"
        assert attempts == 3 and wire.sent.empty()
        assert "нет данных" in await store.run(status)


async def partial_answer(store: Database, wire: ProgressWire, code: int = 400) -> None:
    await bind(store, update(2, "Вопрос", 17))
    await store.run(lambda db: claim(db, 1))
    await store.execute("UPDATE inbox SET received=received-10")
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    answer = ModelResponse([TextPart(ANSWER)], finish_reason="stop")
    await store.run(lambda db: record(db, 1, "test", answer, {}, None))
    wire.errors = [200, code]
    for _ in range(2):
        await deliver(wire.bot, store, ADDRESS, ROUTE)
    await store.execute("UPDATE outbox SET retry_at=0")
    await deliver(wire.bot, store, ADDRESS, ROUTE)


async def test_partial_summary(store: Database) -> None:
    wire = ProgressWire()
    await partial_answer(store, wire)
    summary = wire.edits.get_nowait()
    assert summary.text and "1 из 3" in summary.text and "Ответ готов" not in summary.text
    assert summary.reply_markup


async def test_partial_history(store: Database) -> None:
    await partial_answer(store, ProgressWire())
    await packet(store, update(3, "Что дальше?", 17))
    messages, _ = await store.run(lambda db: history(db, 3, "test"))
    assert "1 из 3" in repr(messages)
    assert "Недоставленный хвост" not in repr(messages)
    assert "А" * 100 in repr(messages)
    assert (await store.rows("SELECT answer FROM inbox WHERE id=1"))[0][0] == ANSWER
    assert "1 из 3" in await store.run(lambda db: feed(db, 1).status)
    await packet(store, update(4, "/new", 17), update(5, "Раньше?", 17))
    remote = await store.run(lambda db: capture(db, 5, "UTC").others)
    assert "1 из 3" in repr(remote) and "Недоставленный хвост" not in repr(remote)
    wake = await store.run(lambda db: capture(db, 5, "UTC", role="wake").others)
    assert "1 из 3" in repr(wake) and "Недоставленный хвост" in repr(wake)
    original = await store.run(lambda db: read(db, "event:1", 5))
    assert original["answer"] == ANSWER and "1 из 3" in original["delivery"]


def button(markup: InlineKeyboardMarkup | None, index: int = 0) -> str:
    assert markup
    data = markup.inline_keyboard[0][index].callback_data
    assert data and len(data.encode()) <= 64
    return data


async def states(store: Database) -> list[str]:
    return [r[0] for r in await store.rows("SELECT state FROM outbox WHERE job=1 ORDER BY part")]


@pytest.mark.parametrize(
    ("code", "index", "verified"), [(400, 0, False), (0, 0, True), (502, 1, False)]
)
async def test_resume_only_missing_parts_after_restart(
    settings: Settings, code: int, index: int, verified: bool
) -> None:
    wire = ProgressWire()
    async with Database(settings.database, create=True) as db:
        await partial_answer(db, wire, code)
        summary = wire.edits.get_nowait()
        assert summary.reply_markup and summary.text
        assert len(summary.reply_markup.inline_keyboard[0]) == (1 if code == 400 else 2)
        assert ("Получили часть 2?" in summary.text) == (code != 400)
        data = button(summary.reply_markup, index)
        assert await deliver(wire.bot, db, ADDRESS, ROUTE) is None
        assert wire.sent.qsize() == 3  # карточка, первая часть, попытка второй
    async with Database(settings.database) as db:
        await db.run(recover)
        first = click(3, data=data)
        await packet(db, first, first, click(4, data=data))
        assert await states(db) == ["sent", "verified" if verified else "pending", "pending"]
        assert len(await db.rows("SELECT 1 FROM inbox WHERE external_id LIKE 'callback:%'")) == 2
        assert await db.rows(
            "SELECT 1 FROM inbox WHERE external_id='callback:query-4' AND answer LIKE '%устарела%'"
        )
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.execute("UPDATE outbox SET retry_at=0")
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
        assert await states(db) == ["sent", "verified" if verified else "sent", "sent"]
        assert len(await db.rows("SELECT id FROM turns")) == 1
        final = wire.edits.get_nowait()
        assert final.message_id == summary.message_id and final.reply_markup is None
        assert final.text and "Ответ готов" in final.text and "1 из 3" not in final.text
        sent = [wire.sent.get_nowait().text for _ in range(wire.sent.qsize())]
        expected = ["Недоставленный хвост"] if verified else ["Б" * 4096, "Недоставленный хвост"]
        assert sent[3:] == expected
        await packet(db, update(5, "Продолжай", 17))
        transcript = await db.run(lambda c: history(c, 5, "test"))
        assert "Недоставленный хвост" in repr(transcript) and "1 из 3" not in repr(transcript)
        if verified:
            # «Получил» не заменяет квитанцию показа для согласования писем и календаря.
            assert await db.run(lambda c: display(c, 1)) is None


@pytest.mark.parametrize(
    "event", ["/stop", "/new", "forget", "expired", "topic", "message", "choice"]
)
async def test_stale_delivery_choice(store: Database, event: str) -> None:
    wire = ProgressWire()
    await partial_answer(store, wire, 0)
    data = button(wire.edits.get_nowait().reply_markup, 1)
    if event.startswith("/"):
        await packet(store, update(3, event, 17))
    if event == "forget":
        await erase(store, "event:1")
        assert not await store.rows("SELECT 1 FROM outbox WHERE markup IS NOT NULL")
    if event == "expired":
        await store.execute("UPDATE outbox SET delivered=0 WHERE kind='summary'")
    if event == "choice":
        data = data.replace(":miss", ":retry")
    origin = message(
        1002 if event == "message" else 1001,
        "card",
        18 if event == "topic" else 17,
        **{"from": BOT},
    )
    await packet(store, click(4, data=data, message=origin))
    assert await states(store) == ["sent", "unknown", "cancelled"]
    assert await store.rows(
        "SELECT 1 FROM inbox WHERE external_id='callback:query-4' AND answer LIKE '%устарела%'"
    )


async def test_repeated_failure_revokes_previous_choice(store: Database) -> None:
    wire = ProgressWire()
    await partial_answer(store, wire)
    old = button(wire.edits.get_nowait().reply_markup)
    await packet(store, click(3, data=old))
    wire.errors = [400]
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await store.execute("UPDATE outbox SET retry_at=0")
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    current = button(wire.edits.get_nowait().reply_markup)
    assert current != old
    await packet(store, click(4, data=old))
    assert await states(store) == ["sent", "failed", "cancelled"]
    await packet(store, click(5, data=current), update(6, "/stop", 17))
    assert await states(store) == ["sent", "cancelled", "cancelled"]
    assert "Доставка остановлена" in await store.run(lambda db: feed(db, 1).status)


async def test_forget_delivery_choice(store: Database) -> None:
    wire = ProgressWire()
    await partial_answer(store, wire, 0)
    data = button(wire.edits.get_nowait().reply_markup, 1)
    await packet(store, click(3, data=data))
    assert await states(store) == ["sent", "pending", "pending"]
    await erase(store, "event:1")
    assert await store.rows(
        """SELECT 1 FROM inbox WHERE external_id='callback:query-3' AND status='forgotten'
           AND json_extract(payload,'$.text')='' AND answer IS NULL"""
    )
    await packet(store, click(4, data=data))
    assert not await store.rows("SELECT 1 FROM outbox WHERE markup IS NOT NULL OR state='pending'")


async def test_never_release_a_second_unknown(store: Database) -> None:
    wire = ProgressWire()
    await partial_answer(store, wire, 0)
    await store.execute("UPDATE outbox SET state='unknown' WHERE job=1 AND part=2")
    await store.run(lambda db: retry_delivery(db, 1, received=2))
    assert await states(store) == ["sent", "verified", "unknown"]
    await store.execute("UPDATE outbox SET retry_at=0")
    first = button(wire.edits.get_nowait().reply_markup)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    second = wire.edits.get_nowait()
    assert second.text and "2 из 3" in second.text and "часть 3?" in second.text
    await packet(store, click(3, data=first))
    assert await states(store) == ["sent", "verified", "unknown"]
    await packet(store, click(4, data=button(second.reply_markup)))
    assert await states(store) == ["sent", "verified", "verified"]
    assert wire.sent.qsize() == 3


async def test_quick_answer_interrupted_mid_send(settings: Settings) -> None:
    wire = ProgressWire()
    async with Database(settings.database, create=True) as db:
        await queue_answer(db, ANSWER, 17)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        await db.run(lambda c: take(c, ADDRESS, ROUTE))
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.run(recover)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        assert await deliver(wire.bot, db, ADDRESS, ROUTE) is None
        assert wire.sent.get_nowait().text == "А" * 4096
        card = wire.sent.get_nowait()
        assert card.disable_notification and "1 из 3" in card.text and wire.sent.empty()
        assert isinstance(card.reply_markup, InlineKeyboardMarkup)
        origin = message(1002, "card", 17, **{"from": BOT})
        await packet(db, click(3, data=button(card.reply_markup), message=origin))
        assert await states(db) == ["sent", "verified", "pending"]


async def test_explicit_delivery_prompt_when_no_card(store: Database) -> None:
    wire = ProgressWire()
    await queue_answer(store, ANSWER, 17)
    wire.errors = [500]
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(3, "/delivery 1", 18))
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) is None
    await packet(store, update(4, "/delivery", 17))
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert wire.sent.get_nowait().text == "А" * 4096
    card = wire.sent.get_nowait()
    assert "0 из 3" in card.text and card.reply_markup
    assert await states(store) == ["unknown", "cancelled", "cancelled"]


@pytest.mark.parametrize(("code", "command"), [(400, "/delivery"), (0, "/delivery 1")])
async def test_delivery_command_moves_choice_to_bottom(
    store: Database, code: int, command: str
) -> None:
    wire = ProgressWire()
    await partial_answer(store, wire, code)
    old = button(wire.edits.get_nowait().reply_markup)
    before = await states(store)
    for _ in range(3):
        wire.sent.get_nowait()  # прогресс, первая часть и попытка второй
    request = update(3, command, 17)
    await packet(store, request, request)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert wire.sent.qsize() == 1 and wire.edits.empty()
    card = wire.sent.get_nowait()
    assert card.message_thread_id == 17 and "1 из 3" in card.text
    assert isinstance(card.reply_markup, InlineKeyboardMarkup)
    current = button(card.reply_markup)
    assert current != old
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) is None
    assert wire.sent.empty() and wire.edits.empty()
    await packet(store, click(4, data=old))
    assert await states(store) == before
    assert await store.rows(
        "SELECT 1 FROM inbox WHERE external_id='callback:query-4' AND answer LIKE '%устарела%'"
    )
    origin = message(wire.ident, "card", 17, **{"from": BOT})
    await packet(store, click(5, data=current, message=origin))
    assert await states(store) == ["sent", "pending" if code else "verified", "pending"]


async def test_delivery_command_during_send_and_throttling(store: Database) -> None:
    wire = ProgressWire()
    await partial_answer(store, wire)
    await packet(store, update(3, "/delivery", 17))
    wire.errors = [429]
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(4, "/delivery", 17))
    delay = await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert delay and delay > 0 and wire.sent.qsize() == 4
    await store.execute("UPDATE outbox SET retry_at=0")
    card = await store.run(lambda c: take(c, ADDRESS, ROUTE))
    assert isinstance(card, Card) and card.message_id is None
    await packet(store, update(5, "/delivery", 17))
    await show_card(wire.bot, store, ADDRESS, ROUTE, card)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    sent = [wire.sent.get_nowait() for _ in range(wire.sent.qsize())]
    assert len(sent) == 6 and sent[-2].reply_markup
    assert "Карточка обновляется" in sent[-1].text
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) is None
    assert await states(store) == ["sent", "failed", "cancelled"]


async def test_delivery_command_for_rejected_document(settings: Settings, store: Database) -> None:
    wire = Documents()
    route = ADDRESS.route(12)
    await prepare_job(settings, store)
    wire.errors = [200, 400]
    for _ in range(2):
        await deliver(wire.bot, store, ADDRESS, route)
    assert await states(store) == ["sent", "failed"]
    await packet(store, update(3, "/delivery", 12))
    await deliver(wire.bot, store, ADDRESS, route)
    assert wire.sent.get_nowait().text == "Файл подготовлен."
    card = wire.sent.get_nowait()
    assert "1 из 2" in card.text and isinstance(card.reply_markup, InlineKeyboardMarkup)
    origin = message(wire.ident, "card", 12, **{"from": BOT})
    await packet(store, click(4, data=button(card.reply_markup), message=origin))
    await deliver(wire.bot, store, ADDRESS, route)
    assert await states(store) == ["sent", "sent"]
    assert wire.sent.empty() and len(wire.documents) == 2
    assert len(await store.rows("SELECT id FROM turns")) == 2


async def test_partial_delivery_keeps_complete_tool_group(store: Database) -> None:
    wire = ProgressWire()
    await bind(store, update(2, "Вопрос", 17))
    await store.run(lambda c: claim(c, 1))
    response = ModelResponse(
        [ToolCallPart("read_file", {"path": "no.txt"}, "one")], finish_reason="tool_call"
    )
    await store.run(lambda c: record(c, 1, "test", response, {}, None))
    answer = ModelResponse([TextPart(ANSWER)], finish_reason="stop")
    await store.run(lambda c: record(c, 1, "test", answer, {}, None))
    wire.errors = [200, 400]
    for _ in range(2):
        await deliver(wire.bot, store, ADDRESS, ROUTE)
    messages, _ = await store.run(lambda c: history(c, 1, "test"))
    assert isinstance(messages[1].parts[0], ToolCallPart)
    assert isinstance(messages[2].parts[0], ToolReturnPart)
    assert messages[1].parts[0].tool_call_id == messages[2].parts[0].tool_call_id == "one"
    assert "1 из 3" in repr(messages[3]) and "Недоставленный хвост" not in repr(messages)
    await store.execute("UPDATE calls SET state='unknown',resolution=NULL")
    status_text = await store.run(lambda db: feed(db, 1).status)
    assert status_text.index("нужна сверка") < status_text.index("1 из 3")


async def test_idle_week_preserves_offset_reset(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = Wire()
    await bind(store, update(5000, "привет"))
    received = (await store.rows("SELECT received FROM telegram"))[0][0]
    offsets = []

    async def idle(**kwargs: Any) -> list[Update]:
        offsets.append(kwargs["offset"])
        if len(offsets) == 1:
            return []
        if len(offsets) == 2:
            assert (await store.rows("SELECT received FROM telegram"))[0][0] == received
            return [update(3, "После тишины")]
        raise asyncio.CancelledError

    monkeypatch.setattr(wire.bot, "get_updates", idle)
    # Сдвигаем часы только получателя, как после недели пустых getUpdates.
    import time

    now = time.time()
    monkeypatch.setattr(
        telegram, "time", SimpleNamespace(time=lambda: now + (7 * 86400 if offsets else 0))
    )
    with pytest.raises(asyncio.CancelledError):
        await poll(wire.bot, "synthetic_bot", store, settings)
    assert offsets == [5001, None, 4]
    assert await position(store, ADDRESS.source) == 4


async def test_boot_after_malformed_get_me(
    settings: Settings,
    store: Database,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wire = Wire()
    await bind(store)
    with pytest.raises(ClientDecodeError) as fault:
        wire.check_response(wire.bot, GetMe(), 502, "<html>CANARY</html>")
    settings.telegram_bot_token = SecretStr(wire.bot.token)
    get_me = AsyncMock(side_effect=[fault.value, await wire.bot.get_me()])
    serve = AsyncMock()
    monkeypatch.setattr(wire.bot, "get_me", get_me)
    monkeypatch.setattr(service, "Bot", lambda **kwargs: wire.bot)
    monkeypatch.setattr(service, "serve", serve)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await service.telegram(store, settings, pair=False)
    assert get_me.await_count == 2 and serve.await_count == 1
    assert "CANARY" not in capsys.readouterr().err


@pytest.mark.parametrize("code", [401, 409])
async def test_credentials_and_conflict_stop_poll(
    store: Database, settings: Settings, code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = Wire()
    await bind(store)

    async def invalid(**kwargs: Any) -> list[Update]:
        wire.check_response(wire.bot, GetUpdates(), code, '{"ok":false,"description":"CANARY"}')
        raise AssertionError

    monkeypatch.setattr(wire.bot, "get_updates", invalid)
    with pytest.raises(RuntimeError, match="токен"):
        await poll(wire.bot, "synthetic_bot", store, settings)
    assert await position(store, ADDRESS.source) == 2


async def test_malformed_get_file_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = DownloadWire(b"complete")
    with pytest.raises(ClientDecodeError) as fault:
        wire.check_response(wire.bot, GetFile(file_id="abc"), 502, "<html>")
    original = wire.bot.get_file
    file = await original("abc")
    get = AsyncMock(side_effect=[fault.value, file])
    monkeypatch.setattr(wire.bot, "get_file", get)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    assert await download(wire.bot, "abc") == b"complete"
    assert get.await_count == 2


def test_status_build_mismatch(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo(tmp_path / "source")
    monkeypatch.setattr(releases, "sync", env)
    root = settings.releases
    build = releases.initialize(root, tmp_path / "source", VERSION, offline=True)
    assert "совпадают" in check_build(root)
    folder = build.folder(root)
    (folder / PATH).unlink()
    (folder / "uv.lock").write_text("CANARY")
    (folder / "CANARY").write_text("CANARY")
    monkeypatch.setattr(sys, "argv", ["ganesha", "--home", str(settings.home), "status", "--build"])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 1
    err = capsys.readouterr().err
    assert "изменено 1, отсутствует 1, лишних 1" in err and "uv.lock" in err
    assert "CANARY" not in err

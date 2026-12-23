import asyncio
import shutil
from functools import partial
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from test_memory import erase
from test_progress import ProgressWire, click
from test_telegram import ADDRESS, bind, packet, update

from ganesha import progress
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver, mark, show_card
from ganesha.engine import begin, complete
from ganesha.tools import ReadFile, Shell
from ganesha.turns import record
from ganesha.work import claim, finish, recover, settle


async def start(store: Database, job: int, turn: int, call: ToolCallPart) -> None:
    assert await store.run(lambda c: claim(c, job))
    await store.execute("UPDATE inbox SET received=received-10 WHERE id=?", job)
    response = ModelResponse([call], finish_reason="tool_call")
    await store.run(
        lambda c: record(c, job, "test", response, {"read_file": ReadFile, "shell": Shell}, None)
    )
    action = "test" if call.tool_name == "shell" else None
    assert await store.run(lambda c: begin(c, job, turn, 0, action, []))


@pytest.mark.parametrize("restore", [False, True])
async def test_forget_pending_summary(settings: Settings, tmp_path: Path, restore: bool) -> None:
    wire = ProgressWire()
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "вопрос", 17), update(3, "другой", 18))
        for job, name in enumerate(("lunar.md", "solar.md"), 1):
            route = ADDRESS.route(16 + job)
            await start(db, job, job, ToolCallPart("read_file", {"path": name}))
            await deliver(wire.bot, db, ADDRESS, route)
            await db.run(
                partial(complete, job=job, turn=job, index=0, state="done", result="CANARY")
            )
            await db.run(partial(finish, job=job, state="done"))
            await db.execute("UPDATE outbox SET retry_at=0 WHERE route=?", route)
            wire.edit_errors.append(429)
            await deliver(wire.bot, db, ADDRESS, route)
            assert name in (wire.edits.get_nowait().text or "")
        assert (
            len(
                await db.rows(
                    "SELECT job FROM outbox WHERE kind='summary' AND state='pending' AND retry_at>0"
                )
            )
            == 2
        )
        await packet(db, click(4))
        assert await db.rows("SELECT id FROM inbox WHERE answer LIKE 'Задание 1%'")
    backup = tmp_path / "before.db"
    if restore:
        shutil.copyfile(settings.database, backup)
    async with Database(settings.database) as db:
        await erase(db, "event:1")
        assert not await db.rows(
            "SELECT job FROM outbox WHERE route=? AND (body!='' OR retry_at!=0)", ADDRESS.route(17)
        )
    if restore:
        shutil.copyfile(backup, settings.database)
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.execute("UPDATE outbox SET retry_at=0")
        for topic in (17, 18):
            await deliver(wire.bot, db, ADDRESS, ADDRESS.route(topic))
        assert [wire.edits.get_nowait().text for _ in range(wire.edits.qsize())] == [
            (await db.rows("SELECT body FROM outbox WHERE route=?", ADDRESS.route(18)))[0][0]
        ]
        assert await db.rows("SELECT job FROM outbox WHERE body LIKE '%solar.md%' AND state='sent'")
        assert not await db.rows("SELECT id FROM inbox WHERE answer LIKE 'Задание 1%'")
        assert not await db.rows("SELECT job FROM outbox WHERE body LIKE '%lunar.md%'")
        assert "устарела" in await db.run(
            lambda c: progress.details(c, ADDRESS.route(17), 1001, "progress:1")
        )


@pytest.mark.parametrize("outcome", ["done", "unknown", "restart"])
async def test_stop_after_followup(store: Database, outcome: str) -> None:
    await bind(store, update(2, "долго", 17))
    await start(store, 1, 1, ToolCallPart("shell", {"command": "git log -1"}))
    await packet(store, update(3, "уточнение", 17), update(4, "/stop", 17))
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "started"
    text, final = await store.run(lambda c: progress.line(c, 1))
    assert not final and "Остановка запрошена" in text
    if outcome == "restart":
        await store.run(recover)
    else:
        await store.run(lambda c: complete(c, 1, 1, 0, outcome, "exit=0"))
        assert not (await store.run(lambda c: progress.line(c, 1)))[1]
        await store.run(lambda c: settle(c, 1))
    await store.run(lambda c: complete(c, 1, 1, 0, "done", "exit=0"))
    text, final = await store.run(lambda c: progress.line(c, 1))
    assert final
    if outcome == "done":
        assert "Работа остановлена" in text and "код 0" in text
    else:
        assert "нужна сверка" in text and "№1" in text and "остановлена" not in text


def test_private_heading() -> None:
    from ganesha.captions import file_label

    assert (
        file_label({"path": "story.md", "text": "# Скрытая переписка\nCANARY"}, True) == "story.md"
    )


def test_public_metadata() -> None:
    from ganesha.captions import file_label, page_label

    for title in (
        "Lucky Imaging Techniques",
        "Что нового в Python 3.13",
        "Modern Telescope Design",
    ):
        assert page_label("https://example.at/a", title) == f"«{title}» · example.at"
    assert page_label("https://observatory.ch") == "observatory.ch"
    assert file_label({"path": "report-2026.md"}, False) == "report-2026.md"


@pytest.mark.parametrize(
    "cmd",
    [
        "git log -1",
        "git diff --name-only",
        "uname -a",
        "mytool --help",
        "other-tool --version",
        "git log -5 --oneline",
    ],
)
async def test_simple_command(store: Database, cmd: str) -> None:
    await bind(store, update(2, "команда", 17))
    await start(store, 1, 1, ToolCallPart("shell", {"command": cmd}))
    await store.run(lambda c: complete(c, 1, 1, 0, "done", "exit=7\nCANARY"))
    for terminal in (True, False):
        text = (await store.run(partial(progress.feed, task=1, terminal=terminal))).card()
        assert f"{cmd} · код 7" in text and "CANARY" not in text


async def test_forget_followup_during_edit(store: Database) -> None:
    wire = ProgressWire()
    route = ADDRESS.route(17)
    await bind(store, update(2, "долго", 17))
    await start(store, 1, 1, ToolCallPart("read_file", {"path": "lunar.md"}))
    await deliver(wire.bot, store, ADDRESS, route)
    await packet(store, update(3, "ещё", 17))
    await store.run(lambda c: settle(c, 1))
    await store.run(lambda c: finish(c, 3, "cancelled"))
    await store.execute("UPDATE outbox SET retry_at=0")
    card = await store.run(lambda c: progress.take_card(c, route))
    assert isinstance(card, progress.Card)
    await erase(store, "event:3")
    await show_card(wire.bot, store, ADDRESS, route, card)
    await store.run(lambda c: mark(c, card.job, 0, "pending", retry=5))
    await store.run(recover)
    assert await deliver(wire.bot, store, ADDRESS, route) is None
    assert wire.edits.empty() and wire.sent.qsize() == 1
    assert not await store.rows(
        "SELECT job FROM outbox WHERE body!='' OR state IN ('sending','pending') OR retry_at>0"
    )


async def test_cancel_worker_before_summary(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_engine import Script, shell

    from ganesha.engine import Engine
    from ganesha.tools import Context

    started, stopping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def blocked(self: Shell, ctx: Context) -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopping.set()
            await release.wait()
        raise AssertionError

    monkeypatch.setattr(Shell, "execute", blocked)
    wire = ProgressWire()
    route = ADDRESS.route(17)
    await bind(store, update(2, "команда", 17))
    await store.execute("UPDATE inbox SET received=received-10")
    engine = Engine(settings, store, Script(shell("git log -3")).direct)
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        worker = group.create_task(engine.run(1))
        try:
            await started.wait()
            await deliver(wire.bot, store, ADDRESS, route)
            await packet(store, update(3, "поправка", 17), update(4, "/stop", 17))
            await stopping.wait()
            assert not worker.done()
            await deliver(wire.bot, store, ADDRESS, route)
            await store.execute("UPDATE outbox SET retry_at=0")
            await deliver(wire.bot, store, ADDRESS, route)
            pending = wire.edits.get_nowait().text or ""
            assert "Остановка запрошена" in pending and "остановлена" not in pending
        finally:
            release.set()
    await deliver(wire.bot, store, ADDRESS, route)
    wire.edit_errors.append(429)
    await store.execute("UPDATE outbox SET retry_at=0")
    await deliver(wire.bot, store, ADDRESS, route)
    await store.run(recover)
    await store.execute("UPDATE outbox SET retry_at=0 WHERE kind='summary'")
    await deliver(wire.bot, store, ADDRESS, route)
    for _ in range(2):
        text = wire.edits.get_nowait().text or ""
        assert "нужна сверка" in text and "№1" in text and "остановлена" not in text
    assert await store.rows("SELECT job FROM outbox WHERE kind='summary' AND state='sent'")


def test_filter_before_shortening() -> None:
    from ganesha.captions import command, file_label, page_label

    for raw in (
        "git log -1 --format=CANARY",
        "git diff --name-only /tmp/CANARY",
        "git log -1 CANARY",
        "mytool --help --password CANARY",
        "uname -a\nCANARY",
        "other --version\u202eCANARY",
        "git log -1 | cat",
        "git diff --name-only $(id)",
        "python -c print",
        "echo hello",
        "git show user@example.org",
        "git log -123456789",
        "secret-tool --help",
    ):
        for terminal in (True, False):
            label = command(raw, terminal=terminal)
            assert label in {"Команда", raw.split()[0] + " · аргументы скрыты"}
    for marker in ("CANARY", "Private", "Token", "\x1b", "\u200b", "test@example.org", "123456789"):
        title = "Введение в практические наблюдения далёких планет " + marker
        assert page_label("https://example.at/a", title) == "example.at"
        name = "observations-astronomy-photography-night-" + marker + ".md"
        assert file_label({"path": name}, False) == "файл"
    assert file_label({"path": "notes/summary_42.csv"}, False) == "summary_42.csv"
    assert page_label("https://example.co.nz/path?q=CANARY") == "example.co.nz"


async def test_filter_before_storage(store: Database) -> None:
    from ganesha.tools import WriteFile

    await bind(store, update(2, "CANARY", 17))
    await store.run(lambda c: claim(c, 1))
    await store.execute("UPDATE inbox SET received=received-10")
    response = ModelResponse(
        [
            ToolCallPart("shell", {"command": "git log -1 --format=CANARY"}),
            ToolCallPart(
                "write_file",
                {"path": "CANARY/report-2026.md", "text": "# Встреча в пятницу\nCANARY"},
            ),
        ],
        finish_reason="tool_call",
    )
    await store.run(
        lambda c: record(c, 1, "test", response, {"shell": Shell, "write_file": WriteFile}, None)
    )
    await store.run(lambda c: begin(c, 1, 1, 0, "a", []))
    await store.run(lambda c: complete(c, 1, 1, 0, "done", "exit=3\nCANARY"))
    await store.run(lambda c: begin(c, 1, 1, 1, "b", []))
    card = await store.run(lambda c: progress.take_card(c, ADDRESS.route(17)))
    assert isinstance(card, progress.Card)
    saved = (await store.rows("SELECT body FROM outbox WHERE kind='progress'"))[0][0]
    cli = (await store.run(lambda c: progress.feed(c, 1, terminal=True))).card()
    for text in (saved, card.text, cli):
        assert "report-2026.md" in text and "код 3" in text
        assert "Встреча" not in text and "CANARY" not in text


async def test_uncertain_followup_has_own_number(store: Database) -> None:
    await bind(store, update(2, "долго", 17))
    assert await store.run(lambda c: claim(c, 1))
    await packet(store, update(3, "ещё", 17))
    await store.run(lambda c: settle(c, 1))
    await start(store, 2, 1, ToolCallPart("shell", {"command": "uname -a"}))
    await packet(store, update(4, "поправка", 17), update(5, "/stop", 17))
    await store.run(recover)
    for terminal in (True, False):
        snapshot = await store.run(partial(progress.feed, task=1, terminal=terminal))
        assert snapshot.final and "№2" in snapshot.status and "нужна сверка" in snapshot.status
        assert "№1" not in snapshot.status and "№3" not in snapshot.status


async def test_sent_progress_cannot_revive(settings: Settings) -> None:
    wire = ProgressWire()
    route = ADDRESS.route(17)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "вопрос", 17))
        await start(db, 1, 1, ToolCallPart("read_file", {"path": "lunar.md"}))
        await deliver(wire.bot, db, ADDRESS, route)
        await db.run(lambda c: finish(c, 1, "done"))
        await erase(db, "event:1")
        assert not await db.rows("SELECT job FROM outbox WHERE body!=''")
        assert await deliver(wire.bot, db, ADDRESS, route) is None
        # Состояние старой версии, которая уже применила журнал без очистки карточки.
        await db.execute("UPDATE inbox SET status='done' WHERE source='progress'")
        await db.execute("UPDATE outbox SET body='lunar.md' WHERE kind='progress'")
    async with Database(settings.database) as db:
        await db.run(recover)
        assert not await db.rows("SELECT job FROM outbox WHERE body!=''")
        assert await deliver(wire.bot, db, ADDRESS, route) is None
        assert wire.edits.empty() and wire.sent.qsize() == 1


def test_private_file_captions() -> None:
    from ganesha.captions import file_label

    for writing in (True, False):
        for path in ("private/PIN-1234.txt", "private/report-2026.md", "notes/pin-1234.txt"):
            assert file_label({"path": path}, writing) == "файл"
        assert file_label({"path": "notes/report-2026.md"}, writing) == "report-2026.md"

import asyncio
from functools import partial
from typing import Any, cast

import pytest
from aiogram import Bot
from aiogram.methods import AnswerCallbackQuery, EditMessageText, TelegramMethod
from aiogram.types import LinkPreviewOptions, Message, Update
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
        self.topics: dict[int, int | None] = {}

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
            result = message(
                method.message_id,
                method.text,
                self.topics.get(method.message_id, 17),
                **{"from": BOT},
            )
            return cast(T, Message.model_validate(result))
        sent = await super().make_request(bot, method, timeout)
        if isinstance(sent, Message):
            self.topics[sent.message_id] = sent.message_thread_id
        return sent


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
        assert first.reply_markup is None
        await wait_db(store, "SELECT 1 FROM outbox WHERE kind='progress' AND state='sent'")
        start.set()
        await wait_db(store, "SELECT 1 FROM calls WHERE state='done'")
        await wait_db(
            store, "SELECT 1 FROM outbox WHERE body LIKE '✅ Прочитал файл%' AND state='sent'"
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
        assert item.text and "✅ Прочитал файл" in item.text and "Ответ готов · " in item.text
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


async def test_card_edit_after_restart_and_stop(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = ProgressWire()
    route = ADDRESS.route(17)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "долго", 17))
        await db.run(lambda c: claim(c, 1))
        await db.execute("UPDATE inbox SET received=received-10")
        now = (await db.rows("SELECT received FROM inbox WHERE id=1"))[0][0] + 10
        monkeypatch.setattr("time.time", lambda: now)
        await deliver(wire.bot, db, ADDRESS, route)
        assert wire.sent.qsize() == 1
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.run(lambda c: claim(c, 1))
        assert await deliver(wire.bot, db, ADDRESS, route) == 5 and wire.edits.empty()
        await packet(db, update(3, "уточняю", 17))
        await db.run(lambda c: settle(c, 1))
        await db.run(lambda c: claim(c, 3))
        await db.execute("UPDATE outbox SET retry_at=0")
        assert await deliver(wire.bot, db, ADDRESS, route) == 5 and wire.edits.empty()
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
    assert item.message_id == 1001 and item.text and item.text.startswith("Ответ готов · ")
    assert (await store.rows("SELECT state FROM outbox WHERE kind='summary'"))[0][0] == "sent"


@pytest.mark.parametrize("code", [0, 128])
async def test_command_history(store: Database, code: int) -> None:
    from ganesha.engine import begin, complete
    from ganesha.tools import Shell
    from ganesha.turns import record

    await bind(store, update(2, "вопрос", 17))
    await store.run(lambda c: claim(c, 1))
    await store.execute("UPDATE inbox SET received=received-12")
    response = ModelResponse(
        [ToolCallPart("shell", {"command": "git status --short"})], finish_reason="tool_call"
    )
    await store.run(lambda c: record(c, 1, "test", response, {"shell": Shell}, None))
    await store.run(lambda c: begin(c, 1, 1, 0, "test", []))
    text, final = await store.run(lambda c: progress.line(c, 1))
    assert not final and "⏳ git status --short" in text
    state = "failed" if code else "done"
    await store.run(lambda c: complete(c, 1, 1, 0, state, f"exit={code}\nCANARY"))
    await store.run(lambda c: finish(c, 1, state))
    text, final = await store.run(lambda c: progress.line(c, 1))
    assert final and "CANARY" not in text
    icon = "❌" if code else "✅"
    assert f"{icon} git status --short · код {code}" in text


async def test_timeline(store: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    from ganesha.engine import begin, complete
    from ganesha.research import Extract
    from ganesha.tools import ReadFile, Shell, WriteFile
    from ganesha.turns import record

    wire = ProgressWire()
    route = ADDRESS.route(17)
    await bind(store, update(2, "CANARY", 17))
    await store.run(lambda c: claim(c, 1))
    start = (await store.rows("SELECT received FROM inbox WHERE id=1"))[0][0]
    now = start + 3
    monkeypatch.setattr("time.time", lambda: now)
    assert await deliver(wire.bot, store, ADDRESS, route) == 1
    assert wire.sent.empty()
    urls = ["https://example.org/a?q=CANARY", "https://example.net/b"]
    response = ModelResponse(
        [
            ThinkingPart("CANARY"),
            ToolCallPart("extract", {"urls": urls}),
            ToolCallPart("shell", {"command": "git status --short"}),
            ToolCallPart("read_file", {"path": "/home/CANARY/observations.csv"}),
            ToolCallPart(
                "write_file", {"path": "notes/lunar.md", "text": "# Лунный рельеф\nCANARY"}
            ),
        ],
        finish_reason="tool_call",
    )
    await store.run(
        lambda c: record(
            c, 1, "test", response, {t.name: t for t in (Shell, ReadFile, WriteFile, Extract)}, None
        )
    )

    async def begin_step(n: int) -> None:
        await store.run(lambda c: begin(c, 1, 1, n, None))

    async def end_step(n: int) -> None:
        await store.run(lambda c: complete(c, 1, 1, n, "done", "exit=0\nCANARY"))

    await begin_step(0)
    await store.execute("""INSERT INTO web(job,turn,ordinal,operation,fingerprint,sent_keys,state,refs,found)
        VALUES(1,1,0,'extract','x','[]','done','[{"source":1,"duplicate":false},{"source":2,"duplicate":false}]',1)""")
    await store.execute(
        """INSERT INTO sources(request,cache_key,data) VALUES
        (1,'a',json_object('url',?,'title','Лунный свет','full_content','CANARY')),
        (1,'b',json_object('url',?,'title','Оптика','error','CANARY'))""",
        *urls,
    )
    await end_step(0)
    await begin_step(1)
    await end_step(1)
    await begin_step(2)
    now += 1
    await deliver(wire.bot, store, ADDRESS, route)
    first = wire.sent.get_nowait()
    assert first.disable_notification and first.reply_markup is None
    assert isinstance(first.link_preview_options, LinkPreviewOptions)
    assert first.link_preview_options.is_disabled
    assert first.text.splitlines() == [
        "✅ Прочитал «Лунный свет» · example.org",
        "⚠️ Не открыл «Оптика» · example.net",
        "✅ git status --short · код 0",
        "📖 Читаю observations.csv",
    ]
    await end_step(2)
    await begin_step(3)
    assert await deliver(wire.bot, store, ADDRESS, route) == 2
    now += 2
    await deliver(wire.bot, store, ADDRESS, route)
    edit = wire.edits.get_nowait()
    assert edit.text and edit.text.endswith("✍️ Пишу lunar.md")
    assert edit.reply_markup is None and "CANARY" not in edit.text
    now += 6
    await end_step(3)
    await store.run(lambda c: finish(c, 1, "done", "Ответ"))
    await deliver(wire.bot, store, ADDRESS, route)
    assert wire.sent.get_nowait().text == "Ответ"
    await deliver(wire.bot, store, ADDRESS, route)
    last = wire.edits.get_nowait()
    assert last.message_id == edit.message_id == 1001
    assert last.text and last.text.endswith("✅ Записал lunar.md\nОтвет готов · 12 с")
    assert "CANARY" not in last.text and "Не открыл" in last.text
    assert wire.sent.empty() and wire.edits.empty()


async def test_stop_is_not_completion(store: Database) -> None:
    from ganesha.engine import begin, complete
    from ganesha.tools import ReadFile
    from ganesha.turns import record

    await bind(store, update(2, "долго", 17))
    await store.run(lambda c: claim(c, 1))
    response = ModelResponse(
        [ToolCallPart("read_file", {"path": "data.csv"})], finish_reason="tool_call"
    )
    await store.run(lambda c: record(c, 1, "test", response, {"read_file": ReadFile}, None))
    await store.run(lambda c: begin(c, 1, 1, 0, None))
    await packet(store, update(3, "/stop", 17))
    text, final = await store.run(lambda c: progress.line(c, 1))
    assert "Остановка запрошена" in text and not final
    await store.run(lambda c: settle(c, 1))
    await store.run(lambda c: complete(c, 1, 1, 0, "done", "CANARY"))
    text, final = await store.run(lambda c: progress.line(c, 1))
    assert "Работа остановлена" in text and final
    assert "✅" not in text and "CANARY" not in text


@pytest.mark.parametrize("timed_out", [True, False])
async def test_unknown_command(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, timed_out: bool
) -> None:
    from test_engine import Script, enqueue, shell

    from ganesha.tools import Context, Shell

    async def lost(self: Shell, ctx: Context) -> str:
        raise TimeoutError("CANARY") if timed_out else OSError("CANARY")

    monkeypatch.setattr(Shell, "execute", lost)
    job = await enqueue(store)
    await Engine(settings, store, Script(shell("git status --short")).direct).run(job)
    text, final = await store.run(lambda c: progress.line(c, job))
    assert final and "исход неизвестен" in text and ("тайм-аут" in text) == timed_out
    assert "✅" not in text and "CANARY" not in text
    answer = (await store.rows("SELECT answer FROM inbox WHERE id=?", job))[0][0]
    assert "ganesha inspect 1" in answer and "CANARY" not in answer


def test_caption_boundaries() -> None:
    from ganesha.captions import command, file_label, page_label

    for raw in (
        "git status --short; echo CANARY",
        "curl -H 'Authorization: Bearer CANARY'",
        "X=CANARY git status",
        "bash -c 'echo CANARY'",
        "cat <<EOF\nCANARY\nEOF",
        "git $(cat CANARY)",
        "git status --short\x1b[2KCANARY",
        "curl https://example.org/?q=CANARY",
        "git status --short" + " " * 500 + "; CANARY",
        "CANARY",
    ):
        for terminal in (True, False):
            assert command(raw, terminal=terminal) == "Команда"
    for raw in ("git add CANARY", "cat /home/CANARY/data", "echo CANARY"):
        assert command(raw, terminal=False) == raw.split()[0] + " · аргументы скрыты"
    for marker in (
        "API_TOKEN",
        "Bearer value",
        "CANARY",
        "a@b.org",
        "<b>data</b>",
        "a\u202eb",
        "1234567890",
        "секрет",
    ):
        assert file_label({"path": marker + ".md"}, False) == "файл"
        assert file_label({"path": "note.md", "text": "# " + marker}, True) == "note.md"
        assert page_label("https://example.org/" + marker, marker) in {"example.org", "страницу"}
    assert page_label("https://user:CANARY@example.org/", "Оптика") == "страницу"
    assert page_label("https://CANARY.example.org/?p=CANARY") == "example.org"
    assert "…" in page_label(
        "https://example.org", "Наблюдения за движением планет в солнечной системе"
    )
    assert "без запуска" in progress.shell_status("rejected", "CANARY", "Команда")
    assert "исход неизвестен" in progress.shell_status("unknown", "exit=0", "Команда")
    assert progress.titles("mcp__CANARY__action") == ("Запрашиваю MCP", "Запрос MCP")


@pytest.mark.parametrize("mode", ["tty", "quiet", "stdin", "stdout", "stderr"])
async def test_local_output(
    settings: Settings,
    store: Database,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    import sys
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager

    from test_engine import Script, final, shell

    from ganesha.cli import local_chat
    from ganesha.tools import Context, Shell

    @asynccontextmanager
    async def connected(config: Settings, storage: Database) -> AsyncIterator[Direct]:
        yield Script(shell("git status --short"), final("Итог")).direct

    async def execute(self: Shell, ctx: Context) -> str:
        await store.execute("UPDATE inbox SET received=unixepoch()-12 WHERE id=?", ctx.job)
        return "exit=0\nCANARY"

    monkeypatch.setattr("ganesha.direct.Router", connected)
    monkeypatch.setattr(Shell, "execute", execute)
    for name in ("stdin", "stdout", "stderr"):
        monkeypatch.setattr(getattr(sys, name), "isatty", lambda name=name: name != mode)
    await local_chat(store, settings, "CANARY", quiet=mode == "quiet")
    out, err = capsys.readouterr()
    assert out == "Итог\n"
    if mode == "tty":
        assert "✅ $ git status --short · код 0" in err
        assert err.count("код 0") == 1 and "\r\x1b[2K" in err
        assert "CANARY" not in err and err.endswith("Ответ готов\n")
    else:
        assert err == ""


def test_parallel_and_repeats(capsys: pytest.CaptureFixture[str]) -> None:
    from ganesha.progress import Feed, Step
    from ganesha.terminal_progress import Display

    history = [Step((1, i, 0), "✅ Прочитал data.csv") for i in range(8)]
    problem = Step((1, 9, 0), "⚠️ Не открыл страницу", problem=True)
    job = Step((2, 0, 0), "⏳ git status --short", active=True)
    page = Step((3, 0, 0), "📖 Читаю «Оптика» · example.net", active=True)
    snapshot = Feed([job, page, *history, problem], "", False, 12)
    assert snapshot.card().splitlines() == [
        problem.text,
        "✅ Прочитал data.csv ×8",
        page.text,
        job.text,
    ]
    display = Display()
    display.draw(
        Feed([Step((2, 0, 0), "✅ $ git status --short · код 0")], "💭 Готовлю ответ", False, 12)
    )
    display.draw(Feed([page], "", False, 15))
    assert capsys.readouterr().err == (
        "00:12  ✅ $ git status --short · код 0\n00:12  💭 Готовлю ответ"
        "\r\x1b[2K00:15  📖 Читаю «Оптика» · example.net"
    )


async def test_finish_before_scheduled_card(
    store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = ADDRESS.route(17)
    wire = ProgressWire()
    await bind(store, update(2, "Вопрос", 17))
    await store.run(lambda c: claim(c, 1))
    start = (await store.rows("SELECT received FROM inbox WHERE id=1"))[0][0]
    now = start + 3
    monkeypatch.setattr("time.time", lambda: now)
    assert await deliver(wire.bot, store, ADDRESS, route) == 1
    await store.run(lambda c: finish(c, 1, "done", "Ответ"))
    now += 10
    await deliver(wire.bot, store, ADDRESS, route)
    assert await deliver(wire.bot, store, ADDRESS, route) is None
    assert wire.sent.get_nowait().text == "Ответ" and wire.sent.empty() and wire.edits.empty()


async def test_delivery_status(store: Database) -> None:
    from ganesha.cli import status

    await bind(store, update(2, "CANARY", 17))
    await store.run(lambda c: finish(c, 1, "done", "CANARY"))
    for state, label in [
        ("sending", "жду подтверждения"),
        ("pending", "ожидается повтор доставки"),
        ("unknown", "исход неизвестен, нужна сверка"),
        ("failed", "доставка отклонена"),
    ]:
        await store.execute("UPDATE outbox SET state=?,retry_at=10,error='CANARY'", state)
        report = await store.run(status)
        assert f"1/1 {state} · {label}" in report and "CANARY" not in report
        if state == "unknown":
            assert "повтор" not in report

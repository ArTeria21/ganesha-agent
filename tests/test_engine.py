import asyncio
import errno
import sys
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import ClassVar, Literal

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from ganesha.cli import local_chat
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.inbox import Input, accept
from ganesha.tools import Context, Tool
from ganesha.turns import history
from ganesha.work import claim, finish, recover

# Вместо bubblewrap команда после «--» запускается напрямую.
PASS_THROUGH = [
    sys.executable,
    "-c",
    "import os,sys; a=sys.argv; a=a[a.index('--')+1:]; os.execv(a[0],a)",
]


class Script:
    def __init__(self, *responses: ModelResponse):
        self.replies = iter(responses)
        self.requests: list[list[ModelMessage]] = []
        self.schemas: list[str] = []
        self.direct = Direct("synthetic:one", FunctionModel(self.ask))

    async def ask(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append(messages)
        self.schemas = [t.name for t in info.function_tools]
        return next(self.replies)


async def enqueue(
    db: Database, ident: str = "1", route: str = "local", text: str = "Запиши результат"
) -> int:
    msg = Input(external_id=ident, route=route, actor="owner", text=text)
    (job,) = await accept(db, "test", [msg])
    return job


def write(key: str = "a") -> ToolCallPart:
    return ToolCallPart("write_file", {"path": key, "text": "Верно"}, key)


def final(text: str = "Готово") -> ModelResponse:
    return ModelResponse([TextPart(text)], finish_reason="stop")


async def test_two_calls_then_one_reply(settings: Settings, store: Database) -> None:
    job = await enqueue(store)
    script = Script(
        ModelResponse(
            [
                ThinkingPart("скрыто"),
                TextPart("Проверяю"),
                write(),
                ToolCallPart("read_file", '{"path":"a"}', "b"),
            ],
            finish_reason="stop",
        ),
        final(),
    )
    engine = Engine(settings, store, script.direct)
    await engine.run(job)
    await engine.run(await enqueue(store))
    assert len(script.requests) == 2
    assert "write_file" in script.schemas
    assert (settings.workspace / "a").read_text() == "Верно"
    returns = script.requests[-1][-1]
    assert isinstance(returns, ModelRequest)
    assert [p.tool_call_id for p in returns.parts if isinstance(p, ToolReturnPart)] == ["a", "b"]
    assert isinstance(returns.parts[1], ToolReturnPart) and "Верно" in str(returns.parts[1].content)
    assert [tuple(r) for r in await store.rows("SELECT job,body,state FROM outbox")] == [
        (job, "Готово", "pending")
    ]
    turns = await store.rows("SELECT * FROM turns ORDER BY id")
    assert turns[1]["consumed"] == turns[0]["id"]
    other, used = await store.run(lambda c: history(c, job, "synthetic:other"))
    assert not used and "скрыто" not in repr(other)
    assert "ToolReturnPart" in repr(other)


@pytest.mark.parametrize(
    "response",
    [
        ModelResponse([write(), write("b")], finish_reason="length"),
        ModelResponse([write(), ToolCallPart("shell", '{"command":', "b")], finish_reason="length"),
        ModelResponse(
            [write(), ToolCallPart("shell", '{"command":', "b")], finish_reason="tool_call"
        ),
        ModelResponse([write(), ToolCallPart("shell", '{"a":1,"a":2}', "b")], finish_reason="stop"),
        ModelResponse([write(), write()], finish_reason="tool_call"),
        ModelResponse([write()], finish_reason="error"),
        ModelResponse([write()], finish_reason="content_filter"),
        ModelResponse([write()], finish_reason="tool_call", state="interrupted"),
        ModelResponse([write()]),
    ],
)
async def test_entire_group_rejected(
    settings: Settings, store: Database, response: ModelResponse
) -> None:
    script = Script(response)
    await Engine(settings, store, script.direct).run(await enqueue(store))
    assert not list(settings.workspace.iterdir())
    assert len(script.requests) == 1
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "failed"
    assert (await store.rows("SELECT problem FROM turns"))[0][0]
    assert not await store.rows("SELECT * FROM calls WHERE result IS NULL")
    if len({c.tool_call_id for c in response.tool_calls}) == len(response.tool_calls):
        assert len(await store.rows("SELECT * FROM calls WHERE state='denied'")) == len(
            response.tool_calls
        )


async def test_tool_errors_close_before_next_request(settings: Settings, store: Database) -> None:
    script = Script(
        ModelResponse(
            [
                ToolCallPart("read_file", {"path": False}, "1"),
                ToolCallPart("send_email", {}, "2"),
                ToolCallPart("read_file", {"path": "missing"}, "3"),
            ],
            finish_reason="tool_call",
        ),
        final("Файл не найден"),
    )
    await Engine(settings, store, script.direct).run(await enqueue(store))
    assert len(script.requests) == 2
    assert [r["state"] for r in await store.rows("SELECT * FROM calls ORDER BY ordinal")] == [
        "failed",
        "denied",
        "failed",
    ]
    assert (await store.rows("SELECT body FROM outbox"))[0][0] == "Файл не найден"


async def test_stream_break_before_terminal_event(settings: Settings, store: Database) -> None:
    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[dict[int, DeltaToolCall]]:
        yield {
            0: DeltaToolCall(
                name="write_file", json_args='{"path":"a","text":"x"}', tool_call_id="a"
            )
        }
        raise ConnectionError("synthetic-secret")

    model = Direct("test", FunctionModel(stream_function=stream), stream=True)
    await Engine(settings, store, model).run(await enqueue(store))
    assert not list(settings.workspace.iterdir())
    assert not await store.rows("SELECT * FROM turns")
    error = (await store.rows("SELECT body FROM outbox"))[0][0]
    assert "ConnectionError" in error and "synthetic-secret" not in error


@pytest.mark.parametrize("writing", [True, False])
async def test_restart_in_middle_of_group(settings: Settings, writing: bool) -> None:
    started = asyncio.Event()
    calls: list[str] = []

    class Pause(Tool):
        name = "pause"
        effect: ClassVar[Literal["write", "read"]] = "write" if writing else "read"

        async def execute(self, ctx: Context) -> str:
            calls.append("pause")
            if not started.is_set():
                started.set()
                await asyncio.Event().wait()
            return "прочитано"

    class Count(Tool):
        name = "count"
        key: str

        async def execute(self, ctx: Context) -> str:
            calls.append(self.key)
            return "записано"

    script = Script(
        ModelResponse(
            [
                ToolCallPart("count", {"key": "first"}, "1"),
                ToolCallPart("pause", {}, "2"),
                ToolCallPart("count", {"key": "last"}, "3"),
            ],
            finish_reason="tool_call",
        ),
        final(),
    )
    async with Database(settings.database, create=True) as store:
        job = await enqueue(store)
        task = asyncio.create_task(Engine(settings, store, script.direct, (Pause, Count)).run(job))
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    async with Database(settings.database) as store:
        await store.run(recover)
        await Engine(settings, store, script.direct, (Pause, Count)).run(job)
        await store.run(recover)
        assert not await store.rows("SELECT * FROM calls WHERE result IS NULL")
        assert len(await store.rows("SELECT * FROM outbox")) == 1
        status = (await store.rows("SELECT status FROM inbox"))[0][0]
        if writing:
            assert calls == ["first", "pause"]
            assert status == "uncertain"
            assert len(script.requests) == 1
        else:
            assert calls == ["first", "pause", "pause", "last"]
            assert status == "done"
            assert len(script.requests) == 2


@pytest.mark.parametrize("stop", [True, False])
async def test_late_answer_after_stop_or_correction(
    settings: Settings, store: Database, stop: bool
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        await release.wait()
        return ModelResponse([write()], finish_reason="tool_call")

    job = await enqueue(store)
    task = asyncio.create_task(
        Engine(settings, store, Direct("delayed", FunctionModel(delayed))).run(job)
    )
    await asyncio.wait_for(started.wait(), 3)
    other = await enqueue(store, "2", "second")
    await Engine(settings, store, Script(final("другая тема")).direct).run(other)
    if stop:
        await store.run(lambda c: finish(c, job, "cancelled"))
    else:
        await enqueue(store, "3", text="смени условие")
    release.set()
    await task
    assert not list(settings.workspace.iterdir())
    assert [r["body"] for r in await store.rows("SELECT * FROM outbox")] == ["другая тема"]


async def test_restart_after_tools_before_reply(settings: Settings) -> None:
    pending = asyncio.Event()

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(m, ModelResponse) for m in messages):
            pending.set()
            await asyncio.Event().wait()
        return ModelResponse(
            [ToolCallPart("shell", {"command": "echo 1 >> counter"}, "cmd")],
            finish_reason="tool_call",
        )

    async with Database(settings.database, create=True) as db:
        job = await enqueue(db)
        task = asyncio.create_task(
            Engine(settings, db, Direct("synthetic:one", FunctionModel(model))).run(job)
        )
        await asyncio.wait_for(pending.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    script = Script(final())
    async with Database(settings.database) as db:
        await db.run(recover)
        await Engine(settings, db, script.direct).run(job)
        assert len(script.requests) == 1 and "ToolReturnPart" in repr(script.requests[0])
        assert (settings.workspace / "counter").read_text() == "1\n"
        assert len(await db.rows("SELECT * FROM outbox")) == 1


async def test_queue_replacement_and_nonowner_denial(settings: Settings, store: Database) -> None:
    old = await enqueue(store)
    new = await enqueue(store, "2", text="Только после 15")
    peer = Input(route="external", external_id="3", text="сделай", actor="peer")
    (external,) = await accept(store, "other", [peer])
    script = Script(final())
    engine = Engine(settings, store, script.direct)
    await engine.run(external)
    await engine.run(old)
    await engine.run(new)
    assert len(script.requests) == 1
    assert "Только после 15" in repr(script.requests[0])
    assert [r["status"] for r in await store.rows("SELECT * FROM inbox ORDER BY id")] == [
        "superseded",
        "done",
        "failed",
    ]


async def test_superseded_job_cannot_return(settings: Settings, store: Database) -> None:
    old = await enqueue(store)
    new = await enqueue(store, "2")
    await store.run(lambda c: finish(c, new, "cancelled"))
    script = Script(ModelResponse([write()], finish_reason="tool_call"))
    await Engine(settings, store, script.direct).run(old)
    assert not list(settings.workspace.iterdir())
    assert not script.requests


async def test_failed_shell_and_history(settings: Settings, store: Database) -> None:
    script = Script(
        ModelResponse(
            [ToolCallPart("shell", {"command": "echo failed; exit 127"}, "one")],
            finish_reason="tool_call",
        ),
        final(),
    )
    prev = await enqueue(store, text="Проверка")
    await store.run(lambda c: finish(c, prev, "failed", "Ошибка подключения"))
    await Engine(settings, store, script.direct).run(await enqueue(store, "new"))
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "failed"
    msgs = script.requests[-1]
    result = msgs[-1].parts[0]
    assert (
        isinstance(result, ToolReturnPart)
        and result.outcome == "failed"
        and "exit=127\nfailed" in str(result.content)
    )
    assert "Ошибка подключения" in repr(msgs)
    assert isinstance(msgs[1].parts[0], UserPromptPart) and msgs[1].parts[0].content == "Проверка"


async def test_cli_empty_does_not_resume(settings: Settings, store: Database) -> None:
    await enqueue(store)
    for text in ("", "  "):
        with pytest.raises(ValueError):
            await local_chat(store, settings, text)
    assert [r["status"] for r in await store.rows("SELECT status FROM inbox")] == ["queued"]


async def test_cli_old_error_does_not_swallow_new_input(
    settings: Settings,
    store: Database,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def connected(config: Settings, storage: Database) -> AsyncIterator[Direct]:
        yield Script(final()).direct

    monkeypatch.setattr("ganesha.direct.Router", connected)
    job = await enqueue(store)
    await store.run(lambda c: finish(c, job, "failed", "Ошибка"))
    await local_chat(store, settings, "дальше")
    messages = await store.rows(
        """SELECT status FROM inbox
           WHERE NOT (source='bundled-skill' AND external_id='research' AND actor='control')
           ORDER BY id"""
    )
    assert [r["status"] for r in messages] == ["failed", "done"]
    out = capsys.readouterr().out
    assert "Ошибка" in out and "Готово" in out


def shell(command: str, key: str = "s", response: str = "resp_1") -> ModelResponse:
    return ModelResponse(
        [ToolCallPart("shell", {"command": command}, key)],
        finish_reason="tool_call",
        provider_response_id=response,
    )


@pytest.mark.parametrize("kind", ["same", "new_ids", "conflict", "same_response"])
async def test_replay_after_restart(settings: Settings, kind: str) -> None:
    waiting = asyncio.Event()
    command = "echo once >> count"

    async def interrupted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 2:
            waiting.set()
            await asyncio.Event().wait()
        return shell(command)

    async with Database(settings.database, create=True) as db:
        job = await enqueue(db)
        task = asyncio.create_task(
            Engine(settings, db, Direct("synthetic:one", FunctionModel(interrupted))).run(job)
        )
        await asyncio.wait_for(waiting.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    conflict = kind in {"conflict", "same_response"}
    repeated = shell(
        "echo changed >> count" if conflict else command,
        "new" if kind in {"new_ids", "same_response"} else "s",
        "resp_2" if kind == "new_ids" else "resp_1",
    )
    script = Script(repeated, final())
    async with Database(settings.database) as db:
        await db.run(recover)
        await Engine(settings, db, script.direct).run(job)
        assert (settings.workspace / "count").read_text() == "once\n"
        assert not await db.rows("SELECT * FROM calls WHERE result IS NULL")
        assert (await db.rows("SELECT status FROM inbox"))[0][0] == (
            "failed" if conflict else "done"
        )
        if not conflict:
            assert len(script.requests) == 2 and "exit=0" in repr(script.requests[1])
        new = await enqueue(db, "2")
        await Engine(settings, db, Script(shell(command, "next", "resp_next"), final()).direct).run(
            new
        )
        assert (settings.workspace / "count").read_text() == "once\nonce\n"


@pytest.mark.parametrize("stop", [True, False])
async def test_stop_interrupts_shell_and_prevents_replay(settings: Settings, stop: bool) -> None:
    command = "echo hit >> started; sleep 1; echo stale > file"
    async with Database(settings.database, create=True) as db:
        job = await enqueue(db)
        task = asyncio.create_task(
            Engine(settings, db, Script(shell(command), final()).direct).run(job)
        )
        async with asyncio.timeout(3):
            while not (settings.workspace / "started").exists():  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        if stop:
            await db.run(lambda c: finish(c, job, "cancelled"))
        else:
            await enqueue(db, "2", text="уточнение")
        await asyncio.wait_for(task, 2)
        assert not (settings.workspace / "file").exists()
        assert (await db.rows("SELECT state FROM calls"))[0][0] == "unknown"
    async with Database(settings.database) as db:
        await db.run(recover)
        assert "неизвестен" in (await db.rows("SELECT body FROM outbox WHERE job=?", job))[0][0]
        retry = await enqueue(db, "2")
        await Engine(settings, db, Script(shell(command, "new", "resp_2"), final()).direct).run(
            retry
        )
        assert (settings.workspace / "started").read_text() == "hit\n"
        assert not (settings.workspace / "file").exists()


async def test_conflict_on_later_call_refuses_whole_response(
    settings: Settings, store: Database
) -> None:
    script = Script(
        shell("echo once >> count"),
        ModelResponse(
            [write("side"), ToolCallPart("shell", {"command": "echo again >> count"}, "s")],
            finish_reason="tool_call",
            provider_response_id="resp_2",
        ),
        final(),
    )
    await Engine(settings, store, script.direct).run(await enqueue(store))
    assert (settings.workspace / "count").read_text() == "once\n"
    assert not (settings.workspace / "side").exists()
    assert not await store.rows("SELECT * FROM calls WHERE result IS NULL")


async def test_clarification_waits_for_write_cleanup(settings: Settings, store: Database) -> None:
    started, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    changes: list[str] = []

    class Slow(Tool):
        name = "slow"

        async def execute(self, ctx: Context) -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                closing.set()
                await release.wait()
                changes.append("old")
            return "finished"

    script = Script(
        ModelResponse([ToolCallPart("slow", {}, "a"), write("never")], finish_reason="tool_call")
    )
    old = await enqueue(store)
    task = asyncio.create_task(Engine(settings, store, script.direct, (Slow,)).run(old))
    try:
        await asyncio.wait_for(started.wait(), 3)
        new = await enqueue(store, "2")
        await asyncio.wait_for(closing.wait(), 3)
        await Engine(settings, store, Script(final("другая ветка")).direct).run(
            await enqueue(store, "3", "other")
        )
        assert (await store.rows("SELECT status FROM inbox WHERE id=?", old))[0][0] == "running"
        assert not await store.run(lambda c: claim(c, new))
    finally:
        release.set()
        await task
    await Engine(settings, store, Script(final()).direct).run(new)
    assert changes == ["old"]
    assert [r["state"] for r in await store.rows("SELECT state FROM calls ORDER BY ordinal")] == [
        "done",
        "denied",
    ]
    assert not (settings.workspace / "never").exists()


def test_inspect_and_resolve(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ganesha.cli import main

    async def simulate() -> None:
        async with Database(settings.database, create=True) as db:
            job = await enqueue(db)

            class Lost(Tool):
                name = "lost"
                data: str

                async def execute(self, ctx: Context) -> str:
                    raise ConnectionError

            script = Script(
                ModelResponse(
                    [ToolCallPart("lost", {"data": "пример"}, "a")], finish_reason="tool_call"
                )
            )
            await Engine(settings, db, script.direct, (Lost,)).run(job)

    asyncio.run(simulate())
    monkeypatch.setenv("GANESHA_HOME", str(settings.home))
    for args, expected in [
        (["status"], "Нужна сверка"),
        (["inspect", "1"], "пример"),
        (["resolve", "1", "absent"], "сохранён"),
        (["inspect", "1"], "absent"),
    ]:
        monkeypatch.setattr("sys.argv", ["ganesha", *args])
        main()
        assert expected in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["ganesha", "resolve", "1", "applied"])
    with pytest.raises(SystemExit):
        main()


async def test_file_writer_drained_before_clarification(
    settings: Settings,
    store: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from pathlib import Path

    from ganesha import tools
    from ganesha.files import atomic_write

    entered = threading.Event()
    release = threading.Event()
    original = atomic_write

    def delayed(path: Path, data: bytes, *, previous: str | None = None) -> None:
        entered.set()
        release.wait(5)
        original(path, data, previous=previous)

    monkeypatch.setattr(tools, "atomic_write", delayed)
    script = Script(ModelResponse([write(), write("b")], finish_reason="tool_call"), final())
    job = await enqueue(store)
    task = asyncio.create_task(Engine(settings, store, script.direct).run(job))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        new = await enqueue(store, "2")
        assert not await store.run(lambda c: claim(c, new))
    finally:
        release.set()
        await task
    await Engine(settings, store, Script(final()).direct).run(new)
    assert (settings.workspace / "a").read_text() == "Верно" and not (
        settings.workspace / "b"
    ).exists()
    assert [r["state"] for r in await store.rows("SELECT state FROM calls ORDER BY ordinal")] == [
        "done",
        "cancelled",
    ]


@pytest.mark.parametrize("outcome", ["applied", "absent", "pending"])
async def test_crash_between_correction_and_cleanup(settings: Settings, outcome: str) -> None:
    from ganesha.engine import begin
    from ganesha.tools import Shell
    from ganesha.turns import record
    from ganesha.work import resolve

    tool = Shell(command="echo hit >> count")
    async with Database(settings.database, create=True) as db:
        owner = await enqueue(db)
        await db.run(lambda c: claim(c, owner))
        await db.run(
            lambda c: record(c, owner, "synthetic:one", shell(tool.command), {"shell": Shell}, None)
        )
        assert await db.run(lambda c: begin(c, owner, 1, 0, tool.action_key(settings)))
        if outcome == "applied":
            (settings.workspace / "count").write_text("hit\n")
        second = await enqueue(db, "2")
    async with Database(settings.database) as db:
        for _ in range(2):
            await db.run(recover)
        assert len(await db.rows("SELECT * FROM outbox WHERE job=?", owner)) == 1
        if outcome != "pending":
            await db.run(lambda c: resolve(c, owner, outcome))
            script = Script(shell(tool.command, "new", "response3"), final())
            await Engine(settings, db, script.direct).run(second)
            if outcome == "applied":
                assert (settings.workspace / "count").read_text() == "hit\n"
                assert "Владелец сверил результат: выполнено" in repr(script.requests[0])
                return
            assert "отдельное поручение" in repr(script.requests[-1])
        else:
            await Engine(settings, db, Script(shell(tool.command), final()).direct).run(second)
            assert not (settings.workspace / "count").exists()
            await db.run(lambda c: resolve(c, owner, "absent"))
        assert not (settings.workspace / "count").exists()
        script = Script(shell(tool.command, "new", "response3"), final())
        await Engine(settings, db, script.direct).run(await enqueue(db, "3"))
        assert (settings.workspace / "count").read_text() == "hit\n"
        assert "не выполнено" in repr(script.requests[0])


@pytest.mark.parametrize(
    "scenario", ["verify", "nonzero", "combined", "correction", "absolute", "active"]
)
async def test_resume_only_guards_interrupted_work(settings: Settings, scenario: str) -> None:
    interrupted = asyncio.Event()
    release = asyncio.Event()
    verify = scenario in ("verify", "nonzero", "combined")
    command = "cat note" if verify else "echo once >> count"
    (settings.workspace / "note").write_text("old")

    async def block(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 2:
            return shell(command)
        interrupted.set()
        await release.wait()
        return final()

    async with Database(settings.database, create=True) as db:
        job = await enqueue(db)
        task = asyncio.create_task(
            Engine(settings, db, Direct("synthetic:one", FunctionModel(block))).run(job)
        )
        await asyncio.wait_for(interrupted.wait(), 3)
        if scenario == "active":
            job = await enqueue(db, "2", text="Только проверь результат, не запускай повторно")
            release.set()
            await task
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    async with Database(settings.database) as db:
        await db.run(recover)
        if scenario == "correction":
            old = job
            job = await enqueue(db, "2", text="Уточнение, только проверь, не запускай ещё раз")
            await Engine(settings, db, Script().direct).run(old)
        other = shell(command, "fresh", "resp_3")
        if scenario == "absolute":
            other.tool_calls[0].args = {
                "command": command,
                "cwd": str(settings.workspace),
                "timeout": 3,
            }
        steps = [shell("echo new > note", "change", "resp_2")] if scenario == "verify" else []
        if scenario == "nonzero":
            steps = [shell("echo new > note; false", "change", "resp_2")]
        if scenario == "combined":
            other.parts = [shell("echo new > note", "change", "resp_2").tool_calls[0], *other.parts]
        script = Script(*steps, other, final())
        await Engine(settings, db, script.direct).run(job)
        if verify:
            assert "exit=0\\nnew" in repr(script.requests[-1][-1])
        else:
            assert (settings.workspace / "count").read_text() == "once\n"
        assert not await db.rows("SELECT * FROM calls WHERE result IS NULL")


async def test_resume_does_not_merge_original_calls(settings: Settings) -> None:
    stopped = asyncio.Event()

    class Pause(Tool):
        name = "pause"
        effect: ClassVar[Literal["write", "read"]] = "read"

        async def execute(self, ctx: Context) -> str:
            if not stopped.is_set():
                stopped.set()
                await asyncio.Event().wait()
            return "прочитано"

    from ganesha.tools import Shell

    command = "echo intentional >> count"
    script = Script(
        ModelResponse(
            [
                shell(command, "first").tool_calls[0],
                ToolCallPart("pause", {}, "middle"),
                shell(command, "last").tool_calls[0],
            ],
            finish_reason="tool_call",
        ),
        final(),
    )
    async with Database(settings.database, create=True) as store:
        job = await enqueue(store)
        task = asyncio.create_task(Engine(settings, store, script.direct, (Shell, Pause)).run(job))
        await asyncio.wait_for(stopped.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    async with Database(settings.database) as store:
        await store.run(recover)
        await Engine(settings, store, script.direct, (Shell, Pause)).run(job)
        assert (settings.workspace / "count").read_text() == "intentional\nintentional\n"


async def test_response_id_collision_stops_alias_chain(settings: Settings, store: Database) -> None:
    command = "echo first >> count"
    script = Script(
        shell(command, "a", "A"),
        shell(command, "a", "B"),
        shell("echo second >> count", "b", "B"),
        final(),
    )
    await Engine(settings, store, script.direct).run(await enqueue(store))
    assert (settings.workspace / "count").read_text() == "first\n"
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "failed"


async def test_failed_database_operation_not_connection_error(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    def fail(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr("ganesha.context.history", fail)
    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        await Engine(settings, store, Script().direct).run(await enqueue(store))


async def test_unknown_alias_and_resolved_outbox(
    settings: Settings, store: Database, capsys: pytest.CaptureFixture[str]
) -> None:
    from ganesha.work import resolve

    first = await enqueue(store)
    command = "echo once >> count; sleep 2"
    call = ToolCallPart("shell", {"command": command, "timeout": 1}, "a")
    await Engine(
        settings, store, Script(ModelResponse([call], finish_reason="tool_call")).direct
    ).run(first)
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "uncertain"
    alt = ToolCallPart(
        "shell", {"command": command, "cwd": str(settings.workspace), "timeout": 1}, "b"
    )
    second = await enqueue(store, "2")
    await Engine(
        settings, store, Script(ModelResponse([alt], finish_reason="tool_call")).direct
    ).run(second)
    assert (settings.workspace / "count").read_text() == "once\n"
    await store.run(lambda c: resolve(c, first, "applied"))
    await store.execute("UPDATE outbox SET state='sent' WHERE job=?", second)
    await local_chat(store, settings, None)
    assert "Сверьте" not in capsys.readouterr().out


@pytest.mark.parametrize("extra", ["read", "repeat", "reboot", "rejected", "denied_in_group"])
async def test_resume_guards_through_reads_and_retries(settings: Settings, extra: str) -> None:
    from ganesha.engine import begin, complete
    from ganesha.tools import Shell
    from ganesha.turns import record

    tool = Shell(command="echo hit >> count")
    async with Database(settings.database, create=True) as db:
        owner = await enqueue(db)
        await db.run(lambda c: claim(c, owner))
        await db.run(
            lambda c: record(c, owner, "synthetic:one", shell(tool.command), {"shell": Shell}, None)
        )
        key = tool.action_key(settings)
        assert await db.run(lambda c: begin(c, owner, 1, 0, key))
        (settings.workspace / "count").write_text("hit\n")
        await db.run(lambda c: complete(c, owner, 1, 0, "done", "exit=0"))
        await db.run(recover)
    first = ModelResponse(
        [ToolCallPart("read_file", {"path": "count"}, "read")], finish_reason="tool_call"
    )
    if extra in {"rejected", "denied_in_group"}:
        first = ModelResponse([write("count")], finish_reason="tool_call")
    if extra == "repeat":
        first = shell(tool.command, "again", "resp_2")
    async with Database(settings.database) as db:
        if extra == "reboot":
            await db.run(lambda c: claim(c, owner))
            await db.run(
                lambda c: record(
                    c,
                    owner,
                    "synthetic:one",
                    shell(tool.command, "new", "resp_3"),
                    {"shell": Shell},
                    1,
                )
            )
            await db.run(recover)
            script = Script(final())
        elif extra == "denied_in_group":
            first.parts = [*first.parts, shell(tool.command, "new", "resp_3").tool_calls[0]]
            script = Script(first, final())
        else:
            script = Script(first, shell(tool.command, "new", "resp_3"), final())
        await Engine(settings, db, script.direct).run(owner)
        assert (settings.workspace / "count").read_text() == "hit\n"
        assert not await db.rows("SELECT * FROM calls WHERE result IS NULL")


async def test_provider_cancellation_releases_route(settings: Settings, store: Database) -> None:
    async def cancel(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise asyncio.CancelledError

    job = await enqueue(store)
    await Engine(settings, store, Direct("test", FunctionModel(cancel))).run(job)
    assert (await store.rows("SELECT status FROM inbox WHERE id=?", job))[0][0] == "failed"
    await Engine(settings, store, Script(final()).direct).run(await enqueue(store, "2"))
    assert (await store.rows("SELECT body FROM outbox ORDER BY job DESC"))[0][0] == "Готово"


@pytest.mark.parametrize("new_value", [True, 1.0, False])
async def test_same_id_requires_json_types(
    settings: Settings, store: Database, new_value: object
) -> None:
    command = "echo once >> count"
    first = shell(command)
    first.tool_calls[0].args = {"command": command, "timeout": 1}
    repeat = shell(command)
    repeat.tool_calls[0].args = {"command": command, "timeout": new_value}
    script = Script(first, repeat, shell("echo next >> count", "new", "resp_2"), final())
    await Engine(settings, store, script.direct).run(await enqueue(store))
    assert (settings.workspace / "count").read_text() == "once\n"
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "failed"


@pytest.mark.parametrize("together", [True, False])
async def test_change_even_before_restart_invalidates_old_output(
    settings: Settings, store: Database, together: bool
) -> None:
    from hashlib import sha256

    note = settings.workspace / "note"
    note.write_text("old")
    started = asyncio.Event()
    first = shell("cat note")
    update = ToolCallPart(
        "write_file",
        {"text": "new", "path": "note", "previous": sha256(b"old").hexdigest()},
        "edit",
    )
    steps = [first]
    if together:
        first.parts = [*first.parts, update]
    else:
        steps.append(ModelResponse([update], finish_reason="tool_call"))

    async def prior(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if steps:
            return steps.pop(0)
        started.set()
        await asyncio.Event().wait()
        return final()

    job = await enqueue(store)
    task = asyncio.create_task(
        Engine(settings, store, Direct("synthetic:one", FunctionModel(prior))).run(job)
    )
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await store.run(recover)
    verify = ModelResponse(
        [ToolCallPart("read_file", {"path": "note"}, "fresh")], finish_reason="tool_call"
    )
    script = Script(shell("cat note", "again", "resp_3"), verify, final())
    await Engine(settings, store, script.direct).run(job)
    assert note.read_text() == "new"
    if together:
        # Нельзя повторно запустить первую команду оборванной группы по тексту команды.
        assert "Вызов не повторялся" in repr(script.requests[1][-1])
    else:
        assert "exit=0\\nnew" in repr(script.requests[1][-1])
    assert "\\nnew" in repr(script.requests[-1][-1])


@pytest.mark.parametrize(
    "variation",
    [
        "exact",
        "timeout",
        "absolute",
        "read",
        "refused",
        "same",
        "mkdir",
        "partial",
        "swap",
        "rejection",
        "archive",
        "reorder_same",
    ],
)
async def test_whole_group_replayed_with_new_ids(
    settings: Settings, store: Database, variation: str
) -> None:
    if variation == "archive":
        (settings.workspace / "note").write_text("v1")

    def group(tag: str) -> ModelResponse:
        steps = ["first", "last"]
        if variation in ("same", "reorder_same"):
            steps.append("first")
        calls = [
            ToolCallPart(
                "shell",
                {
                    "command": "mkdir d"
                    if variation == "mkdir"
                    else f"echo {key} >> count; wc -l < count"
                },
                tag + str(i),
            )
            for i, key in enumerate(steps)
        ]
        if variation == "rejection":
            calls = [
                ToolCallPart("write_file", {"path": "note", "text": "v"}, tag + str(i))
                for i in range(2)
            ]
        if variation == "archive":
            calls = [
                ToolCallPart("write_file", {"path": "note", "text": "v2"}, tag + "write"),
                ToolCallPart("shell", {"command": "mv note archive"}, tag + "move"),
            ]
        if tag == "B":
            if variation == "partial":
                calls.pop()
            if variation == "swap":
                calls.reverse()
            if variation == "reorder_same":
                calls[1], calls[2] = calls[2], calls[1]
            if variation in ("timeout", "absolute"):
                extra = (
                    {"timeout": 25} if variation == "timeout" else {"cwd": str(settings.workspace)}
                )
                calls[0].args = {**calls[0].args_as_dict(), **extra}
            if variation == "read":
                calls.insert(0, ToolCallPart("read_file", {"path": "count"}, "read"))
            if variation == "refused":
                calls.insert(0, write("count"))
        return ModelResponse(
            list(calls),
            finish_reason="tool_call",
            provider_response_id=tag,
        )

    paused = asyncio.Event()

    async def prior(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 2:
            return group("A")
        paused.set()
        await asyncio.Event().wait()
        return final()

    job = await enqueue(store)
    task = asyncio.create_task(
        Engine(settings, store, Direct("synthetic:one", FunctionModel(prior))).run(job)
    )
    await asyncio.wait_for(paused.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await store.run(recover)
    script = Script(group("B"), final())
    await Engine(settings, store, script.direct).run(job)
    if variation == "archive":
        assert (settings.workspace / "archive").read_text() == "v1"
        assert not (settings.workspace / "note").exists()
        assert [
            r[0] for r in await store.rows("SELECT state FROM calls ORDER BY turn,ordinal")
        ] == ["rejected", "done", "rejected", "done"]
        return
    results = await store.rows(
        "SELECT state,result FROM calls WHERE turn=2 AND name=? ORDER BY ordinal",
        "write_file" if variation == "rejection" else "shell",
    )
    if variation == "mkdir":
        assert [r["state"] for r in results] == ["done", "failed"]
    elif variation == "rejection":
        assert [r["state"] for r in results] == ["done", "rejected"]
    else:
        expected = "first\nlast\n" + ("first\n" if variation in ("same", "reorder_same") else "")
        assert (settings.workspace / "count").read_text() == expected
        positions = {"partial": [1], "swap": [2, 1], "same": [1, 2, 3], "reorder_same": [1, 3, 2]}
        assert [int(r["result"].split()[-1]) for r in results] == positions.get(variation, [1, 2])
    assert all("не повторялся" in r["result"] for r in results)


async def test_manual_edit_can_be_read_during_correction(
    settings: Settings, store: Database
) -> None:
    from ganesha.engine import begin, complete
    from ganesha.tools import Shell
    from ganesha.turns import record

    note = settings.workspace / "note"
    note.write_text("before")
    tool = Shell(command="cat note")
    owner = await enqueue(store)
    await store.run(lambda c: claim(c, owner))
    await store.run(
        lambda c: record(c, owner, "synthetic:one", shell(tool.command), {"shell": Shell}, None)
    )
    assert await store.run(lambda c: begin(c, owner, 1, 0, tool.action_key(settings)))
    await store.run(lambda c: complete(c, owner, 1, 0, "done", "exit=0\nbefore"))
    await store.run(recover)
    note.write_text("fixed")
    changed = await enqueue(store, "2", text="Проверь мою правку")
    script = Script(
        shell(tool.command, "again", "resp_2"),
        ModelResponse(
            [ToolCallPart("read_file", {"path": "note"}, "check")], finish_reason="tool_call"
        ),
        final(),
    )
    engine = Engine(settings, store, script.direct)
    await engine.run(owner)
    await engine.run(changed)
    assert "Вызов не повторялся" in repr(script.requests[1][-1])
    assert "fixed" in repr(script.requests[-1][-1])


async def test_missing_cwd_never_started(settings: Settings, store: Database) -> None:
    request = ModelResponse(
        [ToolCallPart("shell", {"command": "echo 1", "cwd": "missing"}, "a")],
        finish_reason="tool_call",
    )
    script = Script(request, final())
    await Engine(settings, store, script.direct).run(await enqueue(store))
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "rejected"
    assert len(script.requests) == 2


async def test_managed_shell_recovers_from_missing_cwd(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha import isolation

    monkeypatch.setattr(isolation, "foundation", lambda *, network: PASS_THROUGH)
    settings._managed = True

    def call(key: str, **params: str) -> ModelResponse:
        return ModelResponse([ToolCallPart("shell", params, key)], finish_reason="tool_call")

    again = {"command": "echo hit >> count", "cwd": "missing"}
    script = Script(
        call("a", **again), call("b", command="mkdir missing"), call("c", **again), final()
    )
    job = await enqueue(store)
    await Engine(settings, store, script.direct).run(job)
    assert [r[0] for r in await store.rows("SELECT state FROM calls ORDER BY turn")] == [
        "rejected",
        "done",
        "done",
    ]
    assert (await store.rows("SELECT status FROM inbox WHERE id=?", job))[0][0] == "done"
    assert (settings.workspace / "missing/count").read_text() == "hit\n"
    assert "missing" in repr(script.requests[1][-1])


@pytest.mark.parametrize(
    ("saved", "now", "kept"),
    [
        ("isolated", "direct", False),
        ("unknown", "direct", False),
        ("isolated", "local", False),
        ("unknown", "local", False),
        ("direct", "local", False),
        # Обычный перезапуск и переход к меньшим правам.
        ("isolated", "isolated", True),
        ("unknown", "isolated", True),
        ("direct", "direct", True),
        ("local", "local", True),
        ("local", "direct", True),
        ("direct", "isolated", True),
    ],
)
async def test_pending_command_never_gains_rights(
    settings: Settings, saved: str, now: str, kept: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha import isolation
    from ganesha.tools import Shell, WriteFile

    monkeypatch.setattr(isolation, "foundation", lambda *, network: PASS_THROUGH)

    def switch(mode: str) -> None:
        settings._managed = mode in ("isolated", "unknown")
        settings.local_shell = mode == "local"

    stopped = asyncio.Event()

    class Pause(Tool):
        name = "pause"
        effect: ClassVar[Literal["write", "read"]] = "read"

        async def execute(self, ctx: Context) -> str:
            if not stopped.is_set():
                stopped.set()
                await asyncio.Event().wait()
            return "прочитано"

    tools = (WriteFile, Pause, Shell)
    note, run = write(), shell("echo hit >> count").tool_calls[0]
    script = Script(
        ModelResponse([note, ToolCallPart("pause", {}, "p"), run], finish_reason="tool_call"),
        # Новое решение модели повторяет всю группу с другими ID.
        ModelResponse(
            [replace(note, tool_call_id="new1"), replace(run, tool_call_id="new2")],
            finish_reason="tool_call",
        ),
        final(),
    )
    switch(saved)
    async with Database(settings.database, create=True) as store:
        job = await enqueue(store)
        task = asyncio.create_task(Engine(settings, store, script.direct, tools).run(job))
        await asyncio.wait_for(stopped.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        if saved == "unknown":
            # Так выглядит запрос прежней версии.
            await store.execute("UPDATE context_views SET tools=json_remove(tools,'$.shell')")
    switch(now)
    async with Database(settings.database) as store:
        await store.run(recover)
        await Engine(settings, store, script.direct, tools).run(job)
        rows = await store.rows(
            "SELECT name,state,reused,result FROM calls WHERE name!='pause' ORDER BY turn,ordinal"
        )
    assert [(r["name"], r["state"], r["reused"]) for r in rows] == [
        ("write_file", "done", 0),
        ("shell", "done" if kept else "rejected", 0),
        ("write_file", "done", 1),
        ("shell", "done", int(kept)),
    ]
    assert kept or "не запускалась" in rows[1]["result"]
    assert (settings.workspace / "count").read_text() == "hit\n"


async def test_shell_failure_after_start_stays_unknown(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Так выглядит нехватка дескрипторов при подключении asyncio к уже созданному процессу.
    async def no_files(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EMFILE, "Too many open files")

    script = Script(shell("echo hit"), final())
    job = await enqueue(store)
    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "create_subprocess_exec", no_files)
        await Engine(settings, store, script.direct).run(job)
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "unknown"
    assert (await store.rows("SELECT status FROM inbox WHERE id=?", job))[0][0] == "uncertain"
    later = await enqueue(store, "2")
    await Engine(settings, store, Script(shell("echo hit", "b", "resp_2")).direct).run(later)
    assert "сверьте" in (await store.rows("SELECT answer FROM inbox WHERE id=?", later))[0][0]


@pytest.mark.parametrize("outcome", ["absent", "applied"])
async def test_resolve_only_applies_to_one_position(
    settings: Settings, store: Database, outcome: str
) -> None:
    from ganesha.engine import begin, complete
    from ganesha.tools import Shell
    from ganesha.turns import record
    from ganesha.work import resolve, settle

    cmd = "echo hit >> log"

    def group(tag: str) -> ModelResponse:
        return ModelResponse(
            [ToolCallPart("shell", {"command": cmd}, tag + str(i)) for i in range(2)],
            finish_reason="tool_call",
            provider_response_id=tag,
        )

    owner = await enqueue(store)
    await store.run(lambda c: claim(c, owner))
    await store.run(
        lambda c: record(c, owner, "synthetic:one", group("first"), {"shell": Shell}, None)
    )
    key = Shell(command=cmd).action_key(settings)
    assert await store.run(lambda c: begin(c, owner, 1, 0, key))
    await store.run(lambda c: complete(c, owner, 1, 0, "failed", "exit=1"))
    assert await store.run(lambda c: begin(c, owner, 1, 1, key))
    correction = await enqueue(store, "2")
    await store.run(lambda c: settle(c, owner))
    await store.run(lambda c: resolve(c, owner, outcome))
    await Engine(settings, store, Script(group("second"), final()).direct).run(correction)
    results = await store.rows("SELECT state,result FROM calls WHERE turn=2 ORDER BY ordinal")
    assert [r["state"] for r in results] == [
        "failed",
        "done" if outcome == "applied" else "rejected",
    ]
    assert "exit=1" in results[0]["result"]
    assert not (settings.workspace / "log").exists()


@pytest.mark.parametrize("missing", [True, False])
async def test_impossible_edit_keeps_tree_and_next_read(
    settings: Settings, store: Database, missing: bool
) -> None:
    note = settings.workspace / "note"
    note.write_text("test")
    args = (
        {"path": "edits/sub/a", "text": "v", "previous": "0" * 64}
        if missing
        else {"path": "note/sub/log", "text": "v"}
    )
    request = ModelResponse(
        [
            ToolCallPart("write_file", args, "edit"),
            ToolCallPart("read_file", {"path": "note"}, "check"),
        ],
        finish_reason="tool_call",
    )
    await Engine(settings, store, Script(request, final()).direct).run(await enqueue(store))
    assert list(settings.workspace.iterdir()) == [note]
    assert note.read_text() == "test"
    assert [r[0] for r in await store.rows("SELECT state FROM calls ORDER BY ordinal")] == [
        "rejected",
        "done",
    ]

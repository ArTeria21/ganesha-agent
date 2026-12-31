import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.exceptions import ModelContextWindowExceededError, ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_engine import Script, enqueue, final
from test_memory import constitutions, erase, room_for, say

from ganesha.config import ModelLimits, Settings
from ganesha.context import snapshot
from ganesha.db import Database
from ganesha.direct import Direct, Refusal, refused
from ganesha.engine import Engine
from ganesha.memory_forms import Form, Level, fit
from ganesha.projection import Projection
from ganesha.routing import model_menu
from ganesha.turns import history
from ganesha.window import Bounds, Frame, Window, schemas
from ganesha.work import recover


def test_two_nanos_and_reserves() -> None:
    w = Window(total=128_000, proven=True)
    for preference, remaining in [("nano", 1183), ("max", 38808), ("low", 38808)]:
        frame = w.frame("nano", preference, 65536)
        room = frame.bounds(65000)
        assert room.margin == remaining and room.physical == 54808
        assert frame.target == (85000 if preference == "nano" else None)
        assert frame.reply(90000, exact=True) == 38000 and frame.reply(90000) == 22000
        assert frame.bounds(65000, active=True) == Bounds(physical=54808)
    for mode in ("max", "low"):
        assert w.frame(mode, "max", 65536).room() == 62464
    frame = Window(total=200000).frame("max", "max", 65536)
    assert frame.bounds(10000) == Bounds(99464, 124464, 99464, None, 25000)
    assert frame.bounds(10000, queued=True) == Bounds(74464, 124464, 74464, None, 50000)
    assert frame.room(active=True) == 191808
    assert Window(input=200000).frame("max", "max", 65536).bounds(0) == Bounds(
        175000, 200000, 175000, None, 25000
    )
    assert Window().frame("max", "max", 65536).bounds(0) == Bounds()
    assert Frame(Window(), "nano", "nano", 65536, 24000).reserve == 24000
    large = Window(total=1000000, output=145000)
    assert large.frame("max", "max", 200000).ceiling == 131072
    assert large.frame("max", "max", 200000, guide=True).ceiling == 65536
    assert large.frame("nano", "nano", 200000).ceiling == 65536
    assert Window(output=131072).frame("max", "max", 200000).ceiling == 65536
    offered = ["other", "read_file", "special", "compact_context"]
    nano = frozenset({"read_file", "compact_context"})
    assert schemas(offered, "nano", nano=nano, requested=["special", "missing"]) == tuple(
        offered[1:]
    )
    assert schemas(offered, "low", nano=nano) == tuple(offered)


def test_return_telling_and_protect_owner() -> None:
    forms = [Form("F5l", f"page-{n}", "story_openings", 3000, 20) for n in range(2)]
    forms.extend(
        [Form("F2", "1", "room_emergency", 1250, 50), Form("F2", "2", "room_emergency", 12500, 50)]
    )

    def measure(level: Level) -> int:
        return sum(f.short if f.pair in level.selected else f.whole for f in forms)

    full = measure(Level())
    assert fit(forms, Bounds(full), measure) == Level()
    chosen = fit(forms, Bounds(full - 100), measure)
    assert chosen.selected == {("F5l", "page-0")}
    assert fit(forms, Bounds(full - 8000), measure).selected == {("F2", "1"), ("F2", "2")}
    assert fit(forms, Bounds(full + 10), measure, kept=chosen) == chosen
    forms = [
        Form("F7", "carried", "owner", 500, 25),
        Form("F7", "uncovered", "owner", 500, 25, True),
    ]
    assert fit(forms, Bounds(0), measure).selected == {("F7", "carried")}
    assert fit(forms, Bounds(0, 0), measure).selected == {f.pair for f in forms}


def test_two_original_pressure_steps() -> None:
    forms = [Form("F6w", str(n), "remote_unread", 520, 0) for n in range(1200)]

    def measure(level: Level) -> int:
        return 627492 - 520 * len(level.selected)

    first = fit(forms, Bounds(), measure, saving=125000)
    assert len(first.selected) == 241
    assert 125000 <= measure(Level()) - measure(first) < 250000
    last = fit(forms, Bounds(physical=0), measure, kept=first)
    assert len(last.selected) == 1200


def call(name: str, ident: str, **args: Any) -> ModelResponse:
    return ModelResponse([ToolCallPart(name, args, ident)], finish_reason="tool_call")


@pytest.mark.parametrize("program", ["hermes", "other-cli"], ids=["reference", "arbitrary"])
async def test_shell_leaves_cli_discovery_to_model(
    settings: Settings,
    store: Database,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    program: str,
) -> None:
    settings._managed = True
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    cli = tmp_path / ".local/bin" / program
    cli.parent.mkdir(parents=True)
    cli.write_text(
        """#!/bin/bash
set -eu
if [[ "$*" == --help ]]; then echo 'ask [--thread ID]'; exit 0; fi
[[ "$*" == "ask" && ! -f dialogue ]] || [[ "$*" == "ask --thread ours" && -f dialogue ]] || exit 2
cat >> dialogue
echo "thread: ours" >&2
cat dialogue
"""
    )
    cli.chmod(0o700)
    request = "Обсуди с другим агентом два варианта."
    isolated = Script(final())
    await Engine(settings, store, isolated.direct).run(await enqueue(store, text=request))
    first = repr(isolated.requests[0][0])
    assert "/tmp/user" in first and program not in first.lower()

    settings.local_shell = True
    script = Script(
        call("shell", "help", command=f"command -v {program} && {program} --help"),
        call("shell", "one", command=f"{program} ask <<'END'\nЯ Ganesha. $(touch unsafe)\nEND"),
        call("shell", "two", command=f"{program} ask --thread ours <<'END'\nА второй?\nEND"),
        final(),
    )
    engine = Engine(settings, store, script.direct)
    job = await enqueue(store, "again", text=request)
    await engine.run(job)
    await engine.run(job)
    prompt = repr(script.requests[0][0])
    assert str(settings.workspace) in prompt and str(tmp_path) in prompt
    assert program not in prompt.lower() and "--thread" not in prompt
    help_text = repr(script.requests[1][-1])
    assert str(cli) in help_text and "ask [--thread ID]" in help_text
    assert "thread: ours" in repr(script.requests[2][-1])
    expected = "Я Ganesha. $(touch unsafe)\nА второй?\n"
    assert (settings.workspace / "dialogue").read_text() == expected
    assert "Я Ganesha" in repr(script.requests[3][-1]) and "А второй?" in repr(
        script.requests[3][-1]
    )
    assert not (settings.workspace / "unsafe").exists()


def read_both() -> ModelResponse:
    return ModelResponse(
        [
            ToolCallPart("read_file", {"path": "schedule"}, "A"),
            ToolCallPart("shell", {"command": "printf x >> count"}, "B"),
        ],
        finish_reason="tool_call",
    )


@pytest.mark.parametrize("kind", ["ok", "stale", "large"])
async def test_exact_restore(settings: Settings, store: Database, kind: str) -> None:
    original = "Билет 14 евро / " * 120
    (settings.workspace / "schedule").write_text(original)
    job = await enqueue(store, text="Поправка. Только после 15:00")
    script = Script(
        read_both(),
        call("compact_context", "inspect"),
        call(
            "compact_context",
            "fold",
            action="fold",
            groups=[1],
            revision=1 if kind == "stale" else 2,
            note="Нет места" * 800 if kind == "large" else "Цена сохранилась",
            reason="Уже проверено",
        ),
        call("compact_context", "restore", action="restore", groups=[1]),
        final("В 16:00"),
    )
    await Engine(settings, store, script.direct).run(job)
    assert len(script.requests) == 5
    status = (await store.rows("SELECT state,result FROM calls WHERE call_id='fold'"))[0]
    shown = repr(script.requests[3])
    if kind == "ok":
        assert status["state"] == "done", status["result"]
        assert "Билет 14 евро" not in shown and "Цена сохранилась" in shown
        assert "compact_context restore [1]" in shown
        inspected = json.loads(
            (await store.rows("SELECT result FROM calls WHERE call_id='inspect'"))[0][0]
        )
        assert inspected["groups"][0]["protected"] is False
    else:
        assert status["state"] == "rejected" and "Билет 14 евро" in shown
    tail = repr(script.requests[-1][-1])
    assert "Восстановленные результаты" in tail and "Билет 14 евро" in tail
    assert '"id":"A"' in tail and '"id":"B"' in tail
    assert all("после 15:00" in repr(r) for r in script.requests)
    assert (settings.workspace / "count").read_text() == "x"
    assert (await store.rows("SELECT count(*) FROM calls WHERE name='shell'"))[0][0] == 1
    assert [
        r["source"] for r in await store.rows("SELECT * FROM continuations ORDER BY source")
    ] == [1, 2, 3, 4]
    await erase(store, "event:1")
    assert not await store.rows("SELECT * FROM context_views")
    assert not await store.rows("SELECT * FROM continuations")


@pytest.mark.parametrize("defect", ["swap", "duplicates", "lost", "digest", "result"])
async def test_group_integrity(settings: Settings, store: Database, defect: str) -> None:
    (settings.workspace / "schedule").write_text("Доступно")
    script = Script(read_both(), final())
    job = await enqueue(store)
    await Engine(settings, store, script.direct).run(job)
    sql = {
        "swap": "UPDATE calls SET ordinal=5 WHERE call_id='A'",
        "duplicates": "UPDATE calls SET name='read_file' WHERE call_id='B'",
        "lost": "DELETE FROM calls WHERE call_id='B'",
        "digest": "UPDATE turns SET digest='damaged' WHERE id=1",
        "result": "UPDATE calls SET result='changed' WHERE call_id='B'",
    }
    await store.execute(sql[defect])
    with pytest.raises(ValueError):
        await store.run(lambda c: history(c, job, script.direct.name))
    assert (settings.workspace / "count").read_text() == "x"


async def test_unconfirmed_after_restart_and_model_change(settings: Settings) -> None:
    (settings.workspace / "schedule").write_text("Сеанс в 16:30")
    async with Database(settings.database, create=True) as db:
        job = await enqueue(db)
        script = Script(read_both())
        await Engine(settings, db, script.direct).run(job)
        assert not await db.rows("SELECT * FROM continuations")
        assert (settings.workspace / "count").read_text() == "x"
    async with Database(settings.database) as db:
        await db.run(recover)
        job = await enqueue(db, "2")
        other = Script(final())
        await Engine(settings, db, Direct("other", other.direct.model)).run(job)
        assert "Сеанс в 16:30" in repr(other.requests[0])
        assert not await db.rows("SELECT * FROM continuations")
        job = await enqueue(db, "3")
        snap = await db.run(
            lambda c: snapshot(
                c, job=job, model="synthetic:one", zone="UTC", instructions="", media={}
            )
        )
        assert ("F2", "group:1") not in Projection(snap).changes
        await Engine(settings, db, Script(final()).direct).run(job)
        assert (await db.rows("SELECT source,reply FROM continuations"))[0][0] == 1
        assert (settings.workspace / "count").read_text() == "x"


async def test_two_rejections_then_tool(settings: Settings, store: Database) -> None:
    for i in range(12):
        await say(
            store, f"Другой разговор {i}", "other", answer="Вступление. " + "до полудня " * 600
        )
    job = await enqueue(store, "q", "here", "Только после 15:00")
    sent: list[list[ModelMessage]] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        from ganesha.progress import line

        sent.append(messages)
        status, _ = await store.run(lambda c: line(c, job))
        assert "Жду ответа модели" in status or "жду ответа модели" in status
        assert ("Повтор с меньшим запросом" in status) == (len(sent) in (2, 3))
        if len(sent) < 3:
            raise ModelContextWindowExceededError("test", "context window exceeded")
        if len(sent) == 3:
            return call("read_memory", "get", address="event:2")
        return final("После трёх")

    await Engine(settings, store, Direct("test", FunctionModel(respond))).run(job)
    receipts = await store.rows("SELECT * FROM context_views ORDER BY id")
    assert [r["state"] for r in receipts] == ["size", "size", "done", "done"]
    assert len(sent) == 4 and "до полудня" in repr(sent[-1][-1])
    assert all("Только после 15:00" in repr(r) for r in sent)
    costs = [json.loads(r["metrics"]) for r in receipts]
    assert costs[0]["wire"] > costs[1]["wire"] > costs[2]["wire"]
    assert all(a["reply"] >= b["reply"] for a, b in pairwise(costs[:3]))
    assert sum(1 for _ in await store.rows("SELECT * FROM calls")) == 1


async def test_shorter_only_and_stop_at_minimum(settings: Settings, store: Database) -> None:
    job = await enqueue(store)
    await store.run(lambda c: model_menu(c, settings, "context nano"))
    attempts = 0

    async def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        raise ModelHTTPError(413, "test")

    await Engine(settings, store, Direct("test", FunctionModel(reject))).run(job)
    assert attempts == 1
    assert "без потери" in (await store.rows("SELECT answer FROM inbox"))[0][0]
    assert not await store.rows("SELECT * FROM calls")
    assert (
        refused(
            ModelHTTPError(
                400, "test", {"message": "max_tokens exceeds maximum context length 32768"}
            )
        )
        is None
    )
    assert refused(
        ModelHTTPError(400, "test", {"error": {"code": "string_above_max_length"}})
    ) == Refusal("string")
    assert refused(ModelHTTPError(500, "test", {"code": "input_too_long"})) is None
    assert refused(
        ModelHTTPError(400, "test", {"message": "maximum context length is 128,000 tokens"})
    ) == Refusal("total", 128000)


async def test_mode_switch_and_tools(settings: Settings, store: Database) -> None:
    settings.max_tokens = 65536
    settings.windows = {"synthetic:one": ModelLimits(total=24000)}
    job = await enqueue(store)
    script = Script(call("enable_tools", "enable", names=["write_memory"]), final())
    await Engine(settings, store, script.direct).run(job)
    views = await store.rows("SELECT * FROM context_views ORDER BY id")
    assert len(views) == 2 and all(r["mode"] == "nano" and r["preferred"] == "max" for r in views)
    assert all(json.loads(r["metrics"])["target"] is None for r in views)
    assert "write_memory" not in json.loads(views[0]["tools"])["sent"]
    assert "write_memory" in json.loads(views[1]["tools"])["sent"]
    assert "task_local_nano" in (await store.run(lambda c: model_menu(c, settings, "context")))
    settings.windows = {"synthetic:one": ModelLimits(total=100)}
    script = Script(final())
    await Engine(settings, store, script.direct).run(await enqueue(store, "2"))
    assert (
        not script.requests
        and (await store.rows("SELECT state FROM context_views ORDER BY id DESC"))[0][0] == "unfit"
    )


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("mode", ["max", "low", "nano"])
async def test_small_window_never_gets_partial_core(
    settings: Settings, store: Database, mode: str, known: bool
) -> None:
    await store.run(lambda c: model_menu(c, settings, f"context {mode}"))
    settings.max_tokens = 1024
    if known:
        settings.windows = {"test": ModelLimits(total=8192)}
    sent: list[list[ModelMessage]] = []

    async def reject(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(messages)
        message = "maximum context length is 8192 tokens"
        raise ModelHTTPError(400, "test", {"error": {"message": message}})

    job = await enqueue(store)
    await Engine(settings, store, Direct("test", FunctionModel(reject))).run(job)
    # Неизвестный предел стоит одной полной отправки, известный — ни одной.
    assert [constitutions(m) for m in sent] == ([] if known else [1])
    views = await store.rows("SELECT state FROM context_views")
    assert [v["state"] for v in views] == ["unfit" if known else "size"]
    [done] = await store.rows("SELECT status,answer FROM inbox")
    assert done["status"] == "failed" and "окно" in done["answer"]


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google", "openrouter"])
async def test_real_wire_size_and_rejected_attempt(
    settings: Settings, store: Database, provider: str
) -> None:
    from hashlib import sha256

    import httpx2
    from pydantic import SecretStr
    from test_models import fixture

    from ganesha.direct import Router

    setattr(settings, provider + "_api_key", SecretStr("offline-test"))
    settings.model = provider + (":example/new-model" if provider == "openrouter" else ":new-model")
    settings.max_tokens = 256
    await say(store, "Прежнее задание", "elsewhere", answer="Ответ. " + "Фраза " * 2000)
    job = await enqueue(store, "current")
    limit = room_for(4500)
    sent: list[bytes] = []

    def send(r: httpx2.Request) -> httpx2.Response:
        sent.append(r.content)
        if len(sent) == 1:
            return httpx2.Response(
                400,
                json={
                    "error": {
                        "code": "context_length_exceeded",
                        "message": f"maximum context length is {limit:,} tokens",
                    }
                },
            )
        return httpx2.Response(200, json=fixture(r.url.host, False, False))

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(send), timeout=120) as client,
        Router(settings, store) as router,
    ):
        router.clients[provider] = client
        await Engine(settings, store, router).run(job)
    rows = await store.rows("SELECT state,metrics FROM context_views ORDER BY id")
    assert [r["state"] for r in rows] == ["size", "done"], [tuple(r) for r in rows]
    metrics = [json.loads(r[1]) for r in rows]
    assert len(sent) == 2 and len(sent[0]) > len(sent[1])
    assert [m["wire"] for m in metrics] == list(map(len, sent))
    assert [m["digest"] for m in metrics] == [sha256(w).hexdigest() for w in sent]
    assert metrics[0]["limit"] == {"total": limit} and metrics[1]["total"] == limit
    assert metrics[0]["estimate"] > limit >= metrics[1]["estimate"] + metrics[1]["reply"]
    assert [constitutions(w) for w in sent] == [1, 1]
    assert len(await store.rows("SELECT * FROM costs WHERE job=?", job)) == len(sent)
    snap = await store.run(
        lambda c: snapshot(c, job=job, model=settings.model, zone="UTC", instructions="", media={})
    )
    assert snap.measured["limit"] == {"total": limit}


async def test_twenty_sources_keep_correction(settings: Settings, store: Database) -> None:
    from ganesha.inbox import Input, accept

    settings.max_tokens = 1024
    settings.windows = {"synthetic:one": ModelLimits(total=room_for(10075))}
    words = ["Ищи занятие в субботу до полудня.", "Поправка. Только после 15:00."]
    jobs = await accept(
        store,
        "test",
        [Input(external_id=str(i), route="t", actor="owner", text=w) for i, w in enumerate(words)],
    )
    for i in range(20):
        (settings.workspace / f"page{i}").write_text(f"Цена {31 + i} евро. " + "Расписание. " * 850)
    script = Script(
        *(call("read_file", f"t{n}", path=f"page{i}") for n, i in enumerate([*range(20), 2])),
        final(),
    )
    engine = Engine(settings, store, script.direct)
    for job in jobs:
        await engine.run(job)
    assert len(script.requests) == 22
    for i, messages in enumerate(script.requests):
        assert words[1] in repr(messages) and constitutions(messages) == 1
        if i:
            assert f"Цена {33 if i == 21 else 30 + i} евро." in repr(messages[-1])
    assert repr(script.requests[-1]).count("Расписание.") <= 1700
    assert "compact_context restore" in repr(script.requests[-1])
    assert (await store.rows("SELECT count(*) FROM calls"))[0][0] == 21


async def test_nano_explicit_rescue_and_read(settings: Settings, store: Database) -> None:
    await store.run(lambda c: model_menu(c, settings, "context nano"))
    settings.max_tokens = 1024
    settings.windows = {"synthetic:one": ModelLimits(total=room_for(8815))}
    job = await enqueue(store, text="Полный запрос · " + "Текст " * 12000)
    script = Script(call("read_memory", "get", address=f"event:{job}"), final())
    await Engine(settings, store, script.direct).run(job)
    assert len(script.requests) == 2
    assert "Полный запрос" not in repr(script.requests[0])
    assert "read_memory event:1" in repr(script.requests[0][-1])
    assert "Полный запрос" in repr(script.requests[1][-1])
    assert [constitutions(m) for m in script.requests] == [1, 1]


async def test_note_and_pointer_checked_in_final_envelope(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from pydantic_ai.tools import ToolDefinition

    from ganesha.request_size import Meter, Size

    (settings.workspace / "schedule").write_text("Оригинальная цена · " * 800)
    job = await enqueue(store)
    before = Meter.size
    rejected = []

    async def size(
        self: Meter, messages: list[ModelMessage], tools: list[ToolDefinition], reply: int
    ) -> Size:
        measured = await before(self, messages, tools, reply)
        if len(messages) > 2 and "Моя заметка о результатах" in repr(messages[2]):
            rejected.append(True)
            return replace(measured, raw=1_000_000, wire=4_000_000)
        return measured

    monkeypatch.setattr(Meter, "size", size)
    script = Script(
        read_both(),
        call("compact_context", "inspect"),
        call(
            "compact_context",
            "fold",
            action="fold",
            groups=[1],
            revision=2,
            note="Заметка",
            reason="Уже проверено",
        ),
        final(),
    )
    await Engine(settings, store, script.direct).run(job)
    assert rejected and "Оригинальная цена" in repr(script.requests[-1])
    row = (await store.rows("SELECT groups_json FROM context_views ORDER BY id DESC"))[0]
    assert json.loads(row[0])["1"]["form"] == "full"
    assert (settings.workspace / "count").read_text() == "x"


async def test_erasure_includes_explicit_restoration(settings: Settings, store: Database) -> None:
    (settings.workspace / "schedule").write_text("Только для этой сессии")
    job = await enqueue(store)
    await Engine(settings, store, Script(read_both(), final()).direct).run(job)
    second = await enqueue(store, "2")
    await Engine(
        settings,
        store,
        Script(
            call("compact_context", "get", action="restore", groups=[1]),
            final("Читаю прежний материал"),
        ).direct,
    ).run(second)
    await erase(store, "event:1")
    # Явное восстановление — чтение: реплика владельца остаётся, ответ стирается.
    statuses = [r["status"] for r in await store.rows("SELECT status FROM inbox ORDER BY id")]
    assert statuses == ["forgotten", "resolved"]
    assert not await store.rows("SELECT * FROM context_views")


async def test_rejected_note_cannot_survive_source_erasure(
    settings: Settings, store: Database
) -> None:
    (settings.workspace / "schedule").write_text("Первоначальный материал")
    await Engine(settings, store, Script(read_both(), final()).direct).run(await enqueue(store))
    for room in ("local", "other"):
        job = await enqueue(store, room, room)
        await Engine(
            settings,
            store,
            Script(
                call(
                    "compact_context",
                    "f",
                    action="fold",
                    groups=[1],
                    revision=199,
                    note="Производная заметка",
                    reason="Уже просмотрено",
                ),
                final(),
            ).direct,
        ).run(job)
    assert [r["state"] for r in await store.rows("SELECT state FROM calls WHERE call_id='f'")] == [
        "rejected",
        "rejected",
    ]
    await erase(store, "event:1")
    assert [r["status"] for r in await store.rows("SELECT status FROM inbox ORDER BY id")] == [
        "forgotten",
        "resolved",
        "done",
    ]


async def test_service_status_survives_owner_shortening(store: Database) -> None:
    from ganesha.work import finish

    job = await enqueue(store, text="Длинная команда. " * 100)
    await store.run(lambda c: finish(c, job, "resolved", "Владелец сверил результат."))
    latest = await enqueue(store, "2")
    snap = await store.run(
        lambda c: snapshot(c, job=latest, model="test", zone="UTC", instructions="", media={})
    )
    shown = Projection(snap).render(
        Level(frozenset({("F7", "event:1")})), outline=True, catalog="", guide=False
    )
    assert "Владелец сверил результат." in repr(shown.messages)
    assert repr(shown.messages).count("Реплика владельца") == 1


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "The input token count (17036) exceeds the maximum number of tokens allowed (8192)",
            Refusal("input", 8192),
        ),
        (
            "input length and max_tokens exceed context limit: 15000 + 32000 > 32768, decrease input length or max_tokens",
            Refusal("total", 32768),
        ),
        ("prompt is too long: 200001 tokens > 200000 maximum", Refusal("input", 200000)),
    ],
)
def test_provider_window(message: str, expected: Refusal) -> None:
    assert refused(ModelHTTPError(400, "test", {"error": {"message": message}})) == expected


async def test_reserve_must_fit_known_total(settings: Settings, store: Database) -> None:
    settings.max_tokens = 65536
    await store.run(lambda c: model_menu(c, settings, "context nano"))
    for i in range(10):
        await say(store, f"Тема {i}", "elsewhere", answer="Вступление. " + "материал. " * 1000)
    job = await enqueue(store, "q")
    attempts = []

    async def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts.append(len(repr(messages)))
        if len(attempts) == 1:
            raise ModelHTTPError(
                400,
                "test",
                {
                    "code": "context_length_exceeded",
                    "message": "maximum context length is 32768 tokens",
                },
            )
        return final()

    await Engine(settings, store, Direct("test", FunctionModel(request))).run(job)
    views = await store.rows("SELECT state,metrics,reason FROM context_views ORDER BY id")
    assert [r["state"] for r in views] == ["size", "done"], [tuple(v) for v in views]
    assert len(attempts) == 2 and attempts[1] < attempts[0]
    metrics = json.loads(views[1]["metrics"])
    assert metrics["estimate"] + metrics["reply"] <= 32768


@pytest.mark.parametrize("when", ["early", "standalone", "late", "http"])
async def test_codex_context_refusal(settings: Settings, store: Database, when: str) -> None:
    import httpx2
    from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider
    from test_direct import stream

    from ganesha.direct import CodexProfile, Router

    sent: list[bytes] = []

    def send(r: httpx2.Request) -> httpx2.Response:
        sent.append(r.content)
        if len(sent) > 1:
            return stream(r, compact=True)
        error = {
            "code": "context_length_exceeded",
            "message": "Your input exceeds the context window of this model.",
        }
        if when == "http":
            return httpx2.Response(413, json={"error": error})
        full = stream(r, compact=True).text.split("\n\n")
        count = {"early": 2, "standalone": 0, "late": 3}[when]
        failed = {
            "type": "response.failed",
            "sequence_number": count or 3,
            "response": {"id": "resp_1", "status": "failed", "error": error},
        }
        text = (
            "\n\n".join([*full[:count], "event: response.failed\ndata: " + json.dumps(failed)])
            + "\n\n"
        )
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=text)

    settings.max_tokens = 65536
    await store.run(lambda c: model_menu(c, settings, "context nano"))
    await say(store, "Старая тема", "elsewhere", answer="Цена. " + "музей " * 2200)
    source = CodexProfile(settings.home / "codex.json")
    await source.save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    job = await enqueue(store, "q")
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client,
        Router(settings, store) as router,
    ):
        router.codex = OpenAICodexProvider(credential_source=source, http_client=client)
        await Engine(settings, store, router).run(job)
    assert not await store.rows("SELECT * FROM calls")
    if when == "late":
        assert len(sent) == 1
        assert (await store.rows("SELECT state FROM context_views"))[0][0] == "failed"
    else:
        assert len(sent) == 2 and len(sent[0]) > len(sent[1])
        assert [r[0] for r in await store.rows("SELECT state FROM context_views ORDER BY id")] == [
            "size",
            "done",
        ]
        assert (await store.rows("SELECT state FROM costs ORDER BY id"))[0][0] == "rejected"


@pytest.mark.parametrize("provider", ["google", "anthropic"])
async def test_voice_notes_restored_if_they_fit_sdk_body(
    settings: Settings, store: Database, provider: str
) -> None:
    from pydantic import SecretStr

    from ganesha.context_request import Round
    from ganesha.direct import Router
    from ganesha.request_size import meter

    media: dict[int, list[Any]] = {}
    (settings.workspace / "a").write_text("Первое чтение. ")
    for i in range(30):
        job = await enqueue(store, str(i), text="")
        await Engine(
            settings, store, Script(call("read_file", f"r{i}", path="a"), final("Принято.")).direct
        ).run(job)
        note = "Поправка только после 15:00" if i == 0 else "Ещё одно уточнение в плане."
        media[job] = [f"Голосовое {i} от владельца. Заметка о голосе. " + note + " факт." * 40]
    latest = await enqueue(store, "end", text="Теперь составь план.")
    settings.model = f"{provider}:new-model"
    settings.max_tokens = 1024
    limit = room_for(6959)  # Описания хроники, памяти и поиска выросли.
    settings.windows = {settings.model: ModelLimits(total=limit)}
    setattr(settings, provider + "_api_key", SecretStr("offline-test"))
    snap = await store.run(
        lambda c: snapshot(
            c, job=latest, model=settings.model, zone="UTC", instructions="", media=media
        )
    )
    async with Router(settings, store) as router:
        model = await router.select(latest)
        tools = {t.name: t for t in Engine(settings, store, router).tools}
        async with meter(model) as m:
            round_ = Round(settings, settings.model, tools, Projection(snap), m)
            view = await round_.start()
            assert view.estimated + view.reply <= limit
            assert "Поправка только после 15:00" in repr(view.content.messages)
            assert repr(view.content.messages).count("Заметка о голосе.") == 30


async def test_migrate_consumed_groups(settings: Settings) -> None:
    import sqlite3

    async with Database(settings.database, create=True) as db:
        (settings.workspace / "schedule").write_text("Ход до обновления")
        await Engine(settings, db, Script(read_both(), final()).direct).run(await enqueue(db))
        assert (await db.rows("SELECT consumed FROM turns WHERE id=2"))[0][0] == 1
    with sqlite3.connect(settings.database) as old:
        old.executescript(
            "ALTER TABLE telegram DROP COLUMN findings_topic;"
            "DROP INDEX wake_ideas; DROP INDEX owner_contact; DROP INDEX published_time; DROP INDEX unknown_time;"
            "DROP TRIGGER index_publication; DROP INDEX publication;"
            "ALTER TABLE outbox DROP COLUMN finding; ALTER TABLE outbox DROP COLUMN attempted;"
            "DROP TABLE activity; DROP TABLE findings;"
            "DROP TABLE runs; DROP TABLE plan_inputs; DROP TABLE plans;"
            "DROP TABLE peer_inputs; DROP TABLE delegations;"
            "DROP TABLE coding_notes; DROP TABLE coding;"
            "DROP TABLE mcp_bindings; DROP TABLE mcp_servers;"
            "DROP TABLE package_checks; DROP TABLE skill_bindings; DROP TABLE skills; DROP TABLE skill_versions;"
            "DROP TABLE actions; DROP TABLE decisions; ALTER TABLE outbox DROP COLUMN delivered;"
            "DROP TABLE continuations; DROP TABLE context_views; PRAGMA user_version=8;"
        )
    old.close()
    async with Database(settings.database, create=True) as upgraded:
        latest = await enqueue(upgraded, "next")
        snap = await upgraded.run(
            lambda c: snapshot(c, job=latest, model="other", zone="UTC", instructions="", media={})
        )
        assert ("F2", "group:1") in Projection(snap).changes
        assert (settings.workspace / "count").read_text() == "x"


async def test_hidden_owner_history_stays_hidden_until_requested(
    settings: Settings, store: Database
) -> None:
    for i in range(6):
        await say(store, f"Архив {i} " + "длинная реплика " * 300, session=0)
    (settings.workspace / "schedule").write_text("15:30")
    job = await enqueue(store, "now", "one", "Посмотри расписание")
    accepted = 0

    async def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal accepted
        if "длинная реплика" in repr(messages):
            raise ModelContextWindowExceededError("test", "context window exceeded")
        accepted += 1
        if accepted <= 3:
            return call("read_file", f"id{accepted}", path="schedule")
        return final("15:30")

    await Engine(settings, store, Direct("test", FunctionModel(request))).run(job)
    views = await store.rows("SELECT state,reason FROM context_views ORDER BY id")
    first = next(i for i, v in enumerate(views) if v["state"] == "done")
    assert views[first]["reason"] == "memory_rest"
    assert [v["state"] for v in views[first:]] == ["done"] * 4


async def test_new_limit_does_not_pay_for_guide_with_history(
    settings: Settings, store: Database
) -> None:
    settings.max_tokens = 1024
    (settings.workspace / "project").write_text("P" * 16384)
    job = await enqueue(store)
    attempts = 0

    async def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return call("read_file", "project", path="project")
        if attempts == 2:
            return call("read_memory", "guide", address="guide:development")
        if attempts == 3:
            latest = await store.rows("SELECT metrics FROM context_views ORDER BY id DESC LIMIT 1")
            total = json.loads(latest[0][0])["estimate"] + settings.max_tokens - 1
            raise ModelHTTPError(
                400, "test", {"error": {"message": f"maximum context length is {total} tokens"}}
            )
        return final()

    await Engine(settings, store, Direct("test", FunctionModel(request))).run(job)
    views = await store.rows("SELECT state,forms FROM context_views ORDER BY id")
    assert [v["state"] for v in views] == ["done", "done", "size", "unfit"]
    assert attempts == 3 and views[-1]["forms"] == views[-2]["forms"]
    assert "руководством" in (await store.rows("SELECT answer FROM inbox"))[0][0]


@pytest.mark.parametrize("provider", ["openai", "openai-codex"])
async def test_responses_voice_is_one_binary_part(provider: str) -> None:
    from pydantic_ai.messages import BinaryContent, ModelRequest, UserPromptPart
    from pydantic_ai.models.test import TestModel

    from ganesha.request_size import meter

    async with meter(Direct(f"{provider}:gpt-6.3-astra", TestModel())) as m:
        sizes = []
        for length in (32_000, 64_000):
            audio = BinaryContent(data=b"OggS" + b"x" * length, media_type="audio/ogg")
            request = ModelRequest([UserPromptPart(["Время встречи?", audio])])
            sizes.append(await m.size([request], [], 1024))
    short, long = sizes
    assert short.media == long.media == 1
    assert short.raw == long.raw < 2000
    assert short.wire < long.wire and short.digest != long.digest

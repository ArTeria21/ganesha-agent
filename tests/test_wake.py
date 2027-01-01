"""Синтетическое время, текущие редакции и реальные границы wake."""

import json
import sqlite3
from dataclasses import replace
from datetime import UTC, date, datetime
from functools import partial
from typing import Any
from unittest.mock import Mock

import pytest
import test_background
from test_background import launch, start, worker
from test_engine import Script, enqueue, final
from test_memory import context, remember, say
from test_schedule import START, TOPIC, VIENNA, advance, issue
from test_telegram import bind, packet, update

from ganesha import background, scheduler, wake
from ganesha.config import ModelLimits, Settings
from ganesha.db import Database
from ganesha.delivery import retry_delivery
from ganesha.forget import forget
from ganesha.recall import read
from ganesha.tools import ToolFailure
from ganesha.work import finish, recover

route = test_background.route


@pytest.fixture(autouse=True)
def freeze(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(background, "time", Mock(time=lambda: START))


async def agenda(db: Database, job: int, stamp: int) -> dict[str, Any]:
    now = datetime.fromtimestamp(stamp, UTC)
    return dict(json.loads(await db.run(lambda c: background.agenda(c, job, now))))


async def test_wake_clock_after_silence(settings: Settings) -> None:
    end = START + 14 * 86400
    async with Database(settings.database, create=True) as db:
        await bind(
            db, *(update(i, "Тест", TOPIC, date=START - (5 - i) * 86400) for i in range(2, 6))
        )
        for job in range(1, 5):
            await db.run(partial(finish, job=job, state="done", answer="Ответ"))
        await start(db, settings)
        await issue(db, settings, kind="reminder", body="Таймер", rule="every 3h", job=None)

        def hours(c: sqlite3.Connection) -> None:
            for n in range(1, 336):
                [(job, _)], _ = scheduler.tick(c, START + n * 3600)
                if n in (1, 2):
                    run = c.execute(scheduler.RUN + " WHERE r.job=?", (job,)).fetchone()
                    background.publish(c, run, background.Finding(body=f"Мысль {n}"), 0)
                    c.execute(
                        "UPDATE outbox SET state=?,attempted=?,delivered=? WHERE job=?",
                        (
                            "sent" if n == 1 else "failed",
                            START + n * 3600,
                            START + 3600 if n == 1 else None,
                            job,
                        ),
                    )
                finish(c, job, "done", "Самостоятельная запись")

        await db.run(hours)
    async with Database(settings.database) as db:
        await db.run(recover)
        [work] = await advance(db, end)
        data = await agenda(db, work[0], end)
        assert await db.rows("SELECT 1 FROM runs WHERE plan=2 AND outcome='ok'")
        assert "contact" in data
        clock = data["contact"]
        assert clock["first_available"]["elapsed_seconds"] == 17 * 86400
        assert clock["last_incoming"]["elapsed_seconds"] == 14 * 86400
        assert clock["rhythm"] == {
            "last_n_inputs": 4,
            "limit": 256,
            "active_dates": 4,
            "completed_gaps": 3,
            "median_days": 1,
            "since": "2026-12-31",
            "open_days": 14,
            "difference_days": 13,
        }
        assert clock["last_confirmed_wake"]["sent"]["elapsed_seconds"] == 335 * 3600
        assert "Тест" not in json.dumps(clock, ensure_ascii=False)
        await db.run(lambda c: retry_delivery(c, 6))
        assert (await agenda(db, work[0], end))["contact"] == clock
        await db.execute("UPDATE outbox SET state='unknown',attempted=? WHERE job=6", end)
        after = (await agenda(db, work[0], end))["contact"]
        assert after.pop("unknown_delivery")["event"] == "event:6" and after == clock
        await db.run(lambda c: retry_delivery(c, 6, received=1))
        verified = (await agenda(db, work[0], end))["contact"]["last_confirmed_wake"]
        assert verified["state"] == "verified" and "sent" not in verified
        assert verified["attempt_only"]["elapsed_seconds"] == 0
        await packet(db, update(6, "Снова здесь", TOPIC, date=end))
        assert (await agenda(db, work[0], end))["contact"]["last_incoming"] == clock[
            "last_incoming"
        ]
        await db.run(lambda c: finish(c, work[0], "done"))
        [next_work] = await advance(db, end + 3600)
        new = (await agenda(db, next_work[0], end))["contact"]
        assert new["last_incoming"]["elapsed_seconds"] == 0
        assert new["last_confirmed_wake"] == verified
        assert new["first_available"] == clock["first_available"]
        assert new["rhythm"]["open_days"] == 0


async def test_short_dst_and_forgetting(store: Database) -> None:
    now = datetime(2027, 3, 28, 12, tzinfo=VIENNA)

    def clock(c: sqlite3.Connection) -> dict[str, Any]:
        return wake.contact(c, 999, now)

    assert (await store.run(clock))["first_available"] is None
    job = await enqueue(store)
    await store.execute("UPDATE inbox SET received=?", int(now.timestamp()) - 23 * 3600)
    await store.run(lambda c: finish(c, job, "done"))
    data = await store.run(clock)
    assert data["rhythm"]["open_days"] == 1 and data["rhythm"]["median_days"] is None
    assert data["last_incoming"]["elapsed_seconds"] == 23 * 3600
    preview = await store.run(lambda c: forget(c, store.path, "event:1", None))
    await store.run(lambda c: forget(c, store.path, "event:1", preview.split()[-1]))
    assert (await store.run(clock))["last_incoming"] is None
    await enqueue(store, "midnight")
    midnight = datetime(2027, 3, 28, 0, 1, tzinfo=VIENNA)
    await store.execute("UPDATE inbox SET received=? WHERE id=2", int(midnight.timestamp()) - 120)
    data = await store.run(lambda c: wake.contact(c, 2, midnight))
    assert data["last_incoming"]["elapsed_seconds"] == 120 and data["rhythm"]["open_days"] == 1


async def test_semester(settings: Settings, store: Database) -> None:
    await bind(store)
    ctx = await context(settings, store, "Проверяй доступность курса до семестра")
    await issue(store, settings, kind="task", body="Проверка курса", rule="0 6 * * 1")
    await issue(store, settings, kind="reminder", body="Скрытый текст", rule="every 90d", job=None)
    refs = ["event:1"]
    key = "knowledge/plan-1"
    old = await remember(ctx, key, "Прошлое условие", refs, cue="promise@1")
    revision = await remember(
        ctx,
        key,
        "Успеть записаться. До начала семестра 10 января. Согласовано в беседе.",
        refs,
        previous=old,
        cue="promise@1",
        happened=date(2027, 1, 2),
    )
    idea = await remember(ctx, "knowledge/intent-trip", "Вместе выбрать маршрут", refs, cue="joint")
    await remember(
        ctx, "knowledge/intent-private", "Только здесь", refs, cue="decision", local=True
    )
    engine = worker(settings, store, Script(final(), final()))
    for day in (1, 8):
        await launch(engine, START + day * 86400)
    await start(store, settings, now=START + 9 * 86400)
    [work] = await advance(store, START + 10 * 86400)
    before = await store.rows("SELECT * FROM plans")
    data = await agenda(store, work[0], START + 10 * 86400)
    assert before == await store.rows("SELECT * FROM plans")
    legacy, task = data["plans"]["items"]
    assert legacy["basis"] is None and "Скрытый текст" not in str(data)
    assert task["outcome"] == "quiet" and task["input"] == "event:1"
    assert task["basis"]["reviewed_on"] == "2027-01-02" and "10 января" in task["basis"]["summary"]
    assert task["basis"]["address"] == f"memo:{revision}"
    assert (await store.run(lambda c: read(c, f"memo:{revision}", work[0])))["refs"] == refs
    assert [i["origin"] for i in data["ideas"]["items"]] == ["joint"]
    assert "Только здесь" not in str(data) and "Прошлое условие" not in str(data)
    await remember(ctx, "knowledge/intent-trip", "", [], previous=idea, archive=True)
    for version, action in enumerate(("pause", "resume", "edit", "delete"), 1):
        await issue(
            store,
            settings,
            number=1,
            action=action,
            revision=version,
            **({"body": "Новый курс"} if action == "edit" else {}),
        )
        data = await agenda(store, work[0], START + 10 * 86400)
        assert not data["ideas"]["items"]
        if action != "delete":
            task = data["plans"]["items"][1]
            assert task["obsolete"] == f"memo:{revision}" and task["basis"] is None
            assert task["state"] == ("paused" if action == "pause" else "on")
        else:
            assert data["plans"]["items"] == [legacy]
    script = Script(final())
    await worker(settings, store, script).run_claimed(*work)
    assert len(script.requests) == 1 and "last_incoming" in repr(script.requests)
    assert "10 января" not in repr(script.requests)
    assert not await store.rows("SELECT 1 FROM outbox WHERE job=?", work[0])


async def test_page_and_stop(settings: Settings, store: Database) -> None:
    await bind(store)
    ctx = await context(settings, store)
    for n in range(5):
        await remember(
            ctx, f"knowledge/intent-i{n}", f"Тема {n} " + "я" * 5000, ["event:1"], cue="hypothesis"
        )
        await issue(store, settings, kind="reminder", body=str(n), rule="every 10d")
    await start(store, settings)
    [work] = await advance(store, START + 3600)
    data = await agenda(store, work[0], START + 3600)
    assert len(str(data["ideas"])) < 1300
    note = data["ideas"]["items"][0]
    assert note["summary"].endswith("…")
    assert len((await store.run(lambda c: read(c, note["address"], work[0])))["body"]) > 5000
    for section in ("ideas", "plans"):
        address = data[section]["read_memory"]
        more = await store.run(partial(read, address=address, job=work[0]))
        assert len(more["items"]) == 2 and "read_memory" not in more
        with pytest.raises(ToolFailure):
            await store.run(partial(read, address=address, job=ctx.job))
    await store.run(lambda c: finish(c, work[0], "cancelled"))
    with pytest.raises(ToolFailure):
        await store.run(partial(read, address=data["plans"]["read_memory"], job=work[0]))
    await store.run(recover)
    assert not await store.rows("SELECT 1 FROM outbox WHERE job=?", work[0])
    assert not await store.rows("SELECT 1 FROM runs WHERE ended IS NULL")


async def test_ordered_wake_under_pressure(settings: Settings, store: Database) -> None:
    await bind(store)
    for i in range(6):
        await say(store, f"Слово {i} " + "длинная реплика " * 2000)
    await start(store, settings)
    script = Script(final())
    script.direct = replace(script.direct, name="openai:fixture")
    settings.windows = {script.direct.name: ModelLimits(total=24000)}
    settings.max_tokens = 1024
    job = await launch(worker(settings, store, script))
    [view] = await store.rows("SELECT forms,state FROM context_views WHERE job=?", job)
    assert view["state"] == "done" and json.loads(view["forms"])
    [request] = script.requests
    assert "last_incoming" in repr(request) and "last_incoming" not in repr(request[0])
    assert not await store.rows("SELECT 1 FROM outbox WHERE job=?", job)

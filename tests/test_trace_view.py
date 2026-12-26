"""Следы собственного хода открываются по запросу. Синтетика R6, внешние сервисы на подменах."""

import json
from functools import partial
from typing import Any

import pytest
import test_background
from test_background import launch, start, worker
from test_engine import Script, enqueue, final
from test_memory import say
from test_schedule import START, advance, issue
from test_skills import call
from test_telegram import bind

from ganesha import schedule
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.forget import forget, plan
from ganesha.memory import MEMORY_TOOLS
from ganesha.recall import read, text
from ganesha.tools import ToolFailure
from ganesha.work import recover

route = test_background.route  # фоновый маршрут для каждого теста
LINK = "https://example.org/print"
NOTE = "Состав проверен. Дальше сравнить оттиски"


async def trace(db: Database, job: int, focus: int) -> dict[str, Any]:
    return await db.run(lambda c: read(c, f"event:{job}", focus))


async def study(settings: Settings, store: Database) -> int:
    """Фоновый ход: сохранил вывод, получил отказ, сделал повтор чтения и промолчал."""
    await bind(store)
    await start(store, settings)
    script = Script(
        call(
            "write_memory",
            "save",
            key="knowledge/print",
            previous=0,
            body=f"{NOTE} {LINK}",
            refs=["event:1"],
        ),
        call("write_memory", "bad", key="knowledge/bad", previous=0, body="СЕКРЕТ-АРГ", refs=[]),
        call("read_memory", "look", address="memo:999"),
        call("background_result", "quiet", outcome="quiet", reason="Оставлю себе", findings=[]),
        final("Сравню оттиски позже"),
    )
    return await launch(worker(settings, store, script))


async def test_later_turn_and_owner_see_facts(settings: Settings, store: Database) -> None:
    job = await study(settings, store)
    ask = await enqueue(store, "ask", text="Чем занимался, что проверил?")
    run = (await trace(store, job, ask))["run"]
    assert run["plan"] == 1 and run["outcome"] == "quiet" and "delivery" not in run
    saved, refused, missing, quiet = run["calls"]
    assert saved == {"tool": "write_memory", "state": "done", "memo": saved["memo"]}
    assert saved["memo"].startswith("memo:")
    assert refused == {"tool": "write_memory", "state": "rejected"}
    assert missing["tool"] == "read_memory" and missing["state"] != "done"
    assert quiet == {"tool": "background_result", "state": "done"}
    # Только факты: ни аргументов, ни результатов вызовов.
    assert "СЕКРЕТ-АРГ" not in text(run) and LINK not in text(run)
    # По адресу можно продолжить с того же вывода.
    assert NOTE in (await store.run(lambda c: read(c, saved["memo"], ask)))["body"]

    listed = (await store.run(lambda c: schedule.listing(c, 1)))[0]["history"][0]
    assert listed["event"] == f"event:{job}"

    await store.run(lambda db: forget_event(db, settings, job))
    later = await enqueue(store, "later", text="А теперь?")
    with pytest.raises(ToolFailure):
        await trace(store, job, later)


def forget_event(db: Any, settings: Settings, job: int) -> None:
    preview = forget(db, settings.database, f"event:{job}", None)
    token = preview.rsplit("--confirm ", 1)[1].split()[0]
    forget(db, settings.database, f"event:{job}", token)


async def test_found_is_not_delivery_and_closed_sources(
    settings: Settings, store: Database
) -> None:
    await bind(store)
    await start(store, settings)
    finding = {"body": "Сравнил оттиски, расскажу подробнее"}
    script = Script(
        call("background_result", "note", outcome="found", reason="Есть мысль", findings=[finding]),
        final(),
    )
    job = await launch(worker(settings, store, script))
    ask = await enqueue(store, "ask", text="Ты это отправил?")
    run = (await trace(store, job, ask))["run"]
    assert run["outcome"] == "found" and run["delivery"] == ["pending"]
    assert len(run["findings"]) == 1

    await store.execute(
        "INSERT INTO web(job,operation,fingerprint,sent_keys,state) VALUES(?,'open','f','[]','done')",
        job,
    )
    await store.execute(
        "INSERT INTO sources(request,cache_key,data) SELECT max(id),'k',? FROM web",
        json.dumps({"url": LINK, "version": "v1", "excerpt": "Состав"}),
    )
    run = (await trace(store, job, ask))["run"]
    assert run["closed_sources"] == 1 and "sources" not in run and LINK not in text(run)
    await store.execute(
        """INSERT INTO memories(name,kind,author,body,cue,refs)
           VALUES('knowledge/link','knowledge','Ganesha','Оттиски','','["source:1"]')"""
    )
    run = (await trace(store, job, ask))["run"]
    assert run["sources"] == ["source:1"] and "closed_sources" not in run


async def test_paused_run_keeps_done_work(settings: Settings, store: Database) -> None:
    job = await study(settings, store)
    ask = await enqueue(store, "ask", text="Что успел до паузы?")
    await store.execute("UPDATE runs SET outcome='cancelled' WHERE job=?", job)
    # Пропущенный повтор не должен читаться как второе выполнение.
    await store.execute("UPDATE calls SET reused=1 WHERE name='background_result'")
    run = (await trace(store, job, ask))["run"]
    assert run["outcome"] == "cancelled" and run["calls"][0]["state"] == "done"
    assert run["calls"][-1]["repeat"] == "пропущен, взята прежняя квитанция"


async def test_long_run_keeps_last_calls(settings: Settings, store: Database) -> None:
    job = await study(settings, store)
    ask = await enqueue(store, "ask", text="Что делал в конце?")
    await store.execute(
        """WITH RECURSIVE n(i) AS (SELECT 100 UNION ALL SELECT i+1 FROM n WHERE i<149)
           INSERT INTO calls(turn,ordinal,call_id,name,effect,state,result)
           SELECT (SELECT max(id) FROM turns WHERE job=?),i,'x'||i,'read_memory','read','done',
                  'не адрес' FROM n""",
        job,
    )
    run = (await trace(store, job, ask))["run"]
    assert len(run["calls"]) == 40 and run["omitted_calls"] == 14
    assert run["calls"][-1] == {"tool": "read_memory", "state": "done"}


async def test_timer_runs_have_no_event(settings: Settings, store: Database) -> None:
    job = await study(settings, store)
    reminder = await issue(store, settings, kind="reminder", rule="every 1h", body="Чай", job=None)
    await advance(store, START + 3600)

    def histories(db: Any) -> list[dict[str, Any]]:
        return [schedule.listing(db, n)[0]["history"][0] for n in (1, int(reminder["id"]))]

    wake, timer = await store.run(histories)
    assert wake["event"] == f"event:{job}" and "event" not in timer


async def test_owner_follows_trace_after_restart(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        job = await study(settings, db)
        (memo,) = (await db.rows("SELECT id FROM memories WHERE name='knowledge/print'"))[0]
    script = Script(
        call("scheduled_jobs", "jobs", number=1),
        call("read_memory", "event", address=f"event:{job}"),
        call("read_memory", "memo", address=f"memo:{memo}"),
        final("Продолжу со сравнения оттисков"),
    )
    async with Database(settings.database) as db:
        await db.run(recover)
        ask = await enqueue(db, "ask", text="Чем занимался, что проверил?")
        await Engine(settings, db, script.direct, (*MEMORY_TOOLS, *schedule.TOOLS)).run(ask)
        listed, opened, note = [
            row["result"]
            for row in await db.rows(
                """SELECT c.result FROM calls c JOIN turns t ON t.id=c.turn
                   WHERE t.job=? ORDER BY c.turn,c.ordinal""",
                ask,
            )
        ]
    assert f'"event":"event:{job}"' in listed
    assert f'"memo":"memo:{memo}"' in opened
    assert NOTE in note


async def test_dialog_turn_has_no_run(settings: Settings, store: Database) -> None:
    await bind(store)
    ask = await enqueue(store, "ask", text="Привет")
    assert "run" not in await trace(store, ask, ask)


@pytest.mark.parametrize("direct", [False, True], ids=["trace", "read"])
@pytest.mark.parametrize("kind", ["chronicle", "write_memory"])
async def test_listed_address_is_not_reading(
    settings: Settings, store: Database, kind: str, direct: bool
) -> None:
    """Адрес в следах хода не делает читателя зависимым от страницы. Настоящее чтение делает.

    Обычная заметка стирается вместе с написавшим её заданием, а значит и с читателями
    этого задания. Так было и без следов.
    """
    settings.shorten_answers = False
    await bind(store)
    told = await say(store, "Секрет эпизода")
    await start(store, settings)
    args: dict[str, Any] = (
        {"action": "page", "body": "Эпизод с секретом", "refs": [f"event:{told}"]}
        if kind == "chronicle"
        else {"key": "knowledge/secret", "previous": 0, "body": "Секрет", "refs": [f"event:{told}"]}
    )
    author = Script(call(kind, "save", **args), final())
    job = await launch(worker(settings, store, author))
    saved = (await store.rows("SELECT max(id) FROM memories"))[0][0]

    ask = await enqueue(store, "ask", text="Что делал?")
    target = f"memo:{saved}" if direct else f"event:{job}"
    reader = Script(
        call("read_memory", "look", address=target),
        call(
            "write_memory",
            "own",
            key="knowledge/other",
            previous=0,
            body="Постороннее",
            refs=[f"event:{ask}"],
        ),
        final(),
    )
    await Engine(settings, store, reader.direct, MEMORY_TOOLS).run(ask)
    other = (await store.rows("SELECT id FROM memories WHERE name='knowledge/other'"))[0][0]
    if not direct:
        seen = (await trace(store, job, ask))["run"]["calls"][0]
        assert f"memo:{saved}" in seen.values()
    for address in (f"memo:{saved}", f"event:{told}"):
        record = await store.run(partial(plan, path=settings.database, address=address))
        tied = direct or kind == "write_memory"
        assert (other in record["revisions"]) is tied, address

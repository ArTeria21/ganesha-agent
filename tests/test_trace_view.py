"""Следы собственного хода открываются по запросу. Синтетика R6, внешние сервисы на подменах."""

import json
from typing import Any

import pytest
import test_background
from test_background import launch, start, worker
from test_engine import Script, enqueue, final
from test_skills import call
from test_telegram import bind

from ganesha import schedule
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.forget import forget
from ganesha.recall import read, text
from ganesha.tools import ToolFailure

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
    assert saved == {"tool": "write_memory", "state": "done", "address": saved["address"]}
    assert saved["address"].startswith("memo:")
    assert refused == {"tool": "write_memory", "state": "rejected"}
    assert missing["tool"] == "read_memory" and missing["state"] != "done"
    assert quiet == {"tool": "background_result", "state": "done"}
    # Только факты: ни аргументов, ни результатов вызовов.
    assert "СЕКРЕТ-АРГ" not in text(run) and LINK not in text(run)
    # По адресу можно продолжить с того же вывода.
    assert NOTE in (await store.run(lambda c: read(c, saved["address"], ask)))["body"]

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
    # Повторно запрошенное действие отмечается: хост вернул прежний результат без исполнения.
    await store.execute("UPDATE calls SET reused=1 WHERE name='background_result'")
    run = (await trace(store, job, ask))["run"]
    assert run["outcome"] == "cancelled" and run["calls"][0]["state"] == "done"
    assert run["calls"][-1]["repeated"] is True


async def test_dialog_turn_has_no_run(settings: Settings, store: Database) -> None:
    await bind(store)
    ask = await enqueue(store, "ask", text="Привет")
    assert "run" not in await trace(store, ask, ask)

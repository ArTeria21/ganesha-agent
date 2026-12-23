"""Явная ссылка из общей заметки переживает смену сессии, остальная выдача остаётся локальной."""

import json
from functools import partial

import pytest
import test_background as bg
from test_engine import Script, enqueue, final
from test_memory import remember
from test_research import ASK, B, C, Provider, context
from test_skills import call
from test_telegram import bind

from ganesha.background import AGENDA
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.forget import forget
from ganesha.inbox import Input, accept
from ganesha.recall import ReadMemory, SearchMemory, read
from ganesha.research import Extract, ResearchPython
from ganesha.sources import OpenSource
from ganesha.tools import Context, ToolFailure
from ganesha.work import recover

provider = bg.provider
route = bg.route


async def test_resume_research_after_wake_and_restart(
    settings: Settings, provider: Provider
) -> None:
    async with Database(settings.database, create=True) as db:
        await bind(db)
        await bg.start(db, settings)
        (initial,) = await db.rows("SELECT id FROM current_memory WHERE name=?", AGENDA)
        begin = Script(
            call("extract", "get", urls=[B, C]),
            call(
                "write_memory",
                "save",
                key=AGENDA,
                previous=initial[0],
                body="Проверить время выставки",
                refs=["source:1"],
            ),
            final(),
        )
        first = await bg.launch(bg.worker(settings, db, begin))
        (saved,) = await db.rows("SELECT id FROM current_memory WHERE name=?", AGENDA)
        assert saved[0] != initial[0]
        (plan,) = await db.rows("SELECT next_at FROM plans")
    async with Database(settings.database) as db:
        await db.run(recover)
        again = Script(
            call("read_memory", "meta", address="source:1"),
            call("open_source", "full", source=1, offset=15000),
            call("search", "more", **ASK),
            call(
                "write_memory",
                "update",
                key=AGENDA,
                previous=saved[0],
                body="Выставка и адрес",
                refs=["source:1", "source:3"],
            ),
            final(),
        )
        second = await bg.launch(bg.worker(settings, db, again), plan[0])
        assert first != second
        states = await db.rows(
            "SELECT name,state FROM calls c JOIN turns t ON c.turn=t.id WHERE t.job=? ORDER BY t.id",
            second,
        )
        assert [tuple(r) for r in states] == [
            ("read_memory", "done"),
            ("open_source", "done"),
            ("search", "done"),
            ("write_memory", "done"),
        ]
        assert "с 15:00" in repr(again.requests[2])
        assert len(provider.bodies) == 2
        owner = await enqueue(db)
        inspect = Script(
            call("read_memory", "meta", address="source:1"),
            call("open_source", "full", source=1, offset=15000),
            final(),
        )
        await bg.worker(settings, db, inspect).run(owner)
        assert "с 15:00" in repr(inspect.requests[2])
        assert (await db.run(lambda c: read(c, "source:1", owner)))["url"] == B
        (memo,) = await db.rows("SELECT refs FROM current_memory WHERE name=?", AGENDA)
        assert json.loads(memo[0]) == ["source:1", "source:3"]
        for address in ("source:2", f"artifacts:{first}"):
            with pytest.raises(ToolFailure):
                await db.run(partial(read, address=address, job=owner))
        preview = await db.run(lambda c: forget(c, db.path, "source:1", None))
        assert all(f"event:{job}" in preview for job in (first, second, owner))
        await db.run(lambda c: forget(c, db.path, "source:1", preview.split()[-1]))
        after = await context(settings, db, "after")
        with pytest.raises(ToolFailure):
            await OpenSource(source=1).execute(after)
        with pytest.raises(ToolFailure):
            await ReadMemory(address="source:1").execute(after)


@pytest.mark.parametrize("archive", [True, False])
async def test_old_shared_revision_preserves_refs_until_forgotten(
    settings: Settings, store: Database, provider: Provider, archive: bool
) -> None:
    origin = await context(settings, store)
    await Extract(urls=[B, C]).execute(origin)
    key = "knowledge/gallery"
    prior = await remember(origin, key, "Открытие. Ещё проверить source:2", ["source:1"])
    await remember(origin, "knowledge/local", "Локально", ["source:2"], local=True)
    other = await context(settings, store, "other", background=True)
    found = await SearchMemory(query="Открытие", scope="knowledge").execute(other)
    assert f"memo:{prior}" in found
    assert "source:1" in await ReadMemory(address=f"memo:{prior}").execute(other)
    assert B in await OpenSource(source=1).execute(other)
    assert "Нет доступа" in await ResearchPython(code="await read_source(1)").execute(other)
    assert json.loads(await SearchMemory(query="Выставка", scope="artifacts").execute(other)) == {
        "artifacts": []
    }
    outsider = Input(external_id="p", route="peer", actor="peer", text="Запрос")
    (job,) = await accept(store, "test", [outsider])
    with pytest.raises(ToolFailure):
        await OpenSource(source=1).execute(Context(settings, store, job, outsider))
    with pytest.raises(ToolFailure):
        await OpenSource(source=2).execute(other)
    with pytest.raises(ToolFailure):
        await remember(other, "knowledge/extra", "Выставка", ["source:2"])
    refs = [] if archive else ["source:2"]
    latest = await remember(origin, key, "Изменение", refs, previous=prior, archive=archive)
    memo = json.loads(await ReadMemory(address=f"memo:{latest}").execute(other))
    old = json.loads(await ReadMemory(address=f"memo:{memo['previous']}").execute(other))
    assert "source:1" not in memo["refs"] and old["refs"] == ["source:1"]
    assert B in await OpenSource(source=1).execute(other)
    if not archive:
        # При предыдущей правке ссылка выпала. Следующая редакция может вернуть её.
        await remember(other, key, "Вместе", ["source:1", "source:2"], previous=latest)
    preview = await store.run(lambda c: forget(c, store.path, f"memo:{prior}", None))
    await store.run(lambda c: forget(c, store.path, f"memo:{prior}", preview.split()[-1]))
    with pytest.raises(ToolFailure):
        await OpenSource(source=1).execute(other)
    with pytest.raises(ToolFailure):
        await ReadMemory(address="source:1").execute(other)
    assert B in await OpenSource(source=1).execute(origin)


async def test_shared_refs_exclude_private_materials(
    settings: Settings, store: Database, provider: Provider
) -> None:
    origin = await context(settings, store)
    await Extract(urls=[B, C]).execute(origin)
    await store.execute(
        """INSERT INTO media(job,kind,file_id,artifact) VALUES (?,'voice','local','{}')""",
        origin.job,
    )
    voice = f"media:{origin.job}"
    await remember(origin, "knowledge/museum", "Описание", ["source:1", "source:2", voice])
    # Имитация старой базы с адресами, которые новый загрузчик отклоняет.
    await store.execute(
        "UPDATE sources SET data=json_set(data,'$.url','http://localhost') WHERE id=1"
    )
    await store.execute(
        "UPDATE sources SET data=json_set(data,'$.final_url',?) WHERE id=2", C + "?token=private"
    )
    other = await context(settings, store, "another")
    for number in (1, 2):
        with pytest.raises(ToolFailure):
            await OpenSource(source=number).execute(other)
        with pytest.raises(ToolFailure):
            await ReadMemory(address=f"source:{number}").execute(other)
    with pytest.raises(ToolFailure):
        await ReadMemory(address=voice).execute(other)

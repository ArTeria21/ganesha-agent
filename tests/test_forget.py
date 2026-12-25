"""Забывание после свёртки, страниц и чтения прошлого. Всё на синтетике."""

import shutil
import sqlite3

from pydantic_ai.messages import ModelResponse, ToolCallPart
from test_engine import Script, enqueue, final
from test_memory import context, erase, say

from ganesha import memory_files
from ganesha.artifacts import prepare
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.forget import HARD, KEPT, READ, SOFT, forget, links, reach
from ganesha.recall import SearchMemory

MARK = "Marker777Xyz"


def tool(name: str, ident: str, **args: object) -> ModelResponse:
    return ModelResponse([ToolCallPart(name, args, ident)], finish_reason="tool_call")


async def cached(file_id: str, size: int | None) -> bytes:
    raise AssertionError("Файл уже в хранилище")


async def work(db: Database, settings: Settings, words: str, *replies: ModelResponse) -> Script:
    script = Script(*replies)
    number = str((await db.rows("SELECT count(*)+1 FROM inbox"))[0][0])
    job = await enqueue(db, number, text=words)
    # С загрузчиком движок кладёт в запрос и вложения беседы.
    await Engine(settings, db, script.direct, download=cached).run(job)
    return script


async def preview(db: Database, address: str) -> str:
    def look(c: sqlite3.Connection) -> str:
        return forget(c, db.path, address, None)

    return await db.run(look)


async def latest(db: Database, name: str = "") -> int:
    sql = "SELECT coalesce(max(id),0) FROM memories" + (" WHERE name=?" if name else "")
    return int((await db.rows(sql, *([name] if name else [])))[0][0])


async def statuses(db: Database) -> list[str]:
    return [r["status"] for r in await db.rows("SELECT status FROM inbox ORDER BY id")]


def test_path_strength() -> None:
    graph = {
        "event:1": {"event:2": SOFT, "event:3": READ},
        "event:2": {"event:4": HARD, "memo:9": HARD},
        # Свой источник читавшего задания замыкает круг, но жёстким его не делает.
        "event:3": {"event:2": HARD, "source:5": HARD},
        "source:5": {"event:3": HARD},
    }
    assert reach(graph, "event:1") == {
        "event:1": HARD,
        "event:2": READ,
        "event:3": READ,
        "event:4": READ,
        "source:5": READ,
        "memo:9": READ,
    }
    # Дальше мягкого задания обход идёт мягко и не заходит в заметки.
    soft = {"event:1": {"event:2": SOFT}, "event:2": {"memo:9": HARD, "event:3": HARD}}
    assert reach(soft, "event:1") == {"event:1": HARD, "event:2": SOFT, "event:3": SOFT}
    both = {"event:1": {"event:2": SOFT, "event:3": HARD}, "event:3": {"event:2": HARD}}
    assert reach(both, "event:1")["event:2"] == HARD


async def test_stronger_of_two_links_wins(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        await say(db, f"Секрет {MARK}", "local", session=0)
        await work(
            db,
            settings,
            "Прочитай и запиши эпизод",
            tool("read_memory", "r", address="event:1"),
            tool("chronicle", "p", action="page", refs=["event:1"], body="Эпизод"),
            final(),
        )
        # Ответ на реплику жёстче страницы о ней же.
        reply = await say(db, "Да", "local", session=0)
        await db.execute(
            "UPDATE inbox SET payload=json_set(payload,'$.reply_to',1) WHERE id=?", reply
        )
        await db.execute(
            """INSERT INTO turns(job,model,response,digest,problem) VALUES (?,'m',?,'','x')""",
            reply,
            b'[{"parts":[{"tool_name":"chronicle","args":{"refs":["event:1"]}}]}]',
        )
        await db.execute(
            """INSERT INTO calls(turn,ordinal,call_id,name,effect,state,result)
               SELECT max(id),0,'c','chronicle','write','rejected','' FROM turns"""
        )
        graph = await db.run(links)
        assert graph["event:1"]["event:2"] == READ
        assert graph["event:1"][f"event:{reply}"] == HARD


async def test_soft_job_with_file_passes_erasure_on(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        await say(db, f"Секрет {MARK}", "local", session=0)
        await work(
            db,
            settings,
            "Запиши эпизод",
            tool("chronicle", "p", action="page", refs=["event:1"], body="Эпизод"),
            final(f"В эпизоде {MARK}"),
        )
        await work(
            db,
            settings,
            "Что ты ответил?",
            tool("read_memory", "r", address="event:2"),
            final(f"Ответил: {MARK}"),
        )
        await db.execute("INSERT INTO media(job,kind,file_id) VALUES (2,'document','x')")
        await erase(db, "event:1")
        assert await statuses(db) == ["forgotten", "forgotten", "resolved"]
        script = await work(db, settings, "Продолжим", final("Продолжаю"))
        assert MARK not in repr(script.requests[0])
    assert MARK.encode() not in settings.database.read_bytes()


async def test_forget_after_fold_and_page_keeps_owner_and_identity(settings: Settings) -> None:
    (settings.workspace / "schedule").write_text(f"{MARK} расписание")
    ask = "Сверни и запиши эпизод"
    backup = settings.database.with_suffix(".old")
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, settings.home))
        await work(
            db, settings, f"План {MARK}", tool("read_file", "r", path="schedule"), final(MARK)
        )
        page = await latest(db) + 1
        identity = await latest(db, "identity")
        await work(
            db,
            settings,
            ask,
            tool(
                "compact_context",
                "f",
                action="fold",
                groups=[1],
                note=f"{MARK} заметка",
                reason="Прочитано",
            ),
            tool("chronicle", "p", action="page", refs=["event:1"], body=f"{MARK} эпизод"),
            tool("chronicle", "a", action="accept", revision=page),
            tool(
                "write_memory",
                "w",
                key="identity",
                previous=identity,
                body="Новая личность",
                refs=[],
            ),
            final(f"Записал {MARK}"),
        )
        current = await latest(db, "identity")
        assert current > identity
        await work(db, settings, "Дальше", final("Хорошо"))
        # Карточка хода работы сохранённой реплики тоже производная.
        await db.execute(
            """INSERT INTO inbox(source,external_id,route,actor,task,payload,status)
               SELECT 'progress','p',route,'control',task,
                 json_object('external_id','p','route',route,'actor','control','text',''),'done'
               FROM inbox WHERE id=2"""
        )
        await db.execute(
            """INSERT INTO outbox(job,part,route,body) VALUES
               ((SELECT max(id) FROM inbox),0,'local',?)""",
            f"Читал {MARK}",
        )
    shutil.copyfile(settings.database, backup)
    async with Database(settings.database) as db:
        shown = await preview(db, "event:1")
        gone, left = shown.split("Реплики, которые останутся")
        assert "event:1" in gone and "event:2" not in gone and ask in left
        assert "identity —" not in shown
        await erase(db, "event:1")
    for restored in (False, True):
        if restored:
            shutil.copyfile(backup, settings.database)
        async with Database(settings.database, create=True) as db:
            assert (await statuses(db))[:3] == ["forgotten", "resolved", "done"]
            assert await latest(db, "identity") == current
            ctx = await context(settings, db, "Найди", "local")
            assert MARK not in await SearchMemory(query=MARK).execute(ctx)
            script = await work(db, settings, "Продолжим", final("Продолжаю"))
            request = repr(script.requests[0])
            assert MARK not in request and ask in request and KEPT in request
            assert (await statuses(db))[-1] == "done"
        assert MARK.encode() not in settings.database.read_bytes()


async def test_reading_job_keeps_words_and_names_rollback(settings: Settings) -> None:
    quote = f"Да, именно {MARK}"
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, settings.home))
        await say(db, f"Секрет {MARK}", "local", session=0)
        identity = await latest(db, "identity")
        await work(
            db,
            settings,
            quote,
            tool("read_memory", "r", address="event:1"),
            tool(
                "write_memory",
                "w",
                key="identity",
                previous=identity,
                body=f"Личность {MARK}",
                refs=[],
            ),
            final(f"Прочитал {MARK}"),
        )
        shown = await preview(db, "event:1")
        assert quote in shown.split("Реплики, которые останутся")[1]
        assert f"ВНИМАНИЕ: identity — станет текущей memo:{identity}" in shown
        assert "исчезнет следующих редакций: 1." in shown
        await erase(db, "event:1")
        assert await statuses(db) == ["forgotten", "resolved"]
        assert await latest(db, "identity") == identity
        # Цитату в своей реплике владелец забывает отдельно.
        await erase(db, "event:2")
        assert await statuses(db) == ["forgotten", "forgotten"]
    assert MARK.encode() not in settings.database.read_bytes()


async def test_soft_job_leaves_other_memos_for_owner_review(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        await say(db, f"Секрет {MARK}", "local", session=0)
        for number, words in enumerate(("Без файла", "С файлом")):
            page = await latest(db) + 1
            await work(
                db,
                settings,
                words,
                tool("chronicle", "p", action="page", refs=["event:1"], body=f"{MARK} {number}"),
                tool("chronicle", "a", action="accept", revision=page),
                tool(
                    "write_memory",
                    "w",
                    key=f"knowledge/other-{number}",
                    previous=0,
                    body=f"Постороннее {number}",
                    refs=[f"event:{number + 2}"],
                ),
                final(),
            )
        await db.execute("INSERT INTO media(job,kind,file_id) VALUES (3,'document','x')")
        await db.execute(
            """INSERT INTO web(job,operation,fingerprint,sent_keys,state)
               VALUES (2,'search','f','[]','done')"""
        )
        await db.execute("INSERT INTO sources(request,cache_key,data) VALUES (1,'k','{}')")
        await db.execute(
            """INSERT INTO memories(name,kind,author,body,cue,archived,refs)
               VALUES ('knowledge/cites','knowledge','owner','По источнику','',0,'["source:1"]')"""
        )
        shown = await preview(db, "event:1")
        gone, left = shown.split("Реплики, которые останутся")
        assert "С файлом" in gone and "Без файла" in left
        checked = shown.split("Не удалены, проверьте:")[1]
        assert "knowledge/other-0" in checked and "knowledge/other-1" in checked
        assert "knowledge/cites" in checked
        await erase(db, "event:1")
        assert await statuses(db) == ["forgotten", "resolved", "forgotten"]
        names = [
            r["name"]
            for r in await db.rows("SELECT name FROM memories WHERE name LIKE 'knowledge/%'")
        ]
        assert sorted(names) == ["knowledge/cites", "knowledge/other-0", "knowledge/other-1"]


async def test_restore_counts_as_reading(settings: Settings) -> None:
    (settings.workspace / "schedule").write_text(f"{MARK} расписание")
    async with Database(settings.database, create=True) as db:
        await work(db, settings, "План", tool("read_file", "r", path="schedule"), final())
        await work(
            db,
            settings,
            "Открой прежнее",
            tool("compact_context", "g", action="restore", groups=[1]),
            tool(
                "write_memory",
                "w",
                key="knowledge/seen",
                previous=0,
                body=f"Увидено: {MARK}",
                refs=["event:2"],
            ),
            final(MARK),
        )
        assert await latest(db, "knowledge/seen")
        await erase(db, "event:1")
        assert await statuses(db) == ["forgotten", "resolved"]
        assert not await latest(db, "knowledge/seen")
    assert MARK.encode() not in settings.database.read_bytes()


async def test_overview_of_conversations_then_identity_edit(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, settings.home))
        for number in range(1, 11):
            await say(db, f"Тема {number}", "local", session=number)
        identity = await latest(db, "identity")
        script = await work(
            db,
            settings,
            "Что обсуждали?",
            tool("search_memory", "s", limit=10),
            tool(
                "write_memory",
                "w",
                key="identity",
                previous=identity,
                body="Личность после обзора",
                refs=[],
            ),
            final("Обзор"),
        )
        assert len(script.requests) == 3
        (found,) = [r[0] for r in await db.rows("SELECT result FROM calls WHERE call_id='s'")]
        assert '"event:3"' in found
        shown = await preview(db, "event:3")
        assert f"ВНИМАНИЕ: identity — станет текущей memo:{identity}" in shown
        assert "Что обсуждали?" in shown.split("Реплики, которые останутся")[1]
        await erase(db, "event:3")
        assert await latest(db, "identity") == identity
        assert not await db.rows("SELECT 1 FROM memories WHERE body='Личность после обзора'")
        states = await statuses(db)
        assert states[2] == "forgotten" and states[-1] == "resolved"
        assert states.count("done") == 9


async def test_real_around_window(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        for words in ("Начало", f"Секрет {MARK}", "Конец"):
            await say(db, words, "local", session=1)
        await work(
            db,
            settings,
            "Что было вокруг?",
            tool("read_memory", "r", address="event:1", around=2),
            tool(
                "write_memory",
                "w",
                key="knowledge/around",
                previous=0,
                body=f"Увидено: {MARK}",
                refs=["event:4"],
            ),
            final(MARK),
        )
        (found,) = [r[0] for r in await db.rows("SELECT result FROM calls WHERE call_id='r'")]
        assert MARK in found and '"address":"event:2"' in found
        assert await latest(db, "knowledge/around")
        # Читали вокруг event:1, а забывают соседа: связь есть только в результате окна.
        shown = await preview(db, "event:2")
        assert "Что было вокруг?" in shown.split("Реплики, которые останутся")[1]
        await erase(db, "event:2")
        assert await statuses(db) == ["done", "forgotten", "done", "resolved"]
        assert not await latest(db, "knowledge/around")
        script = await work(db, settings, "Продолжим", final("Продолжаю"))
        assert MARK not in repr(script.requests[0])
    assert MARK.encode() not in settings.database.read_bytes()


async def test_voice_replicas_are_owner_words_not_files(settings: Settings) -> None:
    # Одна реплика с расшифровкой, вторая только с заметкой о голосе.
    said = {2: ("stt", "transcript", "После пятнадцати"), 3: ("native", "note", "Перед обедом")}
    state = settings.database.parent
    voices = {job: prepare(state, "voice.ogg", f"private {job}".encode()) for job in said}
    files = {job: state / "objects" / voice.digest for job, voice in voices.items()}
    backup = settings.database.with_suffix(".old")

    async def check(db: Database) -> None:
        assert (await statuses(db))[:3] == ["forgotten", "resolved", "resolved"]
        ctx = await context(settings, db, "Найди", "local")
        script = await work(db, settings, "Продолжим", final("Продолжаю"))
        request = repr(script.requests[0])
        assert MARK not in request
        for job, (_, column, words) in said.items():
            (row,) = await db.rows(f"SELECT {column} FROM media WHERE job=?", job)
            assert row[0] == words and files[job].exists() and words in request
            assert f"event:{job}" in await SearchMemory(query=words.split()[-1]).execute(ctx)

    async with Database(settings.database, create=True) as db:
        await say(db, f"Секрет {MARK}", "local", session=0)
        for _ in said:
            await work(db, settings, "", tool("read_memory", "r", address="event:1"), final(MARK))
        for job, (mode, column, words) in said.items():
            await db.execute(
                f"""INSERT INTO media(job,kind,file_id,artifact,mode,mime,seconds,{column})
                    VALUES (?,'voice','x',?,?,'audio/ogg',3,?)""",
                job,
                voices[job].model_dump_json(),
                mode,
                words,
            )
    shutil.copyfile(settings.database, backup)
    async with Database(settings.database) as db:
        shown = (await preview(db, "event:1")).split("Реплики, которые останутся")[1]
        assert all(words in shown for _, _, words in said.values())
        await erase(db, "event:1")
    for restored in (False, True):
        if restored:
            shutil.copyfile(backup, settings.database)
        async with Database(settings.database, create=True) as db:
            await check(db)
        assert MARK.encode() not in settings.database.read_bytes()
    # Прямое забывание самой голосовой реплики стирает всё.
    async with Database(settings.database) as db:
        await erase(db, "event:2")
        assert (await statuses(db))[1:3] == ["forgotten", "resolved"]
        assert not await db.rows("SELECT 1 FROM media WHERE job=2")
        assert not files[2].exists() and files[3].exists()
    assert said[2][2].encode() not in settings.database.read_bytes()

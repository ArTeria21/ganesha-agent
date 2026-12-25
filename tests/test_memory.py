import asyncio
import json
import shutil
import sqlite3
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    SystemPromptPart,
    ToolCallPart,
    UserPromptPart,
)
from test_engine import Script, enqueue, final

from ganesha import memory_files
from ganesha.artifacts import prepare
from ganesha.config import Settings
from ganesha.context import BASE, Blocks, blocks, declared
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.inbox import Input, accept
from ganesha.memory import Chronicle, WriteMemory
from ganesha.recall import PROMPTS, ReadMemory, SearchMemory, index, read, text
from ganesha.tools import Context, ToolFailure
from ganesha.turns import history
from ganesha.work import finish

CONSTITUTION = (PROMPTS / "constitution.md").read_text().strip()


def constitutions(request: list[ModelMessage] | bytes) -> int:
    """Число полных копий файла во всём запросе, включая тело HTTP."""
    data = request if isinstance(request, bytes) else ModelMessagesTypeAdapter.dump_json(request)
    return text(json.loads(data)).count(text(CONSTITUTION)[1:-1])


def room_for(tokens: int) -> int:
    """Тесное окно. Место сверх неизменяемого ядра не зависит от длины его редакции."""
    return len(text(BASE)) // 4 + tokens


async def say(
    db: Database, words: str, route: str = "one", *, session: int = 1, answer: str = "Хорошо"
) -> int:
    number = str((await db.rows("SELECT count(*)+1 FROM inbox"))[0][0])
    job = await enqueue(db, number, route, words)
    await db.execute("UPDATE inbox SET session=? WHERE id=?", session, job)
    await db.run(lambda c: finish(c, job, "done", answer))
    return job


async def context(
    settings: Settings, db: Database, words: str = "Запомни", route: str = "one"
) -> Context:
    job = await say(db, words, route)
    data = (await db.rows("SELECT payload FROM inbox WHERE id=?", job))[0][0]
    return Context(settings, db, job, Input.model_validate_json(data))


async def view(db: Database, job: int, **kwargs: Any) -> Blocks:
    return await db.run(lambda c: blocks(c, job, "UTC", **kwargs))


async def remember(ctx: Context, key: str, body: str, refs: list[str], **kwargs: Any) -> int:
    item = WriteMemory(key=key, body=body, refs=refs, previous=kwargs.pop("previous", 0), **kwargs)
    return int(json.loads(await item.execute(ctx))["address"].split(":")[-1])


async def tell(ctx: Context, action: str, **kwargs: Any) -> int:
    info = json.loads(await Chronicle.model_validate({"action": action, **kwargs}).execute(ctx))
    return int(info["address"].split(":")[1])


async def test_clean_start_and_markdown_versions(settings: Settings, tmp_path: Path) -> None:
    home = settings.home
    marker = "Я однажды сменил мнение"
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, home))
        g = await view(db, await say(db, "Привет"))
        assert "Ganesha" in g.a and "первое знакомство" in g.c
        assert not any(
            word in g.system() for word in ("Hermes", "Ouroboros", "AGENTS.md", "Вене", "винил")
        )
        assert len(await db.rows("SELECT * FROM memories")) == 3
        file = home / "memory/identity.md"
        seed = file.read_text()
        assert "Меня зовут Ganesha" in seed
        file.write_text(seed + "\n" + marker)
        await db.run(lambda c: memory_files.import_file(c, home, "identity"))
        await db.run(lambda c: memory_files.export(c, home, "identity"))
        assert marker not in (await db.run(lambda c: read(c, "memo:1", None)))["body"]
        assert marker in (await view(db, 1)).b
        assert (await db.rows("SELECT author FROM current_memory WHERE name='identity'"))[0][
            0
        ] == "owner"
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, home))
        ctx = await context(settings, db)
        assert marker in file.read_text() and marker in (await view(db, ctx.job)).b
        assert "первое знакомство" not in (await view(db, ctx.job)).c
        number = await remember(ctx, "identity", "Я продолжаю", ["event:1"], previous=4)
        assert number == 5
        file.write_text(file.read_text() + "\nОтдельная правка")
        with pytest.raises(RuntimeError, match="изменилась"):
            await db.run(lambda c: memory_files.import_file(c, home, "identity"))
        with pytest.raises(RuntimeError, match="правки"):
            await db.run(lambda c: memory_files.export(c, home, "identity"))
        file.rename(tmp_path / "personal.md")
        await db.run(lambda c: memory_files.export(c, home, "identity"))
        assert (
            "Я продолжаю" in file.read_text()
            and "Отдельная правка" in (tmp_path / "personal.md").read_text()
        )


async def test_roles_topics_and_prompt(settings: Settings, store: Database) -> None:
    first = await say(store, "Только после 15:00")
    second = await say(store, "Подбери площадку", "two")
    again = await say(store, "Другой разговор", session=3)
    main = await view(store, first)
    b = await view(store, second)
    wake = await view(store, first, role="wake")
    new = await view(store, again)
    guide = await view(store, second, development=True)
    assert len({x.a for x in (main, b, wake, new, guide)}) == 1
    assert len({x.b for x in (main, b, wake, new, guide)}) == 1
    assert not b.d and guide.system().index(guide.d) < guide.system().index(guide.b)
    assert "15:00" in b.c and "15:00" in new.c and "площадку" in new.c
    assert guide.system().index(guide.a) < guide.system().index(guide.d)
    helper = declared(["Явный вход"])
    assert "Явный вход" in helper.system() and not helper.b and "15:00" not in helper.system()
    assert "Меня зовут" not in helper.system()
    local, _ = await store.run(lambda c: history(c, again, "test"))
    assert "15:00" not in repr(local) and "Другой разговор" in repr(local)
    script = Script(
        ModelResponse(
            [ToolCallPart("read_memory", {"address": "guide:development"}, "g")],
            finish_reason="tool_call",
        ),
        final(),
    )
    job = await enqueue(store, "more", "one", "Проверим отдельную сборку")
    await Engine(settings, store, script.direct).run(job)
    before, after = (m[0].parts[0] for m in script.requests)
    assert isinstance(before, SystemPromptPart) and isinstance(after, SystemPromptPart)
    assert guide.d and guide.d not in before.content and guide.d in after.content
    assert isinstance(script.requests[1][1].parts[0], UserPromptPart)
    assert "read_memory" in script.schemas


async def test_reference_rule_correction_and_archive(settings: Settings, store: Database) -> None:
    ctx = await context(settings, store, "Только Австрия")
    with pytest.raises(ToolFailure, match="дословная"):
        await remember(ctx, "rule/region", "Только Германия", ["event:1"])
    rule = await remember(ctx, "rule/region", "Только Австрия", ["event:1"])
    assert "Только Австрия" in (await view(store, ctx.job)).b
    ctx = await context(settings, store, "Поправка. Только Чехия")
    newer = await remember(ctx, "rule/region", "Поправка. Только Чехия", ["event:2"], previous=rule)
    g = await view(store, ctx.job)
    assert "Австрия" not in g.b and "Чехия" in g.b
    assert "Австрия" in await ReadMemory(address=f"memo:{rule}").execute(ctx)
    assert "Чехия" in await ReadMemory(address=f"memo:{newer}").execute(ctx)
    with pytest.raises(ToolFailure, match="изменилась"):
        await remember(ctx, "rule/region", "Только Австрия", ["event:1"], previous=rule)
    params = {
        "key": "knowledge/journey",
        "body": "Гипотеза\nДлинная версия",
        "refs": ["event:1"],
        "cue": "При планировании",
        "previous": 0,
        "happened": "2026-01-21",
    }
    note = WriteMemory.model_validate(params)
    result = json.loads(await note.execute(ctx))
    revision = int(result["address"].split(":")[-1])
    c = (await view(store, ctx.job)).c
    assert "При планировании" in c and "Длинная версия" not in c
    assert "Длинная версия" in await ReadMemory(address=result["address"]).execute(ctx)
    await remember(ctx, "knowledge/journey", "", [], previous=revision, archive=True)
    assert "При планировании" not in (await view(store, ctx.job)).c
    assert json.loads(await SearchMemory(query="Гипотеза").execute(ctx))["knowledge"] == []


async def test_fulltext_limit_scope_and_artifacts(settings: Settings, store: Database) -> None:
    first = await say(store, "Шёнбрунн")
    ctx = await context(settings, store, "Пойдём в научно-технический музей у Schönbrunn.")
    await say(store, "Поправка по времени")
    file = prepare(settings.database.parent, "Программа-фестиваля.txt", b"doc")
    await store.execute(
        "INSERT INTO media(job,kind,file_id,artifact) VALUES (?,'document','hidden',?)",
        first,
        file.model_dump_json(),
    )
    await remember(ctx, "project/exhibition", "Инвентаризация ЗАЛА", ["event:1"], local=True)
    other = await context(settings, store, route="two")
    last = await context(settings, store)
    for rebuild in (False, True):
        if rebuild:
            await store.run(lambda c: index(c, rebuild=True))
        for q in ["Шенбрунн", "schonbru", "научно-технич", "Schönbrunn"]:
            result = json.loads(await SearchMemory(query=q).execute(last))
            assert result["history"]
        result = json.loads(
            await SearchMemory(query="научно-технический музей", exact=True).execute(last)
        )
        assert result["history"][0]["neighbors"] == ["event:1", "event:3"]
        # Опечатка в окончании находится только мягкой попыткой и помечается.
        assert json.loads(await SearchMemory(query="шёнбрнн").execute(last))["relaxed"]
        assert not json.loads(await SearchMemory(query="Инвентаризация").execute(other))[
            "knowledge"
        ]
        assert json.loads(await SearchMemory(query="Инвентаризация").execute(last))["knowledge"]
        assert json.loads(await SearchMemory(query="фестиваля").execute(last))["artifacts"]
        assert not json.loads(await SearchMemory(query="фестиваля").execute(other))["artifacts"]
        assert "hidden" not in await ReadMemory(address="media:1").execute(last)
        with pytest.raises(ToolFailure):
            await ReadMemory(address="media:1").execute(other)
        with pytest.raises(ToolFailure):
            await ReadMemory(address="memo:4").execute(other)
        with pytest.raises(ToolFailure):
            await ReadMemory(address="event:99").execute(last)


async def test_pages_parts_decisions_and_account(settings: Settings, store: Database) -> None:
    for label in ["Первый", "Второй", "Третий"]:
        await say(store, label)
    await say(store, "Другой", "two")
    ctx = await context(settings, store)
    with pytest.raises(ToolFailure, match="одному разговору"):
        await tell(ctx, "page", body="Общий", refs=["event:1", "event:4"])
    pages = []
    for i in range(1, 5):
        number = await tell(ctx, "page", body=f"Эпизод{i}", refs=[f"event:{i}"])
        pages.append(f"memo:{number}")
        await tell(ctx, "accept", revision=number)
    duplicate = await tell(ctx, "page", body="Повтор", refs=["event:1"])
    with pytest.raises(ToolFailure, match="уже закрыты"):
        await tell(ctx, "accept", revision=duplicate)
    with pytest.raises(ToolFailure, match="соседние"):
        await tell(ctx, "part", body="Не подряд", refs=[pages[0], pages[2]])
    part = await tell(ctx, "part", body="Два эпизода", refs=pages[:2])
    await tell(ctx, "accept", revision=part)
    story = await tell(ctx, "account", body="Общий вывод", refs=[f"memo:{part}", pages[3]])
    await tell(ctx, "accept", revision=story)
    b = (await view(store, ctx.job)).b
    assert "Два эпизода" in b and "Эпизод1" not in b and "Общий вывод" not in b
    await tell(ctx, "show", revision=story)
    b = (await view(store, ctx.job)).b
    assert "Общий вывод" in b and "Два эпизода" in b and "Эпизод4" in b
    await tell(ctx, "hide", revision=story)
    assert "Общий вывод" not in (await view(store, ctx.job)).b
    await tell(ctx, "show", revision=story)
    await tell(ctx, "withdraw", revision=4)
    assert "Два эпизода" not in (await view(store, ctx.job)).b
    corrected = await tell(ctx, "amend", revision=4, body="Исправленный эпизод")
    await tell(ctx, "accept", revision=corrected)
    b = (await view(store, ctx.job)).b
    assert "Исправленный эпизод" in b and "Общий вывод" not in b
    assert "Эпизод1" in await ReadMemory(address=pages[0]).execute(ctx)
    assert "withdraw" in await ReadMemory(address=pages[0]).execute(ctx)
    assert not json.loads(await SearchMemory(query="Эпизод1", scope="knowledge").execute(ctx))[
        "knowledge"
    ]


async def erase(db: Database, address: str) -> None:
    def confirm(c: sqlite3.Connection, token: str | None = None) -> str:
        return forget(c, db.path, address, token)

    preview = await db.run(confirm)
    with pytest.raises(RuntimeError, match="изменился"):
        await db.run(lambda c: confirm(c, "bad"))
    await db.run(lambda c: confirm(c, preview.split()[-1]))


@pytest.mark.parametrize("mode", ["stt", "native"])
async def test_removal_reaches_derivatives_files_restore_and_index(
    settings: Settings, tmp_path: Path, mode: str
) -> None:
    marker = "Marker124Abc"
    state = settings.database.parent
    voice = prepare(state, "voice.ogg", b"private")
    file = state / "objects" / voice.digest
    async with Database(settings.database, create=True) as db:
        await say(db, marker, answer=marker + " ответ")
        await db.execute(
            """INSERT INTO media(job,kind,file_id,artifact,mode,note,transcript)
                          VALUES(1,'voice',?,?,?,?,?)""",
            marker,
            voice.model_dump_json(),
            mode,
            marker + " заметка" if mode == "native" else None,
            marker + " расшифровка" if mode == "stt" else None,
        )
        ctx = await context(settings, db, "Уточняю. Только после 15:00")
        rev = await remember(ctx, "knowledge/place", marker, ["event:1"])
        await remember(ctx, "knowledge/week", f"Связано с {marker}", [f"memo:{rev}"])
        page = await tell(ctx, "page", body=marker + " эпизод", refs=["event:1"])
        await tell(ctx, "accept", revision=page)
        md = Path(await db.run(lambda c: memory_files.export(c, settings.home, "knowledge/place")))
        job = await enqueue(db, "read", "one", "Покажи место")
        await db.execute("UPDATE inbox SET session=1 WHERE id=?", job)
        request = ModelResponse(
            [ToolCallPart("read_memory", {"address": f"memo:{rev}"}, "old")],
            finish_reason="tool_call",
        )
        await Engine(settings, db, Script(request, final(marker)).direct).run(job)
        assert marker in (await view(db, job)).b
        assert marker in await SearchMemory(query=marker).execute(ctx)
        assert (await asyncio.to_thread(md.exists)) and file.exists()
    backup = tmp_path / "old"
    shutil.copyfile(settings.database, backup)
    async with Database(settings.database) as db:
        await erase(db, "media:1")
        assert not file.exists() and not (await asyncio.to_thread(md.exists))
        # Читавшее задание сохраняет реплику владельца без ответа.
        assert (await db.rows("SELECT status FROM inbox WHERE id=?", job))[0][0] == "resolved"
    for restore in (False, True):
        if restore:
            shutil.copyfile(backup, settings.database)
            prepare(state, "voice.ogg", b"private")
            await asyncio.to_thread(md.write_text, marker)
        async with Database(settings.database, create=True) as db:
            await db.run(lambda c: index(c, rebuild=True))
            assert not file.exists() and not (await asyncio.to_thread(md.exists))
            new = await context(settings, db, "Продолжим")
            assert not any(json.loads(await SearchMemory(query=marker).execute(new)).values())
            with pytest.raises(ToolFailure):
                await ReadMemory(address=f"memo:{rev}").execute(new)
            history_rows, _ = await db.run(partial(history, job=new.job, model="test"))
            assert "15:00" in repr(history_rows)
            assert marker not in repr(history_rows) + (await view(db, new.job)).system()
            assert (await db.rows("PRAGMA integrity_check"))[0][0] == "ok"
            assert not await db.rows("PRAGMA foreign_key_check")
            packet = Input(external_id="1", route="one", actor="owner", text=marker)
            assert await accept(db, "test", [packet]) == [1]
            assert not await db.rows("SELECT id FROM inbox WHERE status='queued'")
        assert marker.encode() not in settings.database.read_bytes()
    receipt = settings.database.with_suffix(".erasures") / "1.json"
    assert marker not in receipt.read_text()
    receipt.rename(tmp_path / "receipt")
    with pytest.raises(RuntimeError, match="журнал"):
        async with Database(settings.database):
            pytest.fail("База открылась без журнала удалений")


async def test_forget_identity_and_shared_blob(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, settings.home))
        await erase(db, "memo:1")
        shared = prepare(db.path.parent, "test.txt", b"doc")
        for words in ("Первая", "Вторая"):
            job = await say(db, words)
            await db.execute(
                "INSERT INTO media(job,kind,file_id,artifact) VALUES (?,'document','X',?)",
                job,
                shared.model_dump_json(),
            )
        await erase(db, "event:1")
        assert shared.load(db.path.parent) == b"doc"
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, settings.home))
        assert not (settings.home / "memory/identity.md").exists()
        assert "Меня зовут" not in (await view(db, 2)).b
        await erase(db, "event:2")
        assert not (db.path.parent / "objects" / shared.digest).exists()


async def test_write_and_result_are_atomic(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha import engine
    from ganesha.work import recover

    async with Database(settings.database, create=True) as db:
        job = await enqueue(db)
        args = {"key": "scratchpad", "previous": 3, "body": "Проверить цену", "refs": ["event:1"]}
        response = ModelResponse(
            [ToolCallPart("write_memory", args, "m")], finish_reason="tool_call"
        )

        def broken(*args: object, **kwargs: object) -> None:
            raise sqlite3.OperationalError("interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(engine, "complete", broken)
            with pytest.raises(sqlite3.OperationalError):
                await Engine(settings, db, Script(response).direct).run(job)
        assert not await db.rows("SELECT 1 FROM memories WHERE id>3")
        assert (await db.rows("SELECT state FROM calls"))[0][0] == "pending"
    async with Database(settings.database) as db:
        await db.run(recover)
        script = Script(final())
        await Engine(settings, db, script.direct).run(job)
        assert len(await db.rows("SELECT id FROM memories WHERE previous=3")) == 1
        assert "memo:4" in repr(script.requests[0])
        assert (await db.rows("SELECT status FROM inbox"))[0][0] == "done"


async def test_removing_last_revision_keeps_prior_jobs(settings: Settings, store: Database) -> None:
    for i, words in enumerate(("Афиша", "Рецепт", "Личный вопрос"), 1):
        job = await enqueue(store, str(i), f"t{i}", words)
        args = {"key": "scratchpad", "previous": i + 2, "body": words, "refs": [f"event:{i}"]}
        call = ModelResponse([ToolCallPart("write_memory", args, "m")], finish_reason="tool_call")
        await Engine(settings, store, Script(call, final()).direct).run(job)
    preview = await store.run(lambda c: forget(c, store.path, "event:3", None))
    assert "scratchpad" in preview and "Личный вопрос" in preview and "Афиша" not in preview
    await erase(store, "event:3")
    assert [r[0] for r in await store.rows("SELECT status FROM inbox ORDER BY id")] == [
        "done",
        "done",
        "forgotten",
    ]
    assert [
        r[0]
        for r in await store.rows("SELECT body FROM memories WHERE name='scratchpad' ORDER BY id")
    ] == ["", "Афиша", "Рецепт"]


@pytest.mark.parametrize("kind", ["reply_to", "reply_media", "write_memory"])
async def test_removal_follows_reply_and_rejected_references(
    settings: Settings, store: Database, kind: str
) -> None:
    await say(store, "Оригинал")
    marker = "НенужныйПеревод"
    if kind == "write_memory":
        job = await enqueue(store, "rejected")
        args = {"key": "rule/invalid", "previous": 0, "body": marker, "refs": ["event:1"]}
        response = ModelResponse(
            [ToolCallPart(kind, json.dumps(args), "r")], finish_reason="tool_call"
        )
        await Engine(settings, store, Script(response, final()).direct).run(job)
        assert not await store.rows("SELECT 1 FROM calls WHERE state='done'")
    else:
        msg = Input(external_id="r", text="Переведи", route="one", actor="owner").model_copy(
            update={kind: 1}
        )
        (job,) = await accept(store, "test", [msg])
        await store.run(lambda c: finish(c, job, "done", marker))
    await erase(store, "event:1")
    assert not await store.rows("SELECT 1 FROM inbox WHERE status!='forgotten'")
    assert not await store.rows("SELECT 1 FROM turns WHERE length(response)>0")
    assert not await store.rows("SELECT 1 FROM history_fts WHERE history_fts MATCH ?", marker)


async def test_older_backup_blocks_deleted_telegram_update(
    settings: Settings, tmp_path: Path
) -> None:
    from test_telegram import bind, packet, update

    async with Database(settings.database, create=True) as db:
        await bind(db)
    backup = tmp_path / "empty.db"
    shutil.copyfile(settings.database, backup)
    incoming = update(2, "ТемаУдаления", date=1700000000)
    async with Database(settings.database) as db:
        await packet(db, incoming)
        await db.run(lambda c: finish(c, 1, "done", "ok"))
        await erase(db, "event:1")
    shutil.copyfile(backup, settings.database)
    async with Database(settings.database) as db:
        await packet(db, incoming)
        assert [r[0] for r in await db.rows("SELECT status FROM inbox")] == ["forgotten"]
        await db.run(lambda c: index(c, rebuild=True))
        assert not await db.rows("SELECT 1 FROM history_fts")
        await packet(db, update(3, "Новый вопрос", date=1700000001))
        data = await db.run(lambda c: read(c, "event:2", None))
        assert data["time"] == 1700000001 and data["received"] > data["time"]


async def test_delete_requires_unchanged_markdown(settings: Settings, store: Database) -> None:
    await store.run(lambda c: memory_files.start_files(c, settings.home))
    preview = await store.run(lambda c: forget(c, store.path, "memo:1", None))
    file = settings.home / "memory/identity.md"
    file.write_text(file.read_text() + "\nНовая правка")
    with pytest.raises(RuntimeError, match="изменился"):
        await store.run(lambda c: forget(c, store.path, "memo:1", preview.split()[-1]))
    assert "Новая правка" in file.read_text()


async def test_forget_preserves_delivery_receipts(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    from test_telegram import ADDRESS, bind, update

    from ganesha.cli import run

    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "Фото"))
        await db.run(lambda c: finish(c, 1, "done", "Готово"))
        await db.execute("DELETE FROM outbox")
        for i, state in enumerate(("sent", "verified", "unknown", "pending")):
            await db.execute(
                """INSERT INTO outbox(job,part,route,body,state,message_id,kind)
            VALUES(1,?,?,?,?,?,'document')""",
                i,
                ADDRESS.route(None),
                prepare(db.path.parent, "тест", b"test").model_dump_json(),
                state,
                "5" if not i else None,
            )
        await erase(db, "event:1")
        assert [row[0] for row in await db.rows("SELECT state FROM outbox ORDER BY part")] == [
            "sent",
            "verified",
            "unknown",
            "cancelled",
        ]
    await run(Namespace(command="inspect", job=1), settings)
    display = capsys.readouterr().out
    assert "удал" in display and "verified" in display and "unknown" in display


@pytest.mark.parametrize("amend", [False, True])
async def test_withdrawal_does_not_revive_overlapping_parts(
    settings: Settings, store: Database, amend: bool
) -> None:
    for word in "АБВ":
        await say(store, word)
    ctx = await context(settings, store)
    pages = []
    for i in range(1, 4):
        page = await tell(ctx, "page", body=str(i), refs=[f"event:{i}"])
        await tell(ctx, "accept", revision=page)
        pages.append(f"memo:{page}")
    part = await tell(ctx, "part", body="РазделАБ", refs=pages[:2])
    await tell(ctx, "accept", revision=part)
    fix = await context(settings, store)
    if amend:
        await tell(fix, "amend", revision=4, body="Правка")
    else:
        await tell(fix, "withdraw", revision=4)
    ctx = await context(settings, store)
    other = await tell(ctx, "part", body="РазделБВ", refs=pages[1:])
    await tell(ctx, "accept", revision=other)
    if amend:
        await erase(store, f"event:{fix.job}")
    else:
        await tell(ctx, "accept", revision=4)
    result = (await view(store, ctx.job)).b
    assert "РазделБВ" in result and "РазделАБ" not in result
    with pytest.raises(ToolFailure, match="уже закрыты"):
        await tell(ctx, "accept", revision=part)


async def test_peer_cannot_change_private_memory(settings: Settings, store: Database) -> None:
    await say(store, "Событие")
    ctx = await context(settings, store)
    page = await tell(ctx, "page", body="Запись", refs=["event:1"])
    msg = Input(external_id="outsider", route="peer", actor="peer", text="Запрос")
    (job,) = await accept(store, "test", [msg])
    peer = Context(settings, store, job, msg)
    with pytest.raises(ToolFailure, match="роли"):
        await remember(peer, "identity", "Чужой текст", [], previous=1)
    with pytest.raises(ToolFailure, match="роли"):
        await tell(peer, "withdraw", revision=page)


async def test_old_backup_never_reuses_deleted_address(settings: Settings, tmp_path: Path) -> None:
    async with Database(settings.database, create=True):
        pass
    from ganesha import sources

    def capture(db: sqlite3.Connection, job: int) -> int:
        number = db.execute(
            "INSERT INTO web(job,operation,fingerprint,sent_keys) VALUES (?,'read','id','[]')",
            (job,),
        ).lastrowid
        assert number
        visit = sources.Visit(number, 1, None, None, {}, ["key"], {}, [])
        return int(
            sources.finish(db, visit, "read", [{"title": "Страница"}], {})["items"][0]["source"]
        )

    backup = tmp_path / "before.db"
    shutil.copyfile(settings.database, backup)
    async with Database(settings.database) as db:
        ctx = await context(settings, db)
        old = await remember(ctx, "world", "Старая заметка", [], previous=2)
        page = await db.run(lambda c: capture(c, ctx.job))
        await erase(db, f"event:{ctx.job}")
    shutil.copyfile(backup, settings.database)
    async with Database(settings.database) as db:
        ctx = await context(settings, db)
        new = await remember(ctx, "world", "Новая заметка", [], previous=2)
        assert new > old
        assert await db.run(lambda c: capture(c, ctx.job)) > page
        with pytest.raises(ToolFailure):
            await ReadMemory(address=f"memo:{old}").execute(ctx)


async def test_preview_identifies_recordings_and_manual_changes(
    settings: Settings, store: Database
) -> None:
    for i, (note, transcript) in enumerate([("Прогулка", None), (None, "Лекция")], 1):
        await say(store, "")
        await store.execute(
            "UPDATE inbox SET task=1,payload=json_set(payload,'$.sent_at',1700000000) WHERE id=?", i
        )
        await store.execute(
            "INSERT INTO media(job,kind,file_id,note,transcript) VALUES(?,'voice','private',?,?)",
            i,
            note,
            transcript,
        )
    preview = await store.run(lambda c: forget(c, store.path, "event:1", None))
    assert "Прогулка" in preview and "Лекция" in preview and "2023-11-14" in preview
    assert "private" not in preview
    file = Path(await store.run(lambda c: memory_files.export(c, settings.home, "world")))
    await asyncio.to_thread(
        file.write_text, await asyncio.to_thread(file.read_text) + "Первая строка\nВторая строка"
    )
    await store.run(lambda c: memory_files.import_file(c, settings.home, "world"))
    preview = await store.run(lambda c: forget(c, store.path, "memo:4", None))
    assert "Первая строка" in preview and "Вторая строка" not in preview

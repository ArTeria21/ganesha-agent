import asyncio
import sqlite3
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from test_engine import Script, final
from test_memory import context, erase, remember, tell
from test_telegram import Wire, bind, running, update, wait_db

from ganesha import memory_files
from ganesha.cli import local_chat
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.files import atomic_write
from ganesha.memory import WriteMemory


async def test_service_catches_up_then_publishes_new_revisions(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    await store.run(lambda db: memory_files.start_files(db, settings.home))
    copies: asyncio.Queue[Path] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def publish(path: Path, data: bytes, *, previous: str | None = None) -> None:
        atomic_write(path, data, previous=previous)
        loop.call_soon_threadsafe(copies.put_nowait, path)

    monkeypatch.setattr(memory_files, "atomic_write", publish)
    ctx = await context(settings, store)
    rev = await remember(ctx, "knowledge/garden", "После дождя", ["event:1"])
    folder = settings.home / "memory"
    await bind(store)
    wire = Wire()
    args = {"key": "scratchpad", "previous": 3, "body": "Проверить семена", "refs": []}
    call = ModelResponse([ToolCallPart("write_memory", args, "m")], finish_reason="tool_call")
    engine = Engine(settings, store, Script(call, final()).direct)
    async with running(engine, wire):
        garden = await copies.get()
        assert garden == folder / "knowledge-garden.md"
        assert garden.read_bytes() == memory_files.encoded(rev, "После дождя")
        wire.input.put_nowait([update(2, "Запомни")])
        await wait_db(store, "SELECT 1 FROM calls WHERE name='write_memory' AND state='done'")
        pad = await copies.get()
        assert pad == folder / "scratchpad.md"
        assert pad.read_bytes() == memory_files.encoded(rev + 1, "Проверить семена")


async def test_owner_edits_survive_and_do_not_block_other_files(
    settings: Settings, store: Database, capsys: pytest.CaptureFixture[str]
) -> None:
    await store.run(lambda db: memory_files.start_files(db, settings.home))
    folder = settings.home / "memory"
    world = folder / "world.md"
    draft = world.read_bytes() + "Моя правка".encode()
    world.write_bytes(draft)
    ctx = await context(settings, store)
    conflict = await remember(ctx, "world", "Уже другая редакция", [], previous=2)
    revision = await remember(ctx, "project/test", "Наблюдение", ["event:1"])
    await tell(ctx, "page", body="Хроника", refs=["event:1"])
    await local_chat(store, settings, None)
    assert f"memo:{conflict}" in capsys.readouterr().err
    assert world.read_bytes() == draft
    project = folder / "project-test.md"
    assert project.read_bytes() == memory_files.encoded(revision, "Наблюдение")
    assert len(list(folder.glob("*.md"))) == 4
    archived = await remember(ctx, "project/test", "", [], previous=revision, archive=True)
    changed = store.changed
    assert await memory_files.refresh(store, settings.home, revision) == archived
    assert not changed.is_set() and not capsys.readouterr().err
    assert project.read_bytes() == memory_files.encoded(archived, "")
    assert world.read_bytes() == draft


async def test_only_committed_copies_retry_on_restart_and_respect_forget(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = settings.home
    path = home / "memory/world.md"
    async with Database(settings.database, create=True) as db:
        await db.run(lambda c: memory_files.start_files(c, home))
        ctx = await context(settings, db)

        def rollback(c: sqlite3.Connection) -> None:
            WriteMemory(key="world", previous=2, body="Не сохранилось", refs=[]).apply(c, ctx)
            raise RuntimeError("откат")

        with pytest.raises(RuntimeError, match="откат"):
            await db.run(rollback)
        assert await memory_files.refresh(db, home) == 3
        assert path.read_bytes() == memory_files.encoded(2, "")
        rev = await remember(ctx, "world", "Новая запись", [], previous=2)

        def fail(*args: object, **kwargs: object) -> None:
            raise OSError("подробности ошибки")

        with monkeypatch.context() as patch:
            patch.setattr(memory_files, "atomic_write", fail)
            await memory_files.refresh(db, home)
        err = capsys.readouterr().err
        assert f"memo:{rev}" in err and "подробности" not in err and err.count("memo:") == 1
        assert path.read_bytes() == memory_files.encoded(2, "")
    async with Database(settings.database) as db:
        await memory_files.refresh(db, home)
        assert path.read_bytes() == memory_files.encoded(rev, "Новая запись")
        await erase(db, f"memo:{rev}")
        await erase(db, "memo:1")
        await memory_files.refresh(db, home)
        assert path.read_bytes() == memory_files.encoded(2, "")
        assert not (home / "memory/identity.md").exists()

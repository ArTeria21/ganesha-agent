import asyncio
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from ganesha.cli import main
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.inbox import Input, accept, position
from ganesha.schema import VERSION


def message(number: int, text: str = "Привет") -> Input:
    return Input(external_id=str(number), route="topic1", actor="owner", text=text)


async def test_packet_order_replay_and_offsets(tmp_path: Path) -> None:
    path = tmp_path / "test.sqlite3"
    async with Database(path, create=True) as db:
        ids = await accept(db, "one", [message(8), message(5), message(8)], offset=9)
        assert ids[0] == ids[2] < ids[1]
        assert await position(db, "one") == 9
        assert await position(db, "other") is None
    async with Database(path) as db:
        assert await accept(db, "one", [message(5, "Подмена")], offset=6) == [ids[1]]
        await accept(db, "other", [message(8)])
        assert await position(db, "one") == 9
        rows = await db.run(lambda c: c.execute("SELECT * FROM inbox ORDER BY id").fetchall())
        assert [(r["source"], r["external_id"]) for r in rows] == [
            ("one", "8"),
            ("one", "5"),
            ("other", "8"),
        ]
        assert all(r["status"] == "queued" and r["route"] == "topic1" for r in rows)
        assert Input.model_validate_json(rows[1]["payload"]) == message(5)


async def test_full_disk_rollback_and_retry(tmp_path: Path) -> None:
    packet = [message(1), message(2, "а" * 100_000)]
    async with Database(tmp_path / "db", create=True) as db:
        await accept(db, "bot", [], offset=1)
        await db.run(lambda c: c.execute("PRAGMA max_page_count=1").fetchone())
        with pytest.raises(sqlite3.OperationalError) as exc:
            await accept(db, "bot", packet, offset=3)
        assert exc.value.sqlite_errorcode == sqlite3.SQLITE_FULL
        assert await position(db, "bot") == 1
        assert not await db.run(lambda c: c.execute("SELECT id FROM inbox").fetchall())
        await db.run(lambda c: c.execute("PRAGMA max_page_count=1000").fetchone())
        assert len(await accept(db, "bot", packet, offset=3)) == 2
        assert await position(db, "bot") == 3


async def test_single_owner_and_thread(tmp_path: Path) -> None:
    path = tmp_path / "db"
    async with Database(path, create=True) as db:
        with pytest.raises(BlockingIOError):
            async with Database(path):
                pytest.fail("Второе соединение не должно открыться")
        threads = await asyncio.gather(*(db.run(lambda c: threading.get_ident()) for _ in range(5)))
        assert len(set(threads)) == 1 and threads[0] != threading.get_ident()
        assert await db.run(lambda c: c.execute("PRAGMA foreign_keys").fetchone()[0]) == 1
    async with Database(path):
        pass


@pytest.mark.parametrize(
    "sql", ["CREATE TABLE outside(name)", f"PRAGMA user_version={VERSION + 1}"]
)
async def test_refuse_unknown_database(tmp_path: Path, sql: str) -> None:
    path = tmp_path / "db"
    with closing(sqlite3.connect(path)) as other:
        other.execute(sql)
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="версия"):
        async with Database(path, create=True):
            pytest.fail()
    assert before == path.read_bytes()


def test_private_home_and_offline_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "новый дом"
    monkeypatch.setenv("GANESHA_HOME", str(root))
    monkeypatch.setenv("GANESHA_TIMEZONE", "UTC")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=pretend-key")
    monkeypatch.setattr("sys.argv", ["ganesha", "status"])
    with pytest.raises(SystemExit):
        main()
    assert "ganesha init" in capsys.readouterr().err
    assert not root.exists()
    for command in ("init", "init", "status"):
        monkeypatch.setattr("sys.argv", ["ganesha", command])
        main()
        out, err = capsys.readouterr()
        assert "FTS5 OK" in out and "pretend-key" not in out + err
    assert (root / "workspace").stat().st_mode & 0o077 == 0
    assert Settings().database.exists()
    root.chmod(0o755)
    with pytest.raises(PermissionError):
        Settings().prepare()


@pytest.mark.parametrize("home", ["../tmp", "/", "/tmp/../home"])
def test_invalid_settings(home: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValidationError):
        Settings(home=Path(home), timezone="UTC")
    with pytest.raises(ValidationError):
        Settings(home=tmp_path, timezone="Europe/Unknown")


async def test_cancel_during_packet_and_reuse_list(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()

    def delayed(statement: str) -> None:
        if statement.startswith("INSERT INTO inbox"):
            entered.set()
            release.wait(5)

    path = tmp_path / "db"
    packet = [message(51), message(52)]
    async with Database(path, create=True) as db:
        await db.run(lambda c: c.set_trace_callback(delayed))
        work = asyncio.create_task(accept(db, "bot", packet, offset=53))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            work.cancel()
            with pytest.raises(asyncio.CancelledError):
                await work
            packet.clear()
        finally:
            release.set()
    async with Database(path) as db:
        assert await position(db, "bot") == 53
        assert await db.run(lambda c: c.execute("SELECT count(*) FROM inbox").fetchone()[0]) == 2


@pytest.mark.parametrize("sql", ["DROP TABLE offsets", "ALTER TABLE inbox DROP COLUMN payload"])
async def test_broken_schema(tmp_path: Path, sql: str) -> None:
    path = tmp_path / "db"
    async with Database(path, create=True) as db:
        await db.execute("DROP INDEX owner_contact")
        await db.run(lambda c: c.execute(sql).fetchall())
    with pytest.raises((RuntimeError, sqlite3.Error)):
        async with Database(path):
            pytest.fail()


@pytest.mark.parametrize("target", ["workspace", "state", "state/ganesha.sqlite3"])
def test_read_only_storage(
    target: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    monkeypatch.setenv("GANESHA_HOME", str(root))
    monkeypatch.setenv("GANESHA_TIMEZONE", "UTC")
    monkeypatch.setattr("sys.argv", ["ganesha", "init"])
    main()
    path = root / target
    mode = path.stat().st_mode
    path.chmod(mode & ~0o200)
    try:
        for command in ["init", "status"]:
            monkeypatch.setattr("sys.argv", ["ganesha", command])
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 1
            assert capsys.readouterr().err
            assert path.stat().st_mode & 0o200 == 0
    finally:
        path.chmod(mode)


async def test_migrate_old_inbox_without_losing_offset(tmp_path: Path) -> None:
    from ganesha.db import APP_ID
    from ganesha.schema import MIGRATIONS

    path = tmp_path / "v1"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(MIGRATIONS[0] + f"PRAGMA application_id={APP_ID};PRAGMA user_version=1;")
        db.execute("INSERT INTO offsets VALUES ('bot',52)")
        db.execute(
            "INSERT INTO inbox(source, external_id, route, actor, payload) VALUES ('bot','51','topic1','owner',?)",
            (message(51).model_dump_json(),),
        )
        db.commit()
    with pytest.raises(RuntimeError, match="ganesha init"):
        async with Database(path):
            pytest.fail()
    async with Database(path, create=True) as store:
        assert await position(store, "bot") == 52
        assert await accept(store, "bot", [message(51)]) == [1]
        assert len(await store.rows("SELECT * FROM inbox WHERE status='queued'")) == 1


async def test_migrate_deliveries_with_ack_and_delay(tmp_path: Path) -> None:
    from ganesha.db import APP_ID
    from ganesha.schema import MIGRATIONS

    path = tmp_path / "v3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            "".join(MIGRATIONS[:3]) + f"PRAGMA application_id={APP_ID};PRAGMA user_version=3;"
        )
        db.execute("INSERT INTO offsets VALUES ('bot',52)")
        db.execute(
            "INSERT INTO inbox(source, external_id, route, actor, payload,status) VALUES ('bot','51','topic1','owner',?,'done')",
            (message(51).model_dump_json(),),
        )
        db.executemany(
            "INSERT INTO outbox(job,part,route,body,state,message_id,retry_at) VALUES (1,?,'topic1',?,?,?,?)",
            [(0, "первый", "sent", "24", 0), (1, "второй", "pending", None, 20.5)],
        )
        db.commit()
    async with Database(path, create=True) as db:
        assert await position(db, "bot") == 52
        assert [
            tuple(r)
            for r in await db.rows(
                "SELECT state,message_id,retry_at,file_id FROM outbox ORDER BY part"
            )
        ] == [("sent", "24", 0, None), ("pending", None, 20.5, None)]


async def test_darwin_v3_effect_remains_blocked_after_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os
    import sys
    import unicodedata
    from hashlib import sha256

    from ganesha.db import APP_ID
    from ganesha.engine import begin
    from ganesha.schema import MIGRATIONS
    from ganesha.tools import Shell, WriteFile

    settings = Settings(home=tmp_path / "home")
    settings.prepare()
    project = settings.workspace / "Project"
    project.mkdir()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "pathconf", lambda path, key: 1)

    def v3_key(name: str, path: Path, text: str) -> str:
        key = unicodedata.normalize("NFC", str(path.resolve())).casefold()
        return sha256(json.dumps([name, key, text]).encode()).hexdigest()

    tool = Shell(command="printf x >> count", cwd="Project")
    before = v3_key("shell", project, tool.command)
    with closing(sqlite3.connect(settings.database)) as db:
        settings.database.chmod(0o600)
        db.executescript(
            "".join(MIGRATIONS[:3]) + f"PRAGMA application_id={APP_ID};PRAGMA user_version=3;"
        )
        for number, status in [(1, "uncertain"), (2, "running")]:
            db.execute(
                "INSERT INTO inbox(source, external_id, route, actor,payload,status) VALUES ('bot',?,'topic1','owner',?,?)",
                (str(number), message(number).model_dump_json(), status),
            )
            db.execute(
                "INSERT INTO turns(job,model,response,digest) VALUES (?,'test',X'00','test')",
                (number,),
            )
            db.execute(
                "INSERT INTO calls(turn,ordinal,call_id,name,effect,state,action) VALUES (?,0,?,'shell','write',?,?)",
                (
                    number,
                    str(number),
                    "unknown" if number == 1 else "pending",
                    before if number == 1 else None,
                ),
            )
        db.commit()
    async with Database(settings.database, create=True) as store:
        key = tool.action_key(settings)
        assert not await store.run(lambda c: begin(c, 2, 2, 0, key))
        assert (
            "сверьте задание 1" in (await store.rows("SELECT answer FROM inbox WHERE id=2"))[0][0]
        )
    write = WriteFile(path="Project/Note", text="text")
    assert write.action_key(settings) == v3_key("write_file", project / "Note", write.text)

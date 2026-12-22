"""Вход владельца, копия, переключение и защита от повтора. Вместо systemd управляем PID сами."""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import closing, suppress
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest
from aiogram.types import BufferedInputFile
from pydantic import SecretStr
from test_delivery import Documents
from test_engine import Script, final
from test_evolution import PATH
from test_evolution import base as base_fixture
from test_memory import erase, say
from test_telegram import ADDRESS, bind, update, wait_db

from ganesha import (
    artifacts,
    coding,
    delivery,
    launcher,
    memory_files,
    releases,
    rollout,
    service,
    snapshots,
    telegram_update,
)
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.files import atomic_write
from ganesha.inbox import Input
from ganesha.releases import Build, Invalid
from ganesha.schema import VERSION
from ganesha.telegram import Text, save_packet
from ganesha.tools import project_path

base = base_fixture
CHECKS = {"ruff": "passed", "mypy": "passed", "pytest": 2, "ci": 7}
RELEASE = {"source": releases.REMOTE, "checks": CHECKS}


def initialize(home: Path, build: Build) -> None:
    (home / "backups").mkdir(mode=0o700)
    (home / "manager").mkdir(mode=0o700)
    (home / "manager/gate.pyz").write_bytes(launcher.package())
    rollout.Journal(build.key).write(home)


class Units(rollout.Systemd):
    def __init__(self, home: Path, *errors: str):
        super().__init__(home)
        self.home = home
        self.actions: list[str] = []
        self.errors = iter(errors)
        self.active = 100

    def pid(self) -> int:
        return self.active

    def answered(self, key: str) -> None:
        data = {"pid": self.active, "build": key, "telegram": True}
        rollout.save(self.home / "manager/running.json", releases.encode(data))

    def run(self, *args: str, check: bool = True, timeout: int = 90) -> str:
        assert args[1] == self.app
        self.actions.append(args[0])
        if args[0] == "stop":
            self.active = 0
        if args[0] == "start" and not self.active:
            self.active = 101 + len(self.actions)
            entry = rollout.read(self.home)
            failure = next(self.errors, "")
            if failure == "dead":
                self.active = 0
            elif failure == "stop":
                (self.home / "manager/STOP").touch()
            elif failure == "interrupted":
                raise KeyboardInterrupt
            else:
                b = releases.current(self.home / "releases")
                if entry.stage in ("testing", "returning"):
                    reply = self.home / "manager" / (entry.last["nonce"] + ".ready")
                    pid = self.pid() + int(failure == "pid")
                    atomic_write(reply, rollout.challenge(entry, b, pid))
                self.answered(b.key)
        return ""


@pytest.fixture
async def candidate(settings: Settings, base: Build) -> Build:
    async with Database(settings.database, create=True) as db:
        await say(db, "Событие, которое сохраняется")
    initialize(settings.home, base)
    releases.git(settings.releases, "update-ref", releases.MAIN, base.revision)
    target = replace(base, parent=base.key, evidence=RELEASE)
    releases.materialize(target.folder(settings.releases), base.verify(settings.releases))
    atomic_write(settings.releases / "manifests" / target.key, releases.encode(asdict(target)))
    return target


def test_success_then_restart(settings: Settings, base: Build, candidate: Build) -> None:
    home = settings.home
    units = Units(home)
    rollout.decide(home, base.key, candidate.key, 7, True)
    rollout.apply(home, units)
    result = rollout.read(home)
    assert result.stable == candidate.key and result.stage == "live"
    assert releases.current(settings.releases) == candidate
    assert units.actions == ["stop", "start"]
    archive = home / "backups" / result.last["id"]
    assert snapshots.verify(archive, VERSION)["counts"]["inbox"] == 1
    rollout.decide(home, base.key, candidate.key, 8, True)
    rollout.apply(home, units)
    assert units.actions.count("stop") == 1
    assert rollout.read(home).last["job"] == "7"


@pytest.mark.parametrize("defect", ["decline", "tamper", "schema", "space", "manifest"])
def test_before_pause(
    settings: Settings, base: Build, candidate: Build, defect: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = settings.home
    units = Units(home)
    rollout.decide(home, base.key, candidate.key, 7, defect != "decline")
    if defect == "decline":
        rollout.decide(home, base.key, candidate.key, 8, True)
    elif defect == "tamper":
        (candidate.folder(settings.releases) / PATH).write_text("different")
    elif defect == "manifest":
        (settings.releases / "manifests" / candidate.key).write_text("{}")
    elif defect == "schema":
        with closing(sqlite3.connect(settings.database)) as db:
            db.execute("PRAGMA user_version=1")
    else:
        monkeypatch.setattr(snapshots, "capacity", Mock(side_effect=Invalid("место")))
    rollout.apply(home, units)
    assert "stop" not in units.actions
    assert releases.current(settings.releases) == base
    assert rollout.read(home).stage == ("rejected" if defect == "decline" else "failed")


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("experiment", "ganesha update"),
        ("branch", "ganesha update"),
        ("unchecked", "Нет результатов"),
        ("pytest", "Нет результатов"),
        ("ci", "Нет результатов"),
        ("tree", "не совпадает со своим коммитом"),
        ("gate", "Программа переключения"),
    ],
)
def test_only_checked_main_is_released(
    settings: Settings, base: Build, candidate: Build, defect: str, message: str
) -> None:
    """Решение могла записать прежняя версия. Переключатель проверяет сборку сам, до остановки."""
    home, root = settings.home, settings.releases
    files = base.verify(root)
    if defect == "experiment":
        target = replace(candidate, evidence={"plan": {}, "checks": {"passed": 2}})
    elif defect == "unchecked":
        target = replace(candidate, evidence={"source": releases.REMOTE})
    elif defect in CHECKS:
        target = replace(candidate, evidence=RELEASE | {"checks": CHECKS | {defect: 0}})
    elif defect == "tree":
        files |= {PATH: b"other = 1\n"}
        target = replace(candidate, files=releases.content(files))
    elif defect == "gate":
        target = candidate
        with zipfile.ZipFile(home / "manager/gate.pyz", "w") as archive:
            archive.writestr("ganesha/rollout.py", "old = True\n")
    else:
        tree = base.revision + "^{tree}"
        commit = releases.git(root, "commit-tree", tree, "-p", base.revision, data=b"local")
        target = replace(candidate, revision=commit.decode().strip())
    if target != candidate:
        releases.materialize(target.folder(root), files)
        atomic_write(root / "manifests" / target.key, releases.encode(asdict(target)))
    with pytest.raises(Invalid, match=message):
        rollout.decide(home, base.key, target.key, 7, True)
    state = rollout.read(home)
    assert not state.entries
    state.latest = target.key
    state.entries[target.key] = {"id": "old", "base": base.key, "job": "7"}
    state.write(home, "queued")
    units = Units(home)
    rollout.apply(home, units)
    assert "stop" not in units.actions and releases.current(root) == base
    state = rollout.read(home)
    assert state.stage == "failed" and message in state.last["reason"]


@pytest.mark.parametrize("defect", ["dead", "pid", "interrupted", "stop", "both", "return"])
def test_failed_start(settings: Settings, base: Build, candidate: Build, defect: str) -> None:
    home = settings.home
    rollout.decide(home, base.key, candidate.key, 10, True)
    units = Units(
        home, *{"both": ["dead", "dead"], "return": ["dead", "interrupted"]}.get(defect, [defect])
    )
    if defect in ("interrupted", "return"):
        with pytest.raises(KeyboardInterrupt):
            rollout.apply(home, units)
        with closing(sqlite3.connect(settings.database)) as db:
            db.execute("INSERT INTO offsets VALUES('new',4)")
            db.commit()
        with suppress(Invalid):
            rollout.apply(home, units)
        with closing(snapshots.connect(home)) as db:
            assert db.execute("SELECT position FROM offsets").fetchone() == (4,)
    else:
        rollout.apply(home, units)
    if defect in ("both", "return", "stop"):
        assert not units.active and rollout.read(home).stage == "manual"
        before = units.actions.count("start")
        with pytest.raises(Invalid):
            rollout.apply(home, units)
        assert before == units.actions.count("start")
    else:
        assert rollout.read(home).stage == "returned"
        assert releases.current(settings.releases) == base and units.active
        assert units.actions == ["stop", "start", "stop", "reset-failed", "start"]


async def test_local_readiness(settings: Settings, store: Database, base: Build) -> None:
    await bind(store)
    initialize(settings.home, base)
    settings.telegram_bot_token = SecretStr("321:TEST_ONLY")
    await service.local_probe(store, settings)
    assert not await store.rows("SELECT * FROM inbox")
    assert not await store.rows("SELECT * FROM outbox")
    settings.telegram_bot_token = SecretStr("111:TEST_ONLY")
    with pytest.raises(ValueError):
        await service.local_probe(store, settings)


async def old_report(settings: Settings, store: Database, base: Build) -> str:
    """Отчёт об опыте, который прежняя версия оставила в беседе."""
    settings.evolution = True
    await bind(store, update(2, "В дате пропал ноль", 7))
    (job,) = (await store.rows("SELECT id FROM inbox WHERE actor='owner'"))[0]
    await Engine(settings, store, Script(final()).direct, ()).run(job)
    build = replace(base, parent=base.key, evidence={"plan": {}, "checks": {"passed": 2}})
    releases.materialize(build.folder(settings.releases), base.verify(settings.releases))
    atomic_write(settings.releases / "manifests" / build.key, releases.encode(asdict(build)))

    def write(db: sqlite3.Connection) -> None:
        db.execute(
            """INSERT INTO coding(job,runner,folder,identity,instruction,seconds,state,candidate,experiment)
               VALUES(?,'codex','lab','evolution','',1,'done',?,?)""",
            (job, build.key, json.dumps({"base": base.key, "plan": {}})),
        )
        coding.notice(db, job, "result", "Готова отдельная сборка " + build.key)
        db.execute(
            """INSERT INTO outbox(job,part,route,kind,body)
               SELECT job,1,route,'answer',body||? FROM outbox WHERE kind='coding'""",
            ("\n+label = 2",),
        )

    await store.run(write)
    return build.key


async def issue(
    store: Database, settings: Settings, i: int, text: str, *, topic: int = 7, plain: bool = True
) -> tuple[int, Input, str]:
    event = Text(i, 42, i, topic, text, None, unquoted=plain)
    await store.run(
        lambda db: save_packet(db, 321, 42, None, (event,), i + 1, ZoneInfo("UTC"), settings)
    )
    result = (await store.rows("SELECT * FROM inbox WHERE external_id=?", str(i)))[0]
    return result["id"], Input.model_validate_json(result["payload"]), result["status"]


async def new_report(settings: Settings, store: Database, base: Build) -> str:
    """Карточка обновления из main. Самосовершенствование для неё не нужно."""
    assert not settings.evolution
    await bind(store)
    releases.git(settings.releases, "update-ref", releases.MAIN, base.revision)
    build = replace(base, parent=base.key, evidence=RELEASE)
    releases.materialize(build.folder(settings.releases), base.verify(settings.releases))
    atomic_write(settings.releases / "manifests" / build.key, releases.encode(asdict(build)))
    await issue(store, settings, 20, "/update")
    (job,) = (await store.rows("SELECT id FROM inbox WHERE route='update'"))[0]
    body = f"Обновление\n/release approve {build.key}"
    await store.run(
        partial(telegram_update.answer, job=job, body=body, key=build.key, report="+label = 2")
    )
    return build.key


async def test_old_experiment_report_is_closed(
    settings: Settings, store: Database, base: Build
) -> None:
    initialize(settings.home, base)
    key = await old_report(settings, store, base)
    await store.execute(
        "UPDATE outbox SET state='sent',message_id=100+part WHERE job IN (SELECT job FROM coding_notes)"
    )
    for i, action in enumerate(("approve", "reject", "show")):
        job, _, status = await issue(store, settings, 200 + i, f"/release {action} {key}")
        (row,) = await store.rows("SELECT answer FROM inbox WHERE id=?", job)
        assert status == "done" and "/update" in row[0]
        assert len(await store.rows("SELECT 1 FROM outbox WHERE job=?", job)) == 1
    assert not rollout.read(settings.home).entries


async def test_exact_owner_decision_and_receipt(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = settings.home
    initialize(home, base)
    key = await new_report(settings, store, base)
    cmd = f"/release approve {key}"
    assert (await issue(store, settings, 2000, cmd))[2] == "done"
    wire = Documents()
    route = ADDRESS.route(7)
    for _ in range(10):
        if await delivery.deliver(wire.bot, store, ADDRESS, route) is None:
            break
    assert len(wire.documents) == 1
    document = wire.documents[0].document
    assert isinstance(document, BufferedInputFile) and "+label = 2" in document.data.decode()
    assert (await issue(store, settings, 2001, cmd, topic=8))[2] == "done"
    assert (await issue(store, settings, 2002, cmd, plain=False))[2] == "done"
    assert (await issue(store, settings, 2003, cmd.replace(key, "0" * 64)))[2] == "done"
    assert not rollout.read(home).entries
    first, item, status = await issue(store, settings, 2004, cmd)
    assert status == "queued"

    def switch(*args: str) -> str:
        state = rollout.read(home)
        assert state.stage == "queued" and state.last["job"] == str(first)
        state.write(home, "failed", "Ошибка проверки")
        return ""

    notify = Mock(side_effect=switch)
    monkeypatch.setattr(rollout.Systemd, "run", notify)
    assert "Ошибка проверки" in await telegram_update.release(store, settings, first, item)
    assert "Ошибка проверки" in await telegram_update.release(store, settings, first, item)
    notify.assert_called_once()
    worker = asyncio.create_task(service.controls(store, settings, ADDRESS))
    try:
        await wait_db(store, f"SELECT 1 FROM outbox WHERE job={first}")
    finally:
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
    assert (
        "Ошибка проверки" in (await store.rows("SELECT answer FROM inbox WHERE id=?", first))[0][0]
    )
    notify.assert_called_once()
    await store.execute("UPDATE outbox SET state='unknown' WHERE job=?", first)
    await store.run(lambda c: delivery.retry_delivery(c, first, missing=1))
    assert (await store.rows("SELECT state FROM outbox WHERE job=?", first))[0][0] == "pending"
    notify.assert_called_once()


async def test_sealed_backup(settings: Settings, tmp_path: Path) -> None:
    home = settings.home
    marker = "Target86432"
    secret = "synthetic-key-do-not-copy"
    doc = artifacts.prepare(home / "state", "data.txt", marker.encode())
    (settings.workspace / "personal").write_text(secret)
    (home / "codex.json").write_text(secret)
    atomic_write(
        home / "settings.json",
        releases.encode(
            {
                "timezone": "UTC",
                "telegram_bot_token": secret,
                "openai_api_key": secret,
                "mcp_tokens": {"lab": secret},
                "a2a_server": {"token": secret},
            }
        ),
    )
    async with Database(settings.database, create=True) as db:
        await say(db, marker)
        await db.execute(
            "INSERT INTO media(job,kind,file_id,artifact) VALUES(1,'document','f1',?)",
            doc.model_dump_json(),
        )
        await say(db, "Второй вход")
        await db.run(lambda c: memory_files.start_files(c, home))
        with pytest.raises(BlockingIOError), snapshots.stopped(home):
            pytest.fail("База должна быть занята")
    archive = tmp_path / "archive"
    restored = tmp_path / "restored"
    with snapshots.stopped(home):
        result = snapshots.create(home, archive, VERSION)
    assert result["inbox"] == 2
    assert (archive / "memory/identity.md").is_file()
    assert (archive / "state/objects" / doc.digest).read_text() == marker
    assert json.loads((archive / "settings.json").read_text()) == {"timezone": "UTC"}
    assert all(secret.encode() not in p.read_bytes() for p in archive.rglob("*") if p.is_file())
    async with Database(settings.database) as db:
        await erase(db, "event:1")
        await say(db, "Поздний ввод")
    with snapshots.stopped(home):
        counts = snapshots.restore(home, archive, restored, VERSION)
        assert counts["inbox"] == 2
        with pytest.raises(Invalid):
            snapshots.restore(home, archive, restored, VERSION)
    assert (restored / snapshots.HOLD).exists()
    with pytest.raises(Invalid, match="ожидает проверки"):
        async with Database(restored / snapshots.DATABASE):
            pytest.fail("Заблокированная копия не должна открываться для работы")
    assert not (restored / "state/objects" / doc.digest).exists()
    with closing(snapshots.connect(restored)) as conn:
        assert conn.execute("SELECT status FROM inbox WHERE id=1").fetchone() == ("forgotten",)
        assert not conn.execute(
            "SELECT 1 FROM history_fts WHERE history_fts MATCH ?", (marker,)
        ).fetchall()
    with closing(snapshots.connect(home)) as active:
        assert active.execute("SELECT count(*) FROM inbox").fetchone() == (3,)
    (archive / "state/objects" / doc.digest).write_text("tampered")
    with pytest.raises(Invalid):
        snapshots.restore(home, archive, tmp_path / "bad", VERSION)
    assert not (tmp_path / "bad").exists()


def test_runtime_package(
    settings: Settings, base: Build, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = settings.home
    initialize(home, base)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    binary = home / "manager/gate.pyz"
    status = subprocess.run(
        [sys.executable, "-IB", str(binary), "status"],
        env={"HOME": str(tmp_path), "PATH": str(tmp_path)},
        check=True,
        capture_output=True,
        timeout=10,
    )
    assert base.key in status.stdout.decode() and "Нет связи" in status.stdout.decode()
    settings._managed = True
    with pytest.raises(PermissionError):
        project_path(settings, str(launcher.unit_folder() / "name.service"))
    assert project_path(settings, "notes/task.txt") == settings.workspace / "notes/task.txt"
    pair = rollout.Systemd(home)
    definitions = launcher.units(home, pair)
    assert (
        "WantedBy" not in definitions[pair.app]
        and "KillMode=control-group" in definitions[pair.app]
    )
    assert "StartLimitBurst" in definitions[pair.app]
    assert "StartLimitIntervalSec=0" in definitions[pair.gate]
    assert "Type=oneshot" in definitions[pair.gate] and "TimeoutStartSec" in definitions[pair.gate]
    assert "Restart=" not in definitions[pair.gate]
    assert all(
        str(binary) in unit and "ConditionPathExists=!" in unit for unit in definitions.values()
    )


async def test_emergency_stop_and_manual_recovery(
    settings: Settings, base: Build, candidate: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    units = Units(settings.home)
    monkeypatch.setattr(launcher, "Systemd", lambda _: units)
    rollout.decide(settings.home, base.key, candidate.key, 7, True)
    state = rollout.read(settings.home)
    state.write(settings.home, "manual")
    with pytest.raises(Invalid, match="ручная"):
        launcher.command(settings.home, "start")
    with pytest.raises(Invalid):
        launcher.command(settings.home, "recover", candidate.key)
    assert units.actions == []


def test_separate_interpreter_lease(
    settings: Settings, base: Build, candidate: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = settings.home
    rollout.decide(home, base.key, candidate.key, 1, True)
    state = rollout.read(home)
    state.last["nonce"] = "abcd"
    state.write(home, "testing")
    rollout.select(home, state, candidate)
    invoke = Mock()
    monkeypatch.setattr(releases, "launch", invoke)
    rollout.launch(home)
    rollout.launch(home)
    invoke.assert_called_once_with(settings.releases)
    assert (home / "manager/abcd").read_text() == str(os.getpid())
    (home / "manager/STOP").touch()
    with pytest.raises(Invalid):
        rollout.ready(home, candidate)


@pytest.mark.parametrize("event", ["decline", "stop", "gate", "obsolete"])
async def test_command_before_switch(
    settings: Settings,
    store: Database,
    base: Build,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
) -> None:
    home = settings.home
    initialize(home, base)
    key = await new_report(settings, store, base)
    cmd = f"/release approve {key}"
    await store.execute(
        "UPDATE outbox SET state='sent',message_id=100+part WHERE job IN (SELECT job FROM outbox WHERE part=1)"
    )
    first, item, status = await issue(store, settings, 200, cmd)
    assert status == "queued"
    notify = Mock(side_effect=Invalid("unit"))
    monkeypatch.setattr(rollout.Systemd, "run", notify)
    if event == "decline":
        last, other, _ = await issue(store, settings, 201, "/release reject " + key)
        assert "последующий отказ" in await telegram_update.release(store, settings, first, item)
        assert "отклонён" in await telegram_update.release(store, settings, last, other)
    elif event == "stop":
        (home / "manager/STOP").touch()
    elif event == "obsolete":
        await issue(store, settings, 201, "/new")
    text = await telegram_update.release(store, settings, first, item)
    state = rollout.read(home)
    if event == "gate":
        notify.assert_called_once()
        assert state.stage == "failed" and "запустить" in text
    else:
        notify.assert_not_called()
        assert state.stage == ("rejected" if event == "decline" else "initial")
    assert releases.current(settings.releases) == base


async def test_inputs_stay_closed_until_pid_accepted(
    store: Database, settings: Settings, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    await bind(store)
    home = settings.home
    initialize(home, base)
    settings.telegram_bot_token = SecretStr("321:TEST_ONLY")
    state = rollout.read(home)
    state.latest = "a" * 64
    state.entries[state.latest] = {"stage": "returning", "nonce": "my-start", "base": base.key}
    state.write(home)
    atomic_write(home / "manager/my-start", str(os.getpid()).encode())
    arrived = asyncio.Event()
    real = atomic_write
    loop = asyncio.get_running_loop()

    def notice(path: Path, data: bytes) -> None:
        real(path, data)
        loop.call_soon_threadsafe(arrived.set)

    monkeypatch.setattr(rollout, "atomic_write", notice)
    task = asyncio.create_task(service.local_probe(store, settings))
    try:
        async with asyncio.timeout(10):
            await arrived.wait()
            assert not task.done()
            assert not (home / "manager/running.json").exists()
            assert (home / "manager/my-start.ready").read_bytes() == rollout.challenge(
                state, base, os.getpid()
            )
    finally:
        monkeypatch.setattr(rollout, "atomic_write", real)
        state.write(home, "returned")
        await task
    assert json.loads((home / "manager/running.json").read_text())["telegram"] is False


def test_recovery_after_loss(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ganesha import cli

    def command(home: Path, *args: str) -> str:
        monkeypatch.setattr(sys, "argv", ["ganesha", "--home", str(home), *args])
        cli.main()
        return capsys.readouterr().out

    async def entry(removing: bool) -> None:
        async with Database(settings.database) as db:
            if not removing:
                await say(db, "EraseMe")
            else:
                await erase(db, "event:1")

    command(settings.home, "init")
    asyncio.run(entry(False))
    archive = tmp_path / "archive"
    result = tmp_path / "restored"
    command(settings.home, "backup", "create", str(archive))
    asyncio.run(entry(True))
    source = tmp_path / "lost"
    journal = settings.database.with_suffix(".erasures")
    command(source, "backup", "restore", str(archive), str(result), "--journal", str(journal))
    assert "forgotten=1" in command(result, "status")
    for args in (("chat", "repeat"), ("serve",), ("service", "install"), ("setup", "--check")):
        with pytest.raises(SystemExit) as failure:
            command(result, *args)
        assert failure.value.code == 1
        assert "ожидает проверки" in capsys.readouterr().err
    assert not (result / "manager").exists()
    assert (archive / snapshots.HOLD).exists()


def test_status_does_not_take_over_running_process(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ganesha import cli

    monkeypatch.setattr(sys, "argv", ["ganesha", "--home", str(settings.home), "init"])
    cli.main()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["ganesha", "--home", str(settings.home), "status"])
    with snapshots.stopped(settings.home):
        cli.main()
        assert "FTS5 OK" in capsys.readouterr().out


@pytest.mark.parametrize("data", ["input", "response", "document", "markup"])
async def test_readiness_checks_pending_work(
    settings: Settings, store: Database, base: Build, data: str
) -> None:
    await bind(store)
    initialize(settings.home, base)
    settings.telegram_bot_token = SecretStr("321:TEST_ONLY")
    job, _, status = await issue(store, settings, 200, "В очереди")
    assert status == "queued"
    if data == "input":
        await store.execute(
            """UPDATE inbox SET actor='control',
               payload=json_set(payload,'$.actor','control','$.future_update',1) WHERE id=?""",
            job,
        )
    elif data == "response":
        await store.execute(
            "INSERT INTO turns(job,model,response,digest) VALUES(?,'test',x'00','outdated')", job
        )
    else:
        await store.execute(
            """INSERT INTO outbox(job,part,route,kind,body,markup)
               VALUES(?,0,?,?,?,?)""",
            job,
            ADDRESS.route(7),
            "document" if data == "document" else "text",
            "{}",
            "?" if data == "markup" else None,
        )
    with pytest.raises(Invalid, match="прочитать очередь"):
        await service.local_probe(store, settings)
    assert not (settings.home / "manager/running.json").exists()


async def test_lost_file_receipt_requires_fresh_display(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    initialize(settings.home, base)
    key = await new_report(settings, store, base)
    cmd = f"/release approve {key}"
    card = (await store.rows("SELECT job FROM outbox WHERE part=1"))[0][0]
    await store.execute(
        "UPDATE outbox SET state='sent',message_id='1002' WHERE job=? AND part=0", card
    )
    await store.execute("UPDATE outbox SET state='unknown' WHERE job=? AND part=1", card)
    await store.run(lambda c: delivery.retry_delivery(c, card, received=2))
    assert (await issue(store, settings, 1003, cmd))[2] == "done"
    show = f"/release show {key}"
    await issue(store, settings, 1004, show, topic=8)
    await issue(store, settings, 1005, show, plain=False)
    assert len(await store.rows("SELECT job FROM outbox WHERE part=1")) == 1
    # После /stop прежний показ не действует, но отчёт можно вернуть без новой проверки.
    await issue(store, settings, 1006, "/stop")
    job, item, _ = await issue(store, settings, 1007, show)
    assert not await telegram_update.release(store, settings, job, item)
    (fresh,) = await store.rows("SELECT job FROM outbox WHERE part=1 AND job!=?", card)
    for part in (0, 1):
        (old, new) = await store.rows(
            "SELECT kind,body FROM outbox WHERE job IN (?,?) AND part=? ORDER BY job",
            card,
            fresh[0],
            part,
        )
        assert tuple(old) == tuple(new)
    await store.execute("UPDATE outbox SET state='sent',message_id=1008+part WHERE job=?", fresh[0])
    assert (await issue(store, settings, 1010, cmd))[2] == "queued"


def test_recover_after_confirmed_launch(
    settings: Settings, base: Build, candidate: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = settings.home
    units = Units(home)
    rollout.decide(home, base.key, candidate.key, 7, True)
    rollout.apply(home, units)
    units.active = 0

    def controller(*args: str, **kwargs: object) -> str:
        if args and args[0] == "show" and "--value" in args:
            return str(units.active)
        if args == ("start", units.gate):
            rollout.apply(home, units)
        return ""

    monkeypatch.setattr(rollout.Systemd, "run", Mock(side_effect=controller))
    next_build = replace(candidate, parent=candidate.key)
    rollout.save(
        settings.releases / "manifests" / next_build.key, releases.encode(asdict(next_build))
    )
    rollout.decide(home, candidate.key, next_build.key, 8, False)
    shown = launcher.command(home, "status")
    assert f"service recover {base.key}" in shown
    assert "Проверьте сборку и данные" not in shown
    with pytest.raises(Invalid):
        launcher.command(home, "recover", candidate.key)
    assert "returned" in launcher.command(home, "recover", base.key)
    assert releases.current(settings.releases) == base and units.active
    with pytest.raises(Invalid):
        launcher.command(home, "recover", base.key)


def test_stop_even_if_full(
    settings: Settings, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    initialize(settings.home, base)
    service = rollout.Systemd(settings.home)
    run = Mock()
    monkeypatch.setattr(service, "run", run)
    monkeypatch.setattr(launcher, "atomic_write", Mock(side_effect=OSError(28, "ENOSPC")))
    with pytest.raises(Invalid, match="перезапуск"):
        launcher.stop(settings.home, service)
    run.assert_called_once_with("stop", service.gate, service.app)


def test_trusted_programs(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings._managed = True
    monkeypatch.setenv("HOME", str(tmp_path / "os-user"))
    folder = Path.home() / ".local/bin"
    for path in (folder, folder.parent, folder / "systemctl", folder / "uv"):
        with pytest.raises(PermissionError):
            project_path(settings, str(path))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b""))
    monkeypatch.setattr(subprocess, "run", run)
    rollout.Systemd(settings.home).run("show")
    assert run.call_args.args[0][0] == "/usr/bin/systemctl"


def test_backup_after_abrupt_writer(settings: Settings, candidate: Build, tmp_path: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            """
import os,sqlite3,sys
db=sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size=2')
db.execute("UPDATE inbox SET answer=zeroblob(131072)")
os._exit(0)
""",
            str(settings.database),
        ],
        check=True,
    )
    assert Path(str(settings.database) + "-journal").exists()
    with snapshots.stopped(settings.home):
        snapshots.create(settings.home, tmp_path / "backup", VERSION)
    with closing(snapshots.connect(tmp_path / "backup")) as db:
        assert db.execute("SELECT length(answer) FROM inbox").fetchone()[0] != 131072


async def test_old_release_blocks_migration(settings: Settings, base: Build) -> None:
    from ganesha.installation import Installation, install, preview
    from ganesha.schema import MIGRATIONS

    root = settings.releases
    old = replace(base, schema=17)
    rollout.save(root / "manifests" / old.key, releases.encode(asdict(old)))
    rollout.save(root / "current", old.key.encode())
    with closing(sqlite3.connect(settings.database)) as db:
        db.executescript(
            "".join(MIGRATIONS[:17])
            + f"PRAGMA application_id={snapshots.APP_ID}; PRAGMA user_version=17;"
            + "INSERT INTO telegram VALUES (1,321,42,11,101);"
        )
    settings.database.chmod(0o600)
    config = Installation.load(settings.home)
    choices = preview(settings)
    with pytest.raises(RuntimeError, match="сборк"):
        await install(config, choices, {"timezone": "Europe/Vienna"}, {})
    with pytest.raises(RuntimeError, match="сборк"):
        async with Database(settings.database, create=True):
            pytest.fail("init не должен менять схему под работающей версией")
    assert releases.current(root) == old and preview(settings) == choices
    assert not (settings.home / "settings.json").exists()
    with closing(snapshots.connect(settings.home)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (17,)
        assert db.execute("SELECT * FROM telegram").fetchone() == (1, 321, 42, 11, 101)

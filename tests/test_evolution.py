"""Доставка гипотезы в настоящий дочерний процесс и независимый Git. Без доступа наружу."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from test_coding import CLI, launch, row
from test_engine import Script, final
from test_skills import call
from test_telegram import bind, update

from ganesha import (
    coding,
    coding_worker,
    evolution,
    isolation,
    rehearsal,
    releases,
    research,
    setup,
    telegram_sessions,
)
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.inbox import Input
from ganesha.installation import Installation
from ganesha.rehearsal import Experiment
from ganesha.releases import Build, Invalid
from ganesha.schema import VERSION
from ganesha.tools import Context

PATH = "src/ganesha/label.py"
# Переключатель сверяет свои модули со сборкой, поэтому в учебной поставке они настоящие.
GATE = {
    f"src/ganesha/{name}.py": Path(releases.__file__).with_name(name + ".py").read_bytes()
    for name in ("launcher", "rollout", "snapshots", "files", "releases")
}
PLAN = Experiment(
    hypothesis="Выводить месяц с ведущим нулём",
    alternative="Это ошибка форматирования номера, память её не исправит",
    files=[PATH],
    probe="from ganesha.label import label; print(label(3))",
    observed="3",
    expected="03",
    risk="Изменится формат",
    rollback="Вернуть сборку без ведущего нуля",
)
OLD = "def label(m: int) -> str:\n    return str(m)\n"
NEW = 'def label(m: int) -> str:\n    return f"{m:02}"\n'


def repo(path: Path, fmt: str = "sha1") -> str:
    def git(*args: str) -> str:
        return (
            subprocess.check_output(
                [
                    "git",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.org",
                    *args,
                ],
                cwd=path,
                env={
                    "PATH": os.defpath,
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_CONFIG_NOSYSTEM": "1",
                },
            )
            .decode()
            .strip()
        )

    releases.materialize(
        path,
        {
            PATH: OLD.encode(),
            "src/ganesha/cli.py": b"",
            "src/ganesha/consent.py": b"safe = True\n",
            "tests/test_first.py": b"def test_first(): assert True\n",
            "pyproject.toml": b'[project]\nname = "ganesha-agent"\ndependencies = []\n',
            "uv.lock": b"version = 1\npackage = []\n",
            "docs/note": b"external",
        }
        | GATE,
    )
    git("init", "-q", "--initial-branch=main", "--object-format=" + fmt)
    git("add", ".")
    git("commit", "-qm", "test base")
    rev = git("rev-parse", "HEAD")
    (path / PATH).write_text("uncommitted")
    git("add", PATH)
    (path / ".env").write_text("synthetic-value")
    return rev


def env(root: Path, code: Path, runtime: str, *, offline: bool) -> str:
    folder = root / "envs" / runtime
    releases.materialize(folder, {"bin/python": b"test"})
    return releases.environment(folder)


@pytest.fixture
def base(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Build:
    path = tmp_path / "source"
    rev = repo(path)
    monkeypatch.setattr(releases, "sync", env)
    build = releases.initialize(settings.releases, path, VERSION, offline=True)
    assert build.revision == rev
    assert (path / PATH).read_text() == "uncommitted"
    files = build.verify(settings.releases)
    assert files[PATH].decode() == OLD and ".env" not in files and "docs/note" not in files
    settings._build = build.key
    return build


async def synthetic(folder: Path, venv: Path, seconds: int, *args: str) -> str:
    if args[1] == "-c":
        assert args[2] == PLAN.probe
        return "03" if (folder / PATH).read_text() == NEW else "3"
    if "pytest" in args:
        assert (folder / "tests/test_first.py").read_text().endswith("assert True\n")
        return "2 passed, 1 skipped in 0.1s"
    return "OK"


async def start(
    settings: Settings,
    store: Database,
    base: Build,
    monkeypatch: pytest.MonkeyPatch,
    runner: str = "codex",
) -> int:
    settings.evolution = True
    program = settings.home.parent / "client"
    program.write_text(
        CLI.replace("assert Path.cwd().name=='work'", "assert Path.cwd().parent.name=='lab'")
        .replace("        write(mode)", "        write(mode)\n        mode='done'")
        .replace(
            "    with open('log','a') as f:f.write(words+'\\n')",
            f"    assert 'проверяющий' in words\n    Path({PATH!r}).write_text({NEW!r})",
        )
        .replace(
            "            result={'disposition':'started'}",
            "            emit(type='agent_end')\n            emit(type='agent_settled',aborted=False)\n            result={'disposition':'started'}",
        )
    )
    program.chmod(0o700)
    settings.codex_cli = settings.pi_cli = str(program)
    settings.pi_model = "demo/sample"
    settings.coder = "pi" if runner == "pi" else "codex"
    monkeypatch.setattr(isolation, "workspace", lambda *a, **k: [])
    monkeypatch.setattr(rehearsal, "run", synthetic)
    script = Script(
        call("read_release", "src", file=PATH),
        call("prepare_change", "plan", base=base.key, plan=PLAN.model_dump()),
        final(),
    )
    await bind(store, update(2, "В дате пропал ноль. Как можно поправить?", 7))
    job = int((await store.rows("SELECT id FROM inbox WHERE actor='owner'"))[0][0])
    await Engine(
        settings, store, script.direct, (*coding.CODING_TOOLS, *evolution.tools(settings))
    ).run(job)
    assert (await row(store, job))["state"] == "queued"
    assert OLD.splitlines()[1] in repr(script.requests[1])
    return job


@pytest.mark.parametrize("runner", ["codex", "pi"])
async def test_checked_candidate(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch, runner: str
) -> None:
    assert not evolution.tools(settings)
    await start(settings, store, base, monkeypatch, runner)
    requested = await row(store)
    assert json.loads(requested["experiment"])["plan"] == PLAN.model_dump()
    assert "folder" not in coding.summary(requested)
    assert not await asyncio.to_thread(Path(requested["folder"]).exists)
    await launch(settings, store)
    done = await row(store)
    assert done["state"] == "done", done["answer"]
    assert not await asyncio.to_thread(Path(done["folder"]).exists)
    root = settings.releases
    build = releases.load(root, done["candidate"])
    assert base == releases.current(root)
    assert build.key in done["answer"] and build.parent == base.key
    assert build.evidence["checks"] == {
        "changed": [PATH],
        "before": "3",
        "after": "03",
        "baseline": 2,
        "passed": 2,
    }
    assert build.verify(root)[PATH] == NEW.encode()
    assert NEW.splitlines()[1] in build.patch
    assert releases.git(root, "rev-parse", build.revision + "^").decode().strip() == base.revision
    assert releases.git(root, "show", build.revision + ":docs/note") == b"external"
    assert "pytest" in releases.show(root, build.key) or "passed" in releases.show(root, build.key)
    assert any(build.key in line[0] for line in await store.rows("SELECT body FROM outbox"))
    await coding_worker.reconcile(settings, store)
    assert not await store.run(coding_worker.claim)


@pytest.mark.parametrize(
    "change", ["off", "base", "probe", "unrelated", "missing", "tests", "truncated", "interrupt"]
)
async def test_no_candidate(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    await start(settings, store, base, monkeypatch)
    if change == "off":
        settings.evolution = False
    elif change == "base":
        settings._build = "a" * 64
    calls = []

    async def reject(folder: Path, venv: Path, seconds: int, *cmd: str) -> str:
        calls.append(cmd)
        if change == "probe" and cmd[1] == "-c":
            return "03"
        if change == "unrelated" and cmd[1] == "-c" and folder == base.folder(settings.releases):
            return "неожиданный сбой"
        if change == "missing" and cmd[1] == "-c":
            return "3"
        if "pytest" in cmd and folder != base.folder(settings.releases):
            if change == "tests":
                raise Invalid("Не работает прежний чат")
            if change == "truncated":
                return "сбой"
            if change == "interrupt":
                raise OSError("private")
        return await synthetic(folder, venv, seconds, *cmd)

    monkeypatch.setattr(rehearsal, "run", reject)
    await launch(settings, store)
    failed = await row(store)
    assert failed["state"] == "failed" and not failed["candidate"], failed["answer"]
    assert "private" not in failed["answer"]
    assert len(list((settings.releases / "manifests").iterdir())) == 1
    assert releases.current(settings.releases) == base
    if change in ("base", "off"):
        assert not calls


async def test_stop_verification(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    await start(settings, store, base, monkeypatch)
    entered, closed = asyncio.Event(), asyncio.Event()

    async def slow(*args: Any) -> str:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()
        return ""

    monkeypatch.setattr(rehearsal, "run", slow)
    task = asyncio.create_task(launch(settings, store))
    async with asyncio.timeout(6):
        await entered.wait()
        route = (await store.rows("SELECT route FROM inbox WHERE id=1"))[0][0]
        answer = await store.run(lambda db: telegram_sessions.stop_request(db, route, 2, "1"))
        assert "№1" in answer
        await task
    assert closed.is_set() and (await row(store))["state"] == "cancelled"
    assert not await store.run(coding_worker.claim)
    assert not list((settings.home / "lab").iterdir())
    await store.execute("UPDATE coding SET state='verifying',stop=0 WHERE job=1")
    await coding_worker.reconcile(settings, store)
    assert (await row(store))["state"] == "failed" and not await store.run(coding_worker.claim)


@pytest.mark.parametrize(
    "defect", ["outside", "tests", "protection", "link", "hidden", "setup", "permissions", "none"]
)
def test_freeze_limits(settings: Settings, base: Build, tmp_path: Path, defect: str) -> None:
    root = settings.releases
    lab = tmp_path / "work"
    releases.materialize(lab, base.verify(root))
    path = lab / PATH
    plan = PLAN
    if defect == "link":
        path.unlink()
        path.symlink_to(settings.database)
    elif defect == "hidden":
        (lab / ".secret").write_text("X")
    elif defect == "permissions":
        path.chmod(0o700)
    elif defect == "setup":
        (lab / "pyproject.toml").write_text('[project]\nname="other"\ndependencies=[]')
        plan = PLAN.model_copy(update={"files": ["pyproject.toml"]})
    elif defect in ("outside", "protection", "tests"):
        name = "tests/test_first.py" if defect == "tests" else "src/ganesha/consent.py"
        (lab / name).write_text("pass")
        if defect != "outside":
            plan = PLAN.model_copy(update={"files": [name]})
    with pytest.raises(Invalid):
        rehearsal.freeze(root, base, tmp_path / "frozen", lab, plan)


async def test_commit_exact_tree(
    settings: Settings, base: Build, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = settings.releases
    lab = tmp_path / "lab"
    releases.materialize(lab, base.verify(root))
    (lab / PATH).write_text(NEW)
    monkeypatch.setattr(rehearsal, "run", synthetic)
    result = await rehearsal.verify(root, base, lab, PLAN)
    (lab / PATH).write_text("late")
    build = rehearsal.commit(root, base, PLAN, result)
    assert build.verify(root)[PATH] == NEW.encode()
    file = build.folder(root) / PATH
    file.write_text("changed")
    with pytest.raises(Invalid):
        build.verify(root)
    file.write_text(NEW)
    binary = build.venv(root) / "bin/python"
    binary.write_bytes(b"changed")
    with pytest.raises(Invalid):
        build.verify(root)
    with pytest.raises(Invalid):
        rehearsal.commit(root, base, PLAN, result)
    (root / "manifests" / build.key).write_text("{}")
    with pytest.raises(Invalid):
        releases.load(root, build.key)
    with pytest.raises(Invalid):
        releases.load(root, "../current")


def test_sha256_repository_and_restart(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_path = tmp_path / "source"
    rev = repo(repo_path, "sha256")
    root = settings.releases
    monkeypatch.setattr(releases, "sync", env)
    build = releases.initialize(root, repo_path, VERSION, offline=True)
    assert len(rev) == 64 and build.revision == rev
    assert "Сборка " + build.key in releases.show(root, "")
    with pytest.raises(Invalid):
        releases.initialize(root, repo_path, VERSION, offline=True)
    with pytest.raises(Invalid):
        releases.enter(root, build.key, VERSION)
    monkeypatch.setattr(releases, "__file__", str(build.folder(root) / "src/ganesha/releases.py"))
    monkeypatch.setattr("sys.prefix", str(build.venv(root)))
    assert releases.enter(root, build.key, VERSION) == build.key
    with pytest.raises(Invalid):
        releases.enter(root, build.key, VERSION + 1)
    original = build.verify(root)
    new = dict(original)
    new.pop(PATH)
    new["src/ganesha/replacement.py"] = b"value = 7\n"
    stage, patch = releases.stage(root, rev, original, new)
    assert PATH in patch and "replacement.py" in patch
    assert releases.export(root, stage) == new
    assert releases.current(root) == build


def test_reject_build_overrides() -> None:
    base = {
        "pyproject.toml": b'[project]\nname="test"\ndependencies=[]',
        "uv.lock": b'[[package]]\nname="example"\nsource={ registry = "https://pypi.org/simple" }',
    }
    releases.dependencies(base, base)
    for field, data in [
        (
            "pyproject.toml",
            base["pyproject.toml"] + b"\n[tool.pytest.ini_options]\naddopts='--help'",
        ),
        ("pyproject.toml", base["pyproject.toml"].replace(b"[]", b'["foo @ file:///home/hidden"]')),
        ("uv.lock", base["uv.lock"].replace(b"pypi.org", b"elsewhere.example")),
        (
            "uv.lock",
            base["uv.lock"] + b'\nwheels=[{ url="file:///tmp/package", hash="sha256:example" }]',
        ),
    ]:
        with pytest.raises(Invalid):
            releases.dependencies(base, base | {field: data})


def test_project_view(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(isolation, "foundation", lambda *, network: ["fake"])
    cwd = settings.workspace / "work"
    cwd.mkdir()
    with pytest.raises(Invalid):
        isolation.workspace(settings.home, tmp_path)
    with pytest.raises(Invalid):
        isolation.workspace(settings.home, settings.home / "state")
    args = isolation.workspace(settings.home, cwd)
    assert str(settings.workspace) in args and str(settings.home) not in args
    lab = settings.home / "lab" / "run"
    lab.mkdir(parents=True)
    with pytest.raises(Invalid):
        isolation.workspace(settings.home, lab)
    view = isolation.workspace(settings.home, lab, runner="pi")
    assert str(lab) in view and str(settings.home / "pi-cli") in view
    assert str(settings.home) not in view and str(settings.workspace) not in view


async def test_off_during_restart(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    await start(settings, store, base, monkeypatch)
    work = await store.run(coding_worker.claim)
    assert work
    lab = evolution.setup(settings, work)
    assert (lab / PATH).read_text() == OLD
    await coding_worker.reconcile(settings, store)
    assert (await row(store))["state"] == "failed"
    assert not list((settings.home / "lab").iterdir())
    assert not await store.run(coding_worker.claim)


async def test_no_downgrade_to_unconfined(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    safe = isolation.workspace
    await start(settings, store, base, monkeypatch)
    monkeypatch.setattr(isolation, "workspace", safe)
    monkeypatch.setattr("sys.platform", "darwin")
    await launch(settings, store)
    done = await row(store)
    assert done["state"] == "failed" and "bubblewrap" in done["answer"]
    assert not done["thread"]


async def test_probe_uses_stdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        isolation,
        "check",
        lambda *a: [sys.executable, "-c", "import warnings; warnings.warn('old'); print('03')"],
    )
    assert await rehearsal.observe(tmp_path, tmp_path, PLAN) == "03"


def test_release_guard() -> None:
    for module in (
        "cli",
        "coding",
        "coding_worker",
        "coding_protocol",
        "files",
        "mail",
        "appointments",
        "consent",
        "schema",
        "db",
    ):
        plan = PLAN.model_copy(update={"files": [f"src/ganesha/{module}.py"]})
        with pytest.raises(Invalid):
            plan.validate_paths({})


async def test_stopped_experiment_keeps_lab_until_worker_is_done(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    await start(settings, store, base, monkeypatch)
    entered, finish = threading.Event(), threading.Event()
    lab = Path((await row(store))["folder"])

    def freeze(*args: Any, **kwargs: Any) -> None:
        entered.set()
        finish.wait(4)
        raise Invalid("Временная копия передана на сверку")

    monkeypatch.setattr(rehearsal, "freeze", freeze)
    task = asyncio.create_task(launch(settings, store))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        await store.execute("UPDATE coding SET stop=1")
        await asyncio.sleep(0.1)
        assert not task.done() and (await asyncio.to_thread(lab.is_dir))
    finally:
        finish.set()
        await task
    assert (await row(store))["state"] == "cancelled" and not await asyncio.to_thread(lab.exists)


@pytest.mark.parametrize("stage", ["starting", "running", "verifying"])
async def test_interrupted_experiment(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    await start(settings, store, base, monkeypatch)
    lab = await asyncio.to_thread(evolution.setup, settings, await row(store))
    await store.execute("UPDATE coding SET state=?", stage)
    await coding_worker.reconcile(settings, store)
    done = await row(store)
    assert (
        done["state"] == "failed"
        and not done["candidate"]
        and not await asyncio.to_thread(lab.exists)
    )
    assert "resolve" not in done["answer"]
    assert not await store.run(coding_worker.claim)


async def test_browser_child_imports_selected_build(
    settings: Settings, store: Database, base: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = base.folder(settings.releases) / "src" / "ganesha"
    (folder / "__init__.py").write_text("")
    (folder / "browser_guest.py").write_text("""print('{"title":"selected"}')""")
    monkeypatch.setattr(research, "__file__", str(folder / "research.py"))
    ctx = Context(
        settings, store, 1, Input(actor="owner", route="chat", text="page", external_id="1")
    )
    result = await research.browser(ctx, {"url": "https://site.example.org"})
    assert result["title"] == "selected"


def test_managed_start_hint(
    settings: Settings,
    base: Build,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings.database.touch(mode=0o600)
    monkeypatch.setattr(setup, "Terminal", object)
    monkeypatch.setattr(setup.Wizard, "run", lambda *_: None)
    setup.setup(Installation.load(settings.home), False)
    assert "release run" in capsys.readouterr().out


def test_uv_interrupted_from_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "envs").mkdir()
    program = tmp_path / "uv"
    program.write_text(
        '#!/bin/sh\nmkdir "$UV_PROJECT_ENVIRONMENT"\nkill -HUP $PPID\nexec sleep 30\n'
    )
    program.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.defpath}")
    previous = signal.signal(signal.SIGHUP, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            releases.sync(tmp_path, tmp_path, "demo", offline=True)
    finally:
        signal.signal(signal.SIGHUP, previous)
    assert not list((tmp_path / "envs").iterdir())


async def test_uv_interrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "envs"
    directory.mkdir()
    program = tmp_path / "uv"
    program.write_text('#!/bin/sh\nmkdir "$UV_PROJECT_ENVIRONMENT"\necho $$ > pid\nexec sleep 30\n')
    program.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.defpath}")
    cancelled = threading.Event()
    work = asyncio.create_task(
        asyncio.to_thread(
            releases.sync, tmp_path, tmp_path, "demo", offline=True, cancelled=cancelled
        )
    )
    try:
        async with asyncio.timeout(4):
            while not await asyncio.to_thread((tmp_path / "pid").exists):  # noqa: ASYNC110 — ждём запись от внешнего процесса
                await asyncio.sleep(0.01)
    finally:
        cancelled.set()
    with pytest.raises(Invalid, match="отменена"):
        await asyncio.wait_for(work, 3)
    assert not list(directory.iterdir())
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)

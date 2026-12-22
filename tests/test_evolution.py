"""Сборки в независимом Git и видимые процессам файлы. Без доступа наружу."""

import asyncio
import os
import signal
import subprocess
import threading
from pathlib import Path

import pytest

from ganesha import (
    isolation,
    releases,
    research,
    setup,
)
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.inbox import Input
from ganesha.installation import Installation
from ganesha.releases import Build, Invalid
from ganesha.schema import VERSION
from ganesha.tools import Context

PATH = "src/ganesha/label.py"
# Переключатель сверяет свои модули со сборкой, поэтому в учебной поставке они настоящие.
GATE = {
    f"src/ganesha/{name}.py": Path(releases.__file__).with_name(name + ".py").read_bytes()
    for name in ("launcher", "rollout", "snapshots", "files", "releases")
}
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


def test_changed_build_is_refused(settings: Settings, base: Build) -> None:
    root = settings.releases
    file, binary = base.folder(root) / PATH, base.venv(root) / "bin/python"
    for path in (file, binary):
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(Invalid):
            base.verify(root)
        path.write_bytes(original)
        base.verify(root)
    (root / "manifests" / base.key).write_text("{}")
    for key in (base.key, "../current"):
        with pytest.raises(Invalid):
            releases.load(root, key)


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
    args = isolation.workspace(settings.home, cwd, runner="pi")
    assert str(settings.workspace) in args and str(settings.home / "pi-cli") in args
    assert str(settings.home) not in args and "evolution-cli" not in str(args)
    # Обычному поручению не видны вход и временная папка самосовершенствования.
    for name in ("state", "lab/run", "evolution-cli", "evolution-cli/gh"):
        folder = settings.home / name
        folder.mkdir(parents=True, exist_ok=True)
        for runner in ("", "codex", "pi"):
            with pytest.raises(Invalid):
                isolation.workspace(settings.home, folder, runner=runner)
        if name != "lab/run":
            with pytest.raises(Invalid):
                isolation.improvement(settings.home, folder, "codex")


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

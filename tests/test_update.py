"""Обновление владельцем из общей main. Git настоящий, systemd и проверка кода на подменах."""

import asyncio
import fcntl
import os
import subprocess
import sys
import zipfile
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import httpx2
import pytest
from test_evolution import GATE, NEW, OLD, PATH, env
from test_memory import say
from test_rollout import Units, initialize

from ganesha import cli, launcher, rehearsal, releases, rollout, update
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.files import atomic_write
from ganesha.releases import Build, Invalid
from ganesha.schema import VERSION

BOT = "src/ganesha/telegram.py"
TEST = "tests/test_first.py"


class Remote:
    """Подмена GitHub. Сервер видит только то, что попало в main."""

    def __init__(self, path: Path, fmt: str):
        self.path = path
        path.mkdir()
        self.git("init", "-q", "--initial-branch=main", "--object-format=" + fmt)

    def git(self, *args: str) -> str:
        names = ("GIT_AUTHOR", "GIT_COMMITTER")
        who = {f"{n}_{k}": v for n in names for k, v in (("NAME", "Test"), ("EMAIL", "t@e.org"))}
        env = {"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        return subprocess.check_output(["git", *args], cwd=self.path, env=env | who).decode()

    def commit(self, title: str, files: dict[str, str]) -> str:
        for name, body in files.items():
            (self.path / name).parent.mkdir(parents=True, exist_ok=True)
            (self.path / name).write_text(body)
        self.git("add", ".")
        self.git("commit", "-qm", title)
        return self.git("rev-parse", "HEAD").strip()


class Server:
    def __init__(self, settings: Settings, remote: Remote, base: Build):
        self.home, self.root, self.remote, self.base = (
            settings.home,
            settings.releases,
            remote,
            base,
        )
        self.units = Units(settings.home)
        self.units.answered(base.key)
        self.gate = self.requested = 0
        self.answer: tuple[int, dict[str, object]] = 200, {}

    def github(self, url: str, *, params: dict[str, str], timeout: float) -> httpx2.Response:
        assert url.endswith("/ArTeria21/ganesha-agent/actions/workflows/ci.yml/runs")
        code, changes = self.answer
        run = {
            "id": 7,
            "path": ".github/workflows/ci.yml",
            "head_sha": params["head_sha"],
            "head_branch": "main",
            "event": "push",
            "status": "completed",
            "conclusion": "success",
            "html_url": "https://github.com/runs/7",
        }
        # Старый успешный запуск не перекрывает новый результат.
        runs = [run | changes, run | {"id": 6} | ({} if "status" in changes else changes)]
        return httpx2.Response(
            code, json={"workflow_runs": runs}, request=httpx2.Request("GET", url)
        )

    def systemctl(self, *args: str, **kwargs: object) -> str:
        if args[0] == "stop":
            self.units.active = 0
        if args == ("start", self.units.gate):
            self.gate += 1
            rollout.apply(self.home, self.units)
        if args == ("start", "--no-block", self.units.gate):
            self.requested += 1  # Запрос из самой службы. Переключатель работает отдельно.
        if args[0] == "is-active":
            return "active"
        return str(self.units.active) if "--value" in args else ""

    def untouched(self) -> bool:
        return (
            not (self.gate or self.units.actions or rollout.read(self.home).entries)
            and releases.current(self.root) == self.base
        )


def sync(
    root: Path, code: Path, runtime: str, *, offline: bool, cancelled: Event | None = None
) -> str:
    folder = root / "envs" / runtime
    if folder.exists():
        return releases.environment(folder)
    return env(root, code, runtime, offline=offline)


type Run = Callable[..., str]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Run:
    def command(server: Server, *args: str, answer: Callable[[str], str] | None = None) -> str:
        monkeypatch.setattr("sys.stdin", Mock(isatty=lambda: answer is not None))
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
        monkeypatch.setattr("builtins.input", answer)
        monkeypatch.setattr(sys, "argv", ["ganesha", "--home", str(server.home), *args])
        capsys.readouterr()
        cli.main()
        return capsys.readouterr().out

    return command


SUPPLY = {name: body.decode() for name, body in GATE.items()} | {
    PATH: OLD,
    BOT: "retry = 0\n",
    TEST: "def test_first(): assert True\n",
    "src/ganesha/cli.py": "",
    "src/ganesha/schema.py": "VERSION = 1\n",
    "pyproject.toml": '[project]\nname = "ganesha-agent"\ndependencies = []\n',
    "uv.lock": "version = 1\npackage = []\n",
}


@pytest.fixture(params=["sha1", "sha256"])
def server(
    request: pytest.FixtureRequest,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server_limits: Path,
) -> Server:
    remote = Remote(tmp_path / "github", request.param)
    remote.commit("старое", {"docs/note": "до первой установки"})
    remote.commit("A", SUPPLY)
    monkeypatch.setattr(releases, "REMOTE", str(remote.path))
    return install(settings, remote, monkeypatch)


def install(settings: Settings, remote: Remote, monkeypatch: pytest.MonkeyPatch) -> Server:
    monkeypatch.setattr(releases, "sync", sync)

    async def checked(folder: Path, venv: Path, seconds: int, *args: str) -> str:
        return "2 passed in 0.1s" if "pytest" in args else ""

    monkeypatch.setattr(rehearsal, "run", checked)

    async def history() -> None:
        async with Database(settings.database, create=True) as db:
            await say(db, "Сохранить при обновлении")

    asyncio.run(history())
    # Как на действующем сервере, локальная история состоит из одного коммита.
    base = releases.initialize(settings.releases, remote.path, VERSION, offline=True)
    assert releases.git(settings.releases, "rev-parse", "--is-shallow-repository") == b"true\n"
    initialize(settings.home, base)
    result = Server(settings, remote, base)
    monkeypatch.setattr(rollout.Systemd, "run", Mock(side_effect=result.systemctl))
    monkeypatch.setattr(httpx2, "get", result.github)
    return result


def test_several_changes_one_decision(server: Server, run: Run) -> None:
    remote, home, root, base = server.remote, server.home, server.root, server.base
    assert "Обновлений нет" in run(server, "update", "--check")
    remote.commit("Разработчик", {BOT: "retry = 3\n", TEST: "def test_other(): assert 1\n"})
    target = remote.commit("Самоправка \x1b[2J", {PATH: NEW})
    shown = run(server, "update", "--check")
    assert base.key in shown and base.revision in shown and target in shown
    assert "CI прошёл · https://github.com/runs/7" in shown
    assert "Разработчик" in shown and "Самоправка" in shown and "\x1b" not in shown
    assert server.untouched() and len(list((root / "manifests").iterdir())) == 1

    assert "отменён" in run(server, "update", answer=lambda _: "")
    assert server.untouched()

    later = []

    def accept(prompt: str) -> str:
        # Новое слияние за время просмотра не подменяет показанную сборку.
        assert server.untouched()
        later.append(remote.commit("D", {BOT: "retry = 4\n"}))
        later.append(prompt)
        return "да"

    done = run(server, "update", answer=accept)
    build = releases.current(root)
    assert build.revision == target and build.parent == base.key and build.key != target
    assert build.key in later[1] and "Работает новая версия" in done
    assert "+retry = 3" in done and "{m:02}" in done and "retry = 4" not in done
    assert build.evidence["source"] == str(remote.path) and len(build.evidence["changes"]) == 2
    files = build.verify(root)
    assert files[BOT] == b"retry = 3\n" and files[PATH] == NEW.encode()
    assert server.gate == 1 and server.units.actions == ["stop", "start"]
    state = rollout.read(home)
    assert state.stage == "live" and state.recovery == base.key
    assert later[0] in run(server, "update", "--check")
    # Прежняя сборка остаётся доступной без GitHub.
    remote.path.rename(remote.path.with_name("offline"))
    server.units.active = 0
    assert "returned" in launcher.command(home, "recover", base.key)
    assert releases.current(root) == base and server.units.active


def test_failed_start_and_explicit_retry(server: Server, run: Run) -> None:
    target = server.remote.commit("B", {PATH: NEW})
    server.units.errors = iter(["dead"])
    with pytest.raises(SystemExit) as failure:
        run(server, "update", answer=lambda _: "да")
    assert failure.value.code == 1
    assert rollout.read(server.home).stage == "returned"
    assert releases.current(server.root) == server.base and server.units.active
    run(server, "update", answer=lambda _: "ДА")
    assert releases.current(server.root).revision == target
    assert len(rollout.read(server.home).entries) == 2


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("schema", "схема базы"),
        ("gate", "Программа переключения"),
        ("rules", "правила сборки"),
        ("local", "несведённая правка"),
        ("rewritten", "несведённая правка"),
        ("offline", "Последняя удачная сверка"),
        ("pending", "предыдущий переход"),
        ("stop", "аварийная остановка"),
        ("other", "Запущена другая сборка"),
        ("silent", "не подтвердила готовность"),
        ("dead", "не подтвердила готовность"),
        ("tests", "Сломан чат"),
        ("busy", "Уже идёт"),
        ("memory", "отложена, повторите позже"),
        ("terminal", "нужен терминал"),
    ],
)
def test_refused_before_stop(
    server: Server,
    run: Run,
    defect: str,
    message: str,
    server_limits: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    remote, home, root, base = server.remote, server.home, server.root, server.base
    other = (server_limits / "ganesha-heavy.lock").open("a")
    changes = {
        "schema": {"src/ganesha/schema.py": "VERSION = 2\n"},
        "gate": {"src/ganesha/rollout.py": "pass\n"},
        "rules": {"pyproject.toml": '[project]\nname = "other"\ndependencies = []\n'},
    }
    if defect == "rewritten":
        remote.git("checkout", "-q", "--orphan", "other")
        remote.commit("Другая история", {PATH: NEW})
        remote.git("branch", "-M", "main")
    else:
        remote.commit("B", changes.get(defect, {PATH: NEW}))
    state = rollout.read(home)
    if defect == "local":
        files = base.verify(root)
        tree, patch = releases.stage(root, base.revision, files, files | {BOT: b"local = 1\n"})
        rev = releases.git(root, "commit-tree", tree, "-p", base.revision, data=b"x").decode()
        local = replace(base, revision=rev.strip(), patch=patch)
        folder = local.folder(root)
        releases.materialize(folder, files)
        atomic_write(root / "manifests" / local.key, releases.encode(asdict(local)))
        rollout.save(root / "current", local.key.encode())
        rollout.Journal(local.key).write(home)
        server.base = local
    elif defect == "offline":
        remote.path.rename(remote.path.with_name("offline"))
    elif defect == "pending":
        state.latest = "a" * 64
        state.entries[state.latest] = {"stage": "queued", "base": base.key, "id": "x"}
        state.write(home)
    elif defect == "stop":
        (home / "manager/STOP").touch()
    elif defect == "other":
        server.units.answered("b" * 64)
        assert "Запущена другая сборка" in launcher.show(home, rollout.Systemd(home))
    elif defect == "silent":
        server.units.active += 1
    elif defect == "dead":
        server.units.active = 0
    elif defect == "tests":
        monkeypatch.setattr(rehearsal, "run", Mock(side_effect=Invalid("Сломан чат")))
    elif defect == "busy":
        fcntl.flock(other, fcntl.LOCK_EX)
    elif defect == "memory":
        (server_limits / "meminfo").write_text("MemAvailable: 1000000 kB\n")
    if defect in ("busy", "memory"):
        # Отказ приходит до загрузки зависимостей.
        monkeypatch.setattr(releases, "sync", Mock(side_effect=AssertionError("Рано")))
    ask = Mock(side_effect=AssertionError("Нечего подтверждать"))
    monkeypatch.setattr(update, "READY", 0)
    if defect not in ("tests", "terminal", "busy", "memory"):
        with pytest.raises(SystemExit) as failure:
            run(server, "update", "--check")
        output = capsys.readouterr()
        assert failure.value.code == 1 and message in output.err
        assert "Подготовить и выпустить" not in output.out
    with pytest.raises(SystemExit) as failure:
        run(server, "update", answer=None if defect == "terminal" else ask)
    assert failure.value.code == 1 and message in capsys.readouterr().err
    ask.assert_not_called()
    if defect in ("busy", "memory"):
        assert "Подготовить и выпустить" in run(server, "update", "--check")
    other.close()
    if defect == "pending":
        rollout.Journal(base.key).write(home)
    assert server.untouched()
    assert not [p for p in (root / "builds").iterdir() if len(p.name) != 64]


@pytest.mark.parametrize(
    ("code", "changes", "message"),
    [
        (200, {"status": "in_progress", "conclusion": None}, "CI ещё выполняется"),
        (200, {"status": "completed", "conclusion": "failure"}, "CI не прошёл"),
        (200, {"event": "pull_request"}, "нет запуска CI"),
        (200, {"head_branch": "fix"}, "нет запуска CI"),
        (200, {"head_sha": "a" * 64}, "нет запуска CI"),
        (200, {"path": ".github/workflows/other.yml"}, "нет запуска CI"),
        (403, {}, "Результат CI неизвестен"),
    ],
)
def test_requires_ci_of_exact_commit(
    server: Server,
    run: Run,
    code: int,
    changes: dict[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server.remote.commit("B", {PATH: NEW})
    server.answer = code, changes
    monkeypatch.setattr(rehearsal, "run", Mock(side_effect=AssertionError("Рано проверять код")))
    ask = Mock()
    for args, answer in ((("--check",), None), ((), ask)):
        with pytest.raises(SystemExit) as failure:
            run(server, "update", *args, answer=answer)
        assert failure.value.code == 1 and message in capsys.readouterr().err
    ask.assert_not_called()
    assert server.untouched()


def test_first_transition_from_old_service(
    server: Server,
    run: Run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Старый переключатель принял бы любую сборку. Владелец сначала ставит новый."""
    home, gate = server.home, server.home / "manager/gate.pyz"
    with zipfile.ZipFile(gate, "w") as archive:
        archive.writestr("ganesha/rollout.py", "old = True\n")
    target = server.remote.commit("B", {PATH: NEW})
    with pytest.raises(SystemExit):
        run(server, "update", answer=lambda _: "да")
    assert "Программа переключения" in capsys.readouterr().err and server.untouched()

    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "units"))
    launcher.command(home, "stop")
    launcher.command(home, "install")
    launcher.command(home, "start")
    assert releases.current(server.root) == server.base and server.units.active
    run(server, "update", answer=lambda _: "да")
    assert releases.current(server.root).revision == target


def test_waits_for_started_service(
    server: Server, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = server.remote.commit("B", {PATH: NEW})
    server.units.active += 1  # Новый процесс. Квитанция пока от прежнего.
    pause = Mock(side_effect=lambda _: server.units.answered(server.base.key))
    monkeypatch.setattr(update, "time", Mock(monotonic=lambda: 0, sleep=pause))
    run(server, "update", answer=lambda _: "да")
    pause.assert_called_once()
    assert releases.current(server.root).revision == target


def test_binary_change_is_shown_in_full(server: Server, run: Run) -> None:
    (server.remote.path / "tests/sample.bin").write_bytes(bytes(range(256)))
    server.remote.commit("Образец", {})
    shown = run(server, "update", answer=lambda _: "нет")
    assert "GIT binary patch" in shown and "Binary files" not in shown


async def test_cancelled_step_waits_for_its_thread() -> None:
    """Временную папку удаляют только после потока, который в неё пишет."""
    started, done = asyncio.Event(), []
    loop = asyncio.get_running_loop()

    def work(cancelled: Event) -> None:
        loop.call_soon_threadsafe(started.set)
        assert cancelled.wait(5)
        done.append(True)

    task = asyncio.create_task(update.threaded(work))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert done


def test_documents_do_not_restart(server: Server, run: Run) -> None:
    server.remote.commit("Документы", {"docs/note": "новое"})
    ask = Mock()
    assert "Перезапуск не нужен" in run(server, "update", answer=ask)
    ask.assert_not_called()
    assert server.untouched()

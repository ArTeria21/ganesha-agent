"""Общий предел тяжёлой работы. Процессы настоящие, systemd-run и bubblewrap на подменах."""

import asyncio
import fcntl
import json
import os
import sys
from pathlib import Path

import pytest

from ganesha import codex_cli, isolation, limits, rehearsal
from ganesha.releases import Invalid


@pytest.fixture(autouse=True)
def server(server_limits: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(isolation, "check", lambda code, venv: ["/usr/bin/env"])
    return server_limits


async def check(folder: Path, code: str, seconds: int = 5) -> str:
    return await rehearsal.run(folder, folder, seconds, sys.executable, "-c", code)


async def test_whole_check_is_limited(tmp_path: Path, server: Path) -> None:
    shown = await check(tmp_path, "import os,json;print(json.dumps(dict(os.environ)))")
    # Вывод чистый, путь к сеансу systemd до проверяемого кода не дошёл.
    assert not {"XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "HOME"} & set(json.loads(shown))
    assert str(server) not in shown
    # Один запуск systemd-run на проверку, предел сверяется в нём же.
    (scope,) = [json.loads(line) for line in (server / "scopes").read_text().splitlines()]
    assert {"--user", "--scope", "--quiet", "--collect"} <= set(scope)
    assert {
        "--property=CPUQuota=100%",
        "--property=MemoryMax=2G",
        "--property=MemorySwapMax=0",
        "--property=TasksMax=256",
    } <= set(scope)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("memory", "доступно 2.9 ГиБ"),
        ("session", "недоступно"),
        ("program", "недоступно"),
        ("refused", "недоступно"),
        ("memory.max", "недоступно"),
        ("memory.swap.max", "недоступно"),
        ("cpu.max", "недоступно"),
        ("pids.max", "недоступно"),
        ("controller", "недоступно"),
        ("busy", "Уже идёт"),
    ],
)
async def test_no_start_without_limits(
    tmp_path: Path, server: Path, monkeypatch: pytest.MonkeyPatch, defect: str, message: str
) -> None:
    started, saved = tmp_path / "started", ""
    scope = server / "cgroup/app.slice/run-test.scope"
    code = f"open({str(started)!r},'w')"
    with (server / "ganesha-heavy.lock").open("a") as other, monkeypatch.context() as patch:
        if defect == "memory":
            patch.setattr(limits, "MEMINFO", tmp_path / "meminfo")
            (tmp_path / "meminfo").write_text("MemAvailable: 3040000 kB\n")
        elif defect == "session":
            patch.delenv(limits.SESSION)
        elif defect == "program":
            patch.setattr(limits, "SCOPE", ("/missing/systemd-run", *limits.SCOPE[1:]))
        elif defect == "refused":
            patch.setattr(limits, "SCOPE", ("/usr/bin/false", *limits.SCOPE[1:]))
        elif defect == "controller":
            (scope / "cpu.max").rename(tmp_path / "cpu.max")
        elif defect == "busy":
            fcntl.flock(other, fcntl.LOCK_EX)
        else:  # systemd-run завершился успешно, но рабочий scope остался без этого предела.
            saved = (scope / defect).read_text()
            (scope / defect).write_text("max\n")
        with pytest.raises(Invalid, match=message):
            await check(tmp_path, code)
        assert not started.exists()
    # После устранения причины та же проверка проходит без дополнительных действий.
    if defect == "controller":
        (tmp_path / "cpu.max").rename(scope / "cpu.max")
    elif saved:
        (scope / defect).write_text(saved)
    await check(tmp_path, code)
    assert started.exists()


async def test_second_run_waits_for_owner_and_cancel_frees_server(tmp_path: Path) -> None:
    pid = tmp_path / "pid"
    code = f"import os,time;open({str(pid)!r},'w').write(str(os.getpid()));time.sleep(30)"
    first = asyncio.create_task(check(tmp_path, code, 30))
    async with asyncio.timeout(5):
        while not pid.exists() or not pid.read_text():  # noqa: ASYNC110 — ждём чужой процесс
            await asyncio.sleep(0.01)
    with pytest.raises(Invalid, match="Уже идёт"):
        await check(tmp_path, "")
    os.kill(int(pid.read_text()), 0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert not codex_cli.alive(int(pid.read_text()))
    await check(tmp_path, "")


async def test_steps_of_one_work_share_place(tmp_path: Path, server: Path) -> None:
    with limits.heavy():
        await check(tmp_path, "")
        await check(tmp_path, "")
        # Между шагами место не освобождается, а запас памяти сверяется перед каждым.
        with (
            (server / "ganesha-heavy.lock").open("a") as other,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (server / "meminfo").write_text("MemAvailable: 1000000 kB\n")
        with pytest.raises(Invalid, match="отложена"):
            await check(tmp_path, "")


async def test_killed_or_slow_check_is_explicit(tmp_path: Path) -> None:
    for code in ("import os;os.kill(os.getpid(),9)", "raise SystemExit(137)"):
        with pytest.raises(Invalid, match="не хватило 2 ГиБ"):
            await check(tmp_path, code)
    with pytest.raises(Invalid, match="Время проверки истекло"):
        await check(tmp_path, "import time;time.sleep(30)", 1)
    with pytest.raises(Invalid) as failure:
        await check(tmp_path, "raise SystemExit(2)")
    assert "памяти" not in str(failure.value)
    await check(tmp_path, "")

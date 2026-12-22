"""Предел нагрузки. Проверки сборки и самосовершенствование не должны мешать службе на том же сервере."""

import asyncio
import fcntl
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path

from .releases import Invalid, require

# Замеры на Ubuntu 24.04. mypy занимает 1,64 ГиБ, uv внутри Codex не стартует со 128 задачами.
SCOPE = (
    "/usr/bin/systemd-run",
    "--user",
    "--scope",
    "--quiet",
    "--collect",
    "--description=Ganesha heavy work",
    "--property=CPUQuota=100%",
    "--property=MemoryMax=2G",
    "--property=MemorySwapMax=0",
    "--property=TasksMax=256",
    "--",
)
APPLIED = ("2147483648", "0", "100000 100000", "256")
CGROUP = ("/proc/self/cgroup", "/sys/fs/cgroup")
READY = "ganesha: limited"
# Без нужного контроллера systemd не сообщит об ошибке. Поэтому процесс уже в рабочем scope
# сверяет свои пределы и только затем заменяет себя командой.
ENTER = """
import os,sys
own,root,ready,*limits=sys.argv[1:8]
folder=root+open(own).read().strip().partition('::')[2]
names='memory.max','memory.swap.max','cpu.max','pids.max'
if [open(f'{folder}/{name}').read().strip() for name in names]!=limits: sys.exit(1)
print(ready,flush=True)
os.execv(sys.argv[8],sys.argv[8:])
"""
MEMINFO = Path("/proc/meminfo")
NEEDED = 3  # ГиБ. Два на саму работу, один остаётся службе и соседям.
SESSION = "XDG_RUNTIME_DIR"
UNAVAILABLE = (
    "Ограничение нагрузки через systemd --user недоступно, без него тяжёлая работа не запускается. "
    "См. docs/operations.md, раздел «Предел нагрузки»"
)
KILLED = "Процесс принудительно остановлен. Вероятно, не хватило 2 ГиБ памяти."
HELD = ContextVar("heavy", default=False)


def runtime() -> Path:
    folder = os.environ.get(SESSION, "")
    require(folder and Path(folder).is_dir(), UNAVAILABLE)
    return Path(folder)


def spare() -> None:
    found = re.search(r"^MemAvailable:\s+(\d+) kB$", MEMINFO.read_text(), re.MULTILINE)
    free = int(found[1]) / (1 << 20) if found else 0
    require(
        free >= NEEDED,
        f"На сервере доступно {free:.1f} ГиБ памяти, для тяжёлой работы нужно {NEEDED}. "
        "Она отложена, повторите позже",
    )


@contextmanager
def heavy() -> Iterator[None]:
    """Одна тяжёлая работа на пользователя сервера. Шаги внутри неё замок повторно не берут."""
    if HELD.get():
        spare()
        yield
        return
    with (runtime() / "ganesha-heavy.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Invalid(
                "Уже идёт проверка обновления или самосовершенствование. "
                "Вторая тяжёлая работа отложена, повторите позже"
            ) from exc
        spare()
        HELD.set(True)
        try:
            yield
        finally:
            HELD.set(False)


def limited(command: list[str]) -> list[str]:
    """Та же команда с пределами на неё и всех потомков. Сеанс systemd внутрь не передаётся."""
    env = "/usr/bin/env"
    outside = [env, f"{SESSION}={runtime()}", *SCOPE]
    inside = [env, "-u", SESSION, sys.executable, "-IBS", "-c", ENTER, *CGROUP, READY, *APPLIED]
    return [*outside, *inside, *command]


async def entered(process: asyncio.subprocess.Process) -> None:
    """Дождаться сверки в рабочем scope. До неё команда не запущена."""
    assert process.stdout
    with suppress(TimeoutError):
        async with asyncio.timeout(15):
            while line := await process.stdout.readline():
                if line.decode(errors="replace").strip() == READY:
                    return
    raise Invalid(UNAVAILABLE)


def killed(code: int | None) -> bool:
    """Прямой сигнал процессу или код 128+N, которым bubblewrap передаёт сигнал потомка."""
    return code is not None and (code < 0 or code > 128)

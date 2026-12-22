"""Однократный переход между проверенными сборками. Запускается вне окружения Ganesha."""

import fcntl
import json
import os
import subprocess
import time
import zipfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from . import releases, snapshots
from .files import atomic_write, checksum, read_regular
from .releases import Build, Invalid, Sources, encode, require

WAIT = 300
PENDING = {"queued", "pausing", "testing", "returning"}
RESULT = {
    "live": "Работает новая версия",
    "rejected": "Выпуск отклонён",
    "failed": "Выпуск отменён до переключения",
    "returned": "Прежняя версия ответила после возврата",
    "manual": "Нужна ручная проверка на сервере. См. ganesha service status",
}


def save(path: Path, data: bytes) -> None:
    atomic_write(path, data, previous=checksum(path) if path.exists() else None)


@contextmanager
def locked(home: Path) -> Iterator[None]:
    with (home / "manager/lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@dataclass
class Journal:
    stable: str
    latest: str = ""
    entries: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def last(self) -> dict[str, str]:
        return self.entries[self.latest] if self.latest else {}

    @property
    def stage(self) -> str:
        return self.last.get("stage", "initial")

    @property
    def recovery(self) -> str:
        if self.stage == "manual":
            return self.stable
        current = self.entries.get(self.stable)
        if self.stage not in PENDING and current and current["stage"] == "live":
            return current["base"]
        return ""

    def write(self, home: Path, stage: str = "", reason: str = "") -> None:
        if stage:
            self.last["stage"] = stage
        if reason:
            self.last["reason"] = reason
        save(home / "manager/journal.json", encode(asdict(self)))

    def outcome(self, key: str) -> str:
        entry = self.entries[key]
        return "\n".join(
            filter(
                None,
                (
                    RESULT.get(entry["stage"], "Выпуск ещё не завершён") + ".",
                    f"Сборка {key} · исходная {entry['base']}",
                    entry.get("reason"),
                ),
            )
        )


def read(home: Path) -> Journal:
    return Journal(**json.loads(read_regular(home / "manager/journal.json", 8 << 20)))


def allowed(home: Path) -> None:
    snapshots.reviewed(home)
    require(not (home / "manager/STOP").exists(), "Включена аварийная остановка")


def matches(home: Path, files: Sources) -> bool:
    """Установленный переключатель собран из тех же модулей, что лежат в сборке."""
    with zipfile.ZipFile(home / "manager/gate.pyz") as gate:
        modules = [name for name in gate.namelist() if name.count("/") and "__" not in name]
        return all(gate.read(name) == files.get("src/" + name) for name in modules)


def admit(home: Path, build: Build) -> None:
    """Под замком журнала. Переключатель могли переустановить между показом и решением."""
    files = releases.released(home / "releases", build)
    require(matches(home, files), "Программа переключения отличается от версии в сборке")


def decide(home: Path, base: str, key: str, job: int, approved: bool) -> None:
    """Вызывается только обработчиком явного решения владельца на показанную сборку."""
    with locked(home):
        allowed(home)
        state = read(home)
        if key in state.entries:
            return
        require(state.stage not in PENDING | {"manual"}, "Сначала завершите предыдущий переход")
        require(state.stable == base, "Исходная сборка изменилась")
        candidate = releases.load(home / "releases", key)
        require(candidate.parent == base, "Нужна новая проверенная сборка")
        if approved:
            admit(home, candidate)
        state.latest = key
        state.entries[key] = {"id": uuid4().hex, "base": base, "job": str(job)}
        state.write(home, "queued" if approved else "rejected")


def abandon(home: Path, key: str) -> Journal:
    # Не оставляем разрешённый отложенный запуск после отказа systemd.
    with locked(home):
        state = read(home)
        if state.latest == key and state.stage == "queued":
            state.write(home, "failed", "Не удалось запустить службу выпуска")
        return state


class Systemd:
    def __init__(self, home: Path):
        name = "ganesha-" + sha256(os.fsencode(home)).hexdigest()[:12]
        self.app = name + ".service"
        self.gate = name + "-gate.service"

    def run(self, *args: str, check: bool = True, timeout: int = 90) -> str:
        try:
            proc = subprocess.run(
                ["/usr/bin/systemctl", "--user", *args],
                check=False,
                stdin=-3,
                capture_output=True,
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise Invalid("Нет ответа systemd --user") from exc
        require(
            not check or proc.returncode == 0,
            f"Не удалось выполнить systemctl --user {args[0]}. См. journalctl --user -u {self.gate} -u {self.app}",
        )
        return proc.stdout.decode().strip()

    def pid(self) -> int:
        return int(self.run("show", "-p", "MainPID", "--value", self.app) or "0")


def select(home: Path, state: Journal, build: Build) -> None:
    pointer = home / "releases/current"
    key = read_regular(pointer, 64).decode()
    require(key in (state.latest, state.stable), "Неизвестная версия указателя")
    if key != build.key:
        atomic_write(pointer, build.key.encode(), previous=sha256(key.encode()).hexdigest())


def challenge(state: Journal, build: Build, pid: int) -> bytes:
    return encode(
        {
            "nonce": state.last["nonce"],
            "key": build.key,
            "pid": pid,
            "revision": build.revision,
            "schema": build.schema,
        }
    )


def launch(home: Path) -> None:
    """ExecStart не выполняет вторую попытку неподтверждённого запуска."""
    allowed(home)
    state = read(home)
    require(state.stage not in {"manual", "pausing"}, "Нужна сверка состояния выпуска")
    key = state.latest if state.stage == "testing" else state.stable
    require(releases.current(home / "releases").key == key, "Указатель не согласован с журналом")
    if state.stage in ("testing", "returning"):
        try:
            atomic_write(home / "manager" / state.last["nonce"], str(os.getpid()).encode())
        except FileExistsError:
            return
    releases.launch(home / "releases")


def ready(home: Path, build: Build) -> None:
    """Процесс уже владеет базой. До подтверждения вход и внешние вызовы закрыты."""
    allowed(home)
    state = read(home)
    if state.stage in ("testing", "returning"):
        nonce = state.last["nonce"]
        lease = home / "manager" / nonce
        require(
            read_regular(lease, 32).decode() == str(os.getpid()), "Запустите версию через службу"
        )
        atomic_write(lease.with_suffix(".ready"), challenge(state, build, os.getpid()))
        deadline = time.monotonic() + WAIT
        while True:
            allowed(home)
            state = read(home)
            if state.stage not in PENDING or state.last["nonce"] != nonce:
                break
            require(time.monotonic() < deadline, "Нет подтверждения от службы выпуска")
            time.sleep(0.1)
    require(
        state.stage not in {"manual", "testing", "returning", "pausing"}
        and state.stable == build.key,
        "Сборка не подтверждена",
    )


def confirm(home: Path, state: Journal, service: Systemd, build: Build, stage: str) -> None:
    """Проверить ответ именно нового MainPID, а не только состояние unit или указателя."""
    state.last["nonce"] = uuid4().hex
    state.write(home, stage)
    select(home, state, build)
    if stage == "returning":
        service.run("reset-failed", service.app, check=False)
    allowed(home)
    service.run("start", service.app)
    pid = service.pid()
    reply = home / "manager" / (state.last["nonce"] + ".ready")
    deadline = time.monotonic() + WAIT
    while not reply.exists():
        allowed(home)
        require(
            pid and service.pid() == pid and time.monotonic() < deadline,
            "Запущенная версия не ответила на локальную проверку",
        )
        time.sleep(0.5)
    require(
        read_regular(reply, 1024) == challenge(state, build, pid)
        and pid > 0
        and service.pid() == pid
        and releases.current(home / "releases") == build,
        "Неверная квитанция готовности или сменилась версия",
    )
    allowed(home)
    state.stable = build.key
    state.write(home, "live" if stage == "testing" else "returned")


def preflight(home: Path, state: Journal) -> Build:
    root = home / "releases"
    base = releases.current(root)
    target = releases.load(root, state.latest)
    require(
        base.key == target.parent == state.stable == state.last["base"]
        and base.schema == target.schema,
        "Версия или схема изменилась после проверки",
    )
    # Решение могла записать прежняя версия, ещё предлагавшая локальный опыт.
    admit(home, target)
    base.verify(root)
    target.verify(root)
    with closing(snapshots.connect(home)) as db:
        snapshots.inspect(db, base.schema)
        snapshots.capacity(home, home, db)
    return target


def reason(exc: Exception) -> str:
    return str(exc) if isinstance(exc, Invalid) else f"Ошибка проверки · {type(exc).__name__}"


def revert(home: Path, state: Journal, service: Systemd, why: str) -> None:
    # Не трогаем работающую БД. Перезапуск прежней версии разрешён один раз.
    try:
        service.run("stop", service.app)
        allowed(home)
        base = releases.load(home / "releases", state.stable)
        base.verify(home / "releases")
        with snapshots.stopped(home), closing(snapshots.connect(home)) as db:
            snapshots.inspect(db, base.schema)
        state.last["reason"] = why
        confirm(home, state, service, base, "returning")
    except Exception as exc:  # noqa: BLE001 — граница перехода, любой сбой требует сверки
        state = read(home)
        if state.stage == "returned":
            return
        state.write(home, "manual", why + ". Возврат прерван. " + reason(exc))
        service.run("stop", service.app)


def apply(home: Path, service: Systemd) -> None:
    """Один и тот же oneshot при загрузке, запросе выпуска и после обрыва."""
    with locked(home):
        allowed(home)
        state = read(home)
        if state.stage == "returning":
            state.write(home, "manual", "Проверка возврата прервана")
        if state.stage == "manual":
            service.run("stop", service.app)
            raise Invalid(state.outcome(state.latest))
        if state.stage in ("pausing", "testing"):
            revert(home, state, service, state.last.get("reason", "Выпуск прерван"))
            return
        if state.stage == "queued":
            try:
                target = preflight(home, state)
            except Exception as exc:  # noqa: BLE001 — граница перехода, любой сбой требует сверки
                state.write(home, "failed", reason(exc))
            else:
                allowed(home)
                state.write(home, "pausing")
                try:
                    service.run("stop", service.app)
                    allowed(home)
                    with snapshots.stopped(home):
                        snapshots.create(
                            home, home / "backups" / state.last["id"], target.schema, state.stable
                        )
                    confirm(home, state, service, target, "testing")
                except Exception as exc:  # noqa: BLE001 — граница перехода, любой сбой требует сверки
                    # Подтверждение могло попасть на диск до сбоя fsync.
                    state = read(home)
                    if state.stage not in ("live", "returned"):
                        revert(home, state, service, reason(exc))
                return
        require(
            releases.current(home / "releases").key == state.stable,
            "Рабочая версия не совпадает с журналом",
        )
        allowed(home)
        service.run("start", service.app)

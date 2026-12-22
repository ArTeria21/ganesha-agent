"""Установка владельцем независимого переключателя. Только файлы этой установки."""

import json
import os
import sys
import zipfile
from contextlib import closing, suppress
from io import BytesIO
from pathlib import Path
from typing import Any

from . import releases, rollout, snapshots
from .files import atomic_write
from .releases import Invalid, require
from .rollout import Systemd, locked, read, save


def package() -> bytes:
    # Не зависит от импортируемости кандидата, его окружения или пользовательского PYTHONPATH.
    body = BytesIO()
    with zipfile.ZipFile(body, "w") as archive:
        archive.writestr("__main__.py", "from ganesha.launcher import main\nmain()\n")
        archive.writestr("ganesha/__init__.py", "")
        for name in ("launcher", "rollout", "snapshots", "files", "releases"):
            archive.write(Path(__file__).with_name(name + ".py"), f"ganesha/{name}.py")
    return body.getvalue()


def units(home: Path, service: Systemd) -> dict[str, str]:
    python = Path(sys.executable).resolve()
    for path in (home, python, Path.home()):
        require(
            not any(c in str(path) for c in '%"$\\\n\r\t:') and str(path).isprintable(),
            "Выберите обычный путь к данным и Python без управляющих символов",
        )
    prefix = f"""[Unit]
Description=Ganesha {service.app}
ConditionPathExists=!{home}/manager/STOP
"""
    common = f"""
[Service]
WorkingDirectory={home}
UMask=0077
Environment="PATH=/usr/local/bin:/usr/bin:/bin:{Path.home()}/.local/bin"
KillMode=control-group
TimeoutStopSec=45
ExecStart="{python}" -IB "{home}/manager/gate.pyz" """
    return {
        service.app: prefix
        + "StartLimitIntervalSec=300\nStartLimitBurst=3\n"
        + common
        + """serve
Type=exec
Restart=on-failure
RestartSec=5
""",
        service.gate: prefix
        + "StartLimitIntervalSec=0\n"
        + common
        + """apply
Type=oneshot
TimeoutStartSec=1200

[Install]
WantedBy=default.target
""",
    }


def unit_folder() -> Path:
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd/user"


def install(home: Path, service: Systemd) -> None:
    require(sys.platform == "linux", "Для службы нужен Linux с systemd --user")
    definitions = units(home, service)
    manager = home / "manager"
    for folder in (manager, home / "backups"):
        folder.mkdir(exist_ok=True, mode=0o700)
        require(
            not folder.is_symlink() and not folder.stat().st_mode & 0o077,
            "Нужны приватные каталоги управления и копий",
        )
    with locked(home), snapshots.stopped(home):
        root = home / "releases"
        build = releases.current(root)
        build.verify(root)
        with closing(snapshots.connect(home)) as db:
            snapshots.inspect(db, build.schema)
        if (manager / "journal.json").exists():
            state = read(home)
            require(
                state.stable == build.key and state.stage not in rollout.PENDING | {"manual"},
                "Сначала завершите переход",
            )
        else:
            rollout.Journal(build.key).write(home)
        path = unit_folder()
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name, body in definitions.items():
            dest = path / name
            require(
                not dest.exists()
                or dest.read_text().startswith(f"[Unit]\nDescription=Ganesha {service.app}\n"),
                "Занято имя службы",
            )
            save(dest, body.encode())
        save(manager / "gate.pyz", package())
        service.run("daemon-reload")
        service.run("enable", service.gate)


def receipt(home: Path, service: Systemd) -> dict[str, Any]:
    """Что ответил текущий MainPID. Пусто, если он не запущен или ещё открывает базу."""
    health = home / "manager/running.json"
    pid = service.pid()
    last: dict[str, Any] = json.loads(health.read_text()) if pid and health.exists() else {}
    return last if last.get("pid") == pid else {}


def show(home: Path, service: Systemd) -> str:
    state = read(home)
    revision = "ревизия недоступна"
    try:
        pointer = releases.current(home / "releases").key
        revision = releases.load(home / "releases", state.stable).revision
    except (OSError, Invalid, ValueError, TypeError):
        pointer = "указатель или манифест недоступен"
    lines = [
        f"Подтверждена {state.stable} · Git {revision}",
        "На диске " + pointer,
        "Стадия " + state.stage,
        f"Журнал · journalctl --user -u {service.app} -u {service.gate}",
    ]
    if state.latest:
        lines.extend([state.outcome(state.latest), "Переход " + state.last["id"]])
    if (home / "manager/STOP").exists():
        lines.append("Аварийный стоп. Возобновить локально через ganesha service start.")
    if key := state.recovery:
        hint = (
            "Проверьте сборку и данные. Для возврата"
            if state.stage == "manual"
            else "При сбое можно вернуться"
        )
        lines.append(f"{hint} · ganesha service recover {key}")
    try:
        lines.append(service.run("show", "-p", "ActiveState,MainPID,Result", service.app))
        if service.pid():
            last = receipt(home, service)
            if last and last["build"] != state.stable:
                lines.append(
                    f"Запущена другая сборка {last['build']}. "
                    "Для запуска подтверждённой · ganesha service restart."
                )
            elif last:
                lines.append(
                    "Локальная проба прошла. "
                    + (
                        "Бот подтвердил вход."
                        if last["telegram"]
                        else "Ожидаем подключения Telegram."
                    )
                )
            else:
                lines.append("Ждём подтверждения локальной готовности.")
    except Invalid:
        lines.append("Нет связи с systemd --user")
    return "\n".join(lines)


def stop(home: Path, service: Systemd) -> None:
    flag = home / "manager/STOP"
    persisted = True
    try:
        with suppress(FileExistsError):
            atomic_write(flag, b"")
    except OSError:
        persisted = False
    service.run("stop", service.gate, service.app)
    require(
        persisted, "Служба остановлена, но запрет перезапуска не записан. Проверьте место и права."
    )
    with locked(home):
        state = read(home)
        if state.stage == "queued":
            state.write(home, "failed", "Аварийная остановка владельцем")


def command(home: Path, action: str, key: str = "") -> str:
    service = Systemd(home)
    if action == "install":
        install(home, service)
        return "Установлен запуск через systemd --user. Для старта · ganesha service start."
    require(
        action in ("status", "stop", "start", "restart", "remove", "recover"),
        "Проверьте команду управления службой",
    )
    if action == "status":
        return show(home, service)
    if action in ("stop", "restart", "remove"):
        stop(home, service)
        if action == "remove":
            require(
                read(home).stage not in rollout.PENDING | {"manual"},
                "Сначала завершите возврат прежней версии. См. ganesha service status.",
            )
            service.run("disable", service.gate)
            for name in (service.app, service.gate):
                (unit_folder() / name).unlink(missing_ok=True)
            service.run("daemon-reload")
            (home / "manager/gate.pyz").unlink(missing_ok=True)
            return "Служба удалена. Данные и журнал сохранены."
        if action == "stop":
            return "Включена аварийная остановка. Для запуска · ganesha service start."
    with locked(home):
        state = read(home)
        require((home / "manager/gate.pyz").is_file(), "Сначала установите службу")
        if action == "recover":
            require(
                key and key == state.recovery,
                "Укажите сборку для возврата из ganesha service status",
            )
            if state.stage != "manual":
                state.latest, state.stable = state.stable, key
            state.write(home, "pausing", "Возврат по команде владельца")
        else:
            require(state.stage != "manual", "Нужна ручная проверка. См. ganesha service status.")
        (home / "manager/STOP").unlink(missing_ok=True)
        service.run("reset-failed", service.gate, service.app, check=False)
    service.run("start", service.gate, timeout=1220)
    return show(home, service)


def main() -> None:
    home = Path(sys.argv[0]).resolve().parents[1]
    try:
        if sys.argv[1] == "serve":
            rollout.launch(home)
        elif sys.argv[1] == "apply":
            rollout.apply(home, Systemd(home))
            state = read(home)
            print(
                json.dumps(
                    {"stage": state.stage, "stable": state.stable, "candidate": state.latest}
                )
            )
            if state.stage == "manual":
                raise Invalid(state.outcome(state.latest))
        else:
            print(command(home, sys.argv[1], *sys.argv[2:]))
    except Exception as exc:  # noqa: BLE001 — не писать параметры службы в журнал
        sys.exit(rollout.reason(exc))

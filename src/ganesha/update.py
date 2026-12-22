"""Обновление службы из общей main. Запускает и подтверждает владелец в своём терминале."""

import asyncio
import signal
import sys
import tempfile
import time
from contextlib import suppress
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import httpx2

from . import launcher, limits, rehearsal, releases, rollout
from .releases import MAIN, Build, Invalid, Sources, require
from .terminal import printable

READY = 60
WORKFLOW = ".github/workflows/ci.yml"
RUNS = "https://api.github.com/repos/ArTeria21/ganesha-agent/actions/workflows/ci.yml/runs"
HELP = "Порядок для этого случая · docs/operations.md, раздел «Обновление из GitHub»."


def fetch(root: Path) -> str:
    """Только ветка main фиксированного репозитория. Рабочие файлы и чужой checkout не читаем."""
    stamp = root / "checked"
    try:
        releases.git(
            root,
            "fetch",
            "--no-tags",
            "--no-recurse-submodules",
            "--no-write-fetch-head",
            "--no-auto-maintenance",
            "--depth=2147483647",  # Первый импорт содержит один коммит. Это значение Git для полной истории.
            releases.REMOTE,
            "+refs/heads/main:" + MAIN,
        )
    except Invalid as exc:
        seen = "ещё не было"
        if stamp.exists():
            seen = f"{datetime.fromtimestamp(stamp.stat().st_mtime).astimezone():%d.%m.%Y %H:%M %Z}"
        raise Invalid(
            "Не удалось получить main с GitHub. Есть ли обновления, неизвестно. "
            f"Последняя удачная сверка · {seen}"
        ) from exc
    stamp.touch(mode=0o600)
    return releases.git(root, "rev-parse", "--verify", MAIN + "^{commit}").decode().strip()


def ci(revision: str) -> int:
    """Успешный запуск на push именно этого коммита в main. Проверка из PR его не заменяет."""
    expected = (revision, "main", "push", WORKFLOW)
    try:
        reply = httpx2.get(
            RUNS, params={"head_sha": revision, "branch": "main", "event": "push"}, timeout=15
        )
        reply.raise_for_status()
        runs = [
            run
            for run in reply.json()["workflow_runs"]
            if (run["head_sha"], run["head_branch"], run["event"], run["path"].partition("@")[0])
            == expected
        ]
    except (httpx2.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise Invalid(
            "Результат CI неизвестен, GitHub API недоступен или исчерпан лимит запросов. "
            "Повторите позже"
        ) from exc
    require(
        runs,
        "Для этого коммита main нет запуска CI. Повторите через минуту, затем проверьте Actions",
    )
    last = max(runs, key=lambda run: run["id"])
    link = printable(last["html_url"])
    require(last["status"] == "completed", f"CI ещё выполняется ({link}). Повторите позже")
    require(
        last["conclusion"] == "success",
        f"CI не прошёл ({link}). Исправьте main через новый PR. При сбое самого GitHub "
        "перезапустите проверку там же",
    )
    print(f"CI прошёл · {link}")
    return int(last["id"])


def obstacles(home: Path, old: Sources, new: Sources) -> list[str]:
    """Что нельзя сменить обычным переходом. Проверяем до подготовки и остановки службы."""
    found = []
    if not rollout.matches(home, new):
        found.append("Программа переключения отличается от версии в main.")
    schema = "src/ganesha/schema.py"
    if old.get(schema) != new.get(schema):
        found.append("Меняется схема базы.")
    try:
        releases.dependencies(old, new)
    except Invalid as exc:
        found.append(f"{exc}.")
    return found


def confirmed(home: Path, service: rollout.Systemd, key: str) -> None:
    """После service start процесс ещё открывает базу, поэтому ждём ответа текущего MainPID."""
    deadline = time.monotonic() + READY
    while not (last := launcher.receipt(home, service)):
        require(
            time.monotonic() < deadline,
            "Рабочая версия не запущена или не подтвердила готовность. См. ganesha service status",
        )
        time.sleep(0.5)
    require(
        last["build"] == key,
        f"Запущена другая сборка {last['build']}. Выполните ganesha service restart",
    )


def prepare(
    root: Path, base: Build, target: str, files: Sources, changes: list[str], run: int
) -> Build:
    patch = releases.diff(root, base.revision, target, 4_000_000)
    runtime = releases.runtime_id(files)
    with limits.heavy(), tempfile.TemporaryDirectory(dir=root / "builds") as tmp:
        folder = Path(tmp)
        releases.materialize(folder, files)
        env = releases.sync(root, folder, runtime, offline=False)
        passed = asyncio.run(rehearsal.quality(folder, root / "envs" / runtime))
        build = Build(
            target,
            base.key,
            releases.content(files),
            sha256(files["uv.lock"]).hexdigest(),
            runtime,
            env,
            base.schema,
            {
                "source": releases.REMOTE,
                "checked": datetime.now(UTC).isoformat(),
                "changes": changes,
                "checks": {"ruff": "passed", "mypy": "passed", "pytest": passed, "ci": run},
            },
            patch,
        )
        build.save(root, folder)
    return build


def update(home: Path, *, check: bool) -> None:
    require(
        check or (sys.stdin.isatty() and sys.stdout.isatty()),
        "Для решения нужен терминал. Сверка без выпуска · ganesha update --check",
    )
    require((home / "manager/gate.pyz").is_file(), "Сначала выполните ganesha service install")
    root = home / "releases"
    service = rollout.Systemd(home)
    print(launcher.show(home, service))
    state = rollout.read(home)
    base = releases.current(root)
    require(
        state.stage not in rollout.PENDING | {"manual"} and state.stable == base.key,
        "Сначала завершите предыдущий переход. См. ganesha service status",
    )

    target = fetch(root)
    print(f"\nmain · Git {target}")
    if target == base.revision:
        print("Обновлений нет.")
        return
    require(
        releases.contains(root, target, base.revision),
        "Рабочей ревизии нет в истории main. На сервере несведённая правка либо история main "
        "переписана. Служба не менялась. " + HELP,
    )
    log = releases.git(root, "log", "--format=%h %s", f"{base.revision}..{target}")
    changes = [printable(line) for line in log.decode(errors="replace").splitlines()]
    print("Изменения после рабочей версии", *changes, sep="\n  ")
    old, files = base.verify(root), releases.export(root, target)
    if files == old:
        print("Файлы поставки совпадают. Перезапуск не нужен.")
        return
    blocked, run = obstacles(home, old, files), 0
    try:
        run = ci(target)
    except Invalid as exc:
        blocked.append(f"{exc}.")
    require(
        not blocked,
        " ".join(["Обычное обновление недоступно.", *blocked, "Служба не менялась.", HELP]),
    )
    rollout.allowed(home)
    confirmed(home, service, base.key)
    if check:
        print("Подготовить и выпустить · ganesha update")
        return

    # Обрыв SSH должен убрать временные файлы так же, как Ctrl+C.
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    print("\nГотовлю и проверяю сборку. Служба продолжает работать.", flush=True)
    build = prepare(root, base, target, files, changes, run)
    print(releases.show(root, build.key))
    print(
        f"\nПолный diff выше. Изменения\n  {'\n  '.join(changes)}\n"
        f"CI, Ruff и mypy прошли, pytest на сервере · {build.evidence['checks']['pytest']}\n"
        f"Git {target}\nСборка {build.key}\nИсходная {base.key}\n"
        "Новая версия получит права службы, включая доступ к данным, ключам и сети. "
        "Если она не ответит при запуске, вернётся исходная."
    )
    answer = input(f"Перезапустить службу со сборкой {build.key}? Введите «да» · ")
    if answer.strip().lower() not in ("да", "yes"):
        print("Выпуск отменён. Рабочая версия не менялась.")
        return
    rollout.decide(home, base.key, build.key, 0, True)
    # Исход берём из журнала. Код systemctl не говорит, какая версия ответила.
    with suppress(Invalid):
        service.run("start", service.gate, timeout=1220)
    state = rollout.abandon(home, build.key)
    require(state.entries[build.key]["stage"] == "live", state.outcome(build.key))
    print(state.outcome(build.key))

"""Снимок остановленной установки. Данные и журнал удалений живут дольше любой сборки."""

import fcntl
import json
import os
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

from .files import atomic_write, checksum, read_regular
from .releases import encode, require

Object = tuple[int, str]


def reviewed(home: Path) -> None:
    require(
        not (home / HOLD).exists(), "Восстановленная копия ожидает проверки. См. ganesha status."
    )


def file_refs(db: sqlite3.Connection) -> set[Object]:
    refs: set[Object] = set()
    for job, doc in db.execute(
        """SELECT job,artifact FROM media WHERE artifact IS NOT NULL
           UNION ALL SELECT t.job,c.result FROM calls c JOIN turns t ON t.id=c.turn
           WHERE c.name IN ('generate_image','attach_file') AND c.state='done'
           UNION ALL SELECT job,body FROM outbox WHERE kind='document' AND body!=''"""
    ):
        if doc and doc.startswith("{"):
            refs.add((job, "objects/" + json.loads(doc)["digest"]))
    for job, day, payload in db.execute(
        "SELECT w.job,w.started/86400,s.data FROM sources s JOIN web w ON w.id=s.request"
    ):
        data = json.loads(payload)
        for k in ("image", "version"):
            if k in data:
                refs.add((job, f"sources/{day}/objects/{data[k]['digest']}"))
    return refs


APP_ID = 0x47414E45
DATABASE = "state/ganesha.sqlite3"
HOLD = "state/REVIEW"
# Только настройки, для которых не нужен повторный ввод секрета или адреса сервера.
PUBLIC = {
    "timezone",
    "voice_mode",
    "native_audio_models",
    "image_model",
    "background_budget_usd",
    "parallel_rates",
    "parallel_region",
    "tariffs",
    "coder",
    "pi_model",
    "coding_seconds",
    "evolution",
    "telegram_owner_id",
}


@contextmanager
def stopped(home: Path) -> Iterator[None]:
    path = (home / DATABASE).with_suffix(".lock")
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Только SQLite и только под замком может откатить оборванную запись.
        if (home / (DATABASE + "-journal")).exists():
            with closing(connect(home, recover=True)) as db:
                db.execute("PRAGMA user_version").fetchone()
        yield


def connect(home: Path, *, recover: bool = False) -> sqlite3.Connection:
    path = home / DATABASE
    require(path.resolve() == path, "Подменён путь к базе")
    return sqlite3.connect(path.as_uri() + ("?mode=rw" if recover else "?mode=ro"), uri=True)


def inspect(db: sqlite3.Connection, version: int) -> dict[str, Any]:
    require(
        db.execute("PRAGMA application_id").fetchone()[0] == APP_ID
        and db.execute("PRAGMA user_version").fetchone()[0] == version,
        "Нужна прежняя совместимая схема SQLite",
    )
    require(
        db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        and not db.execute("PRAGMA foreign_key_check").fetchone(),
        "Нарушена целостность SQLite",
    )
    for table in ("history_fts", "knowledge_fts", "artifacts_fts"):
        db.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH 'проверка' LIMIT 1").fetchone()
    result = {
        table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in (
            "inbox",
            "outbox",
            "turns",
            "calls",
            "memories",
            "decisions",
            "actions",
            "plans",
        )
    }
    # Не записывать содержимое переписки и параметры операций в манифест.
    result["jobs"] = db.execute(
        "SELECT count(*) FROM inbox WHERE status IN ('queued','running','uncertain')"
    ).fetchone()[0]
    result["unsent"] = db.execute(
        "SELECT count(*) FROM outbox WHERE state NOT IN ('sent','verified','cancelled')"
    ).fetchone()[0]
    return result


def entries(home: Path, db: sqlite3.Connection) -> Iterator[tuple[str, int]]:
    for name in sorted({p for _, p in file_refs(db)}):
        require(re.fullmatch(r"(sources/\d+/)?objects/[0-9a-f]{64}", name), "Неверная ссылка")
        if name.startswith("sources/") and not (home / "state" / name).exists():
            continue  # Файлы первоисточников имеют срок хранения.
        yield "state/" + name, 50_000_000
    for folder, pattern, limit in (
        ("memory", "*.md", 410000),
        ("state/ganesha.erasures", "*.json", 10_000_000),
    ):
        for path in (home / folder).glob(pattern):
            yield str(path.relative_to(home)), limit
    if (home / "research.md").exists():
        yield "research.md", 100_000


def capacity(home: Path, destination: Path, db: sqlite3.Connection) -> None:
    needed = sum((home / path).stat().st_size for path, _ in entries(home, db))
    needed += (home / DATABASE).stat().st_size * 2 + (64 << 20)
    require(shutil.disk_usage(destination).free >= needed, "Мало места для резервной копии")


def put(home: Path, name: str, data: bytes) -> None:
    path = home / name
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_write(path, data)


def verify(home: Path, version: int) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(read_regular(home / "manifest.json", 32 << 20))
    require(checksum(home / DATABASE) == record["database"], "Копия SQLite изменилась")
    with closing(connect(home)) as db:
        require(inspect(db, version) == record["counts"], "Не совпали записи SQLite")
        installation, count = db.execute("SELECT installation,erased FROM memory_state").fetchone()
        for seq in range(1, count + 1):
            entry = json.loads(
                read_regular(home / f"state/ganesha.erasures/{seq}.json", 10_000_000)
            )
            require(
                entry["installation"] == installation and entry["sequence"] == seq,
                "Неверный журнал удалений",
            )
        paths = {name for name, _ in entries(home, db)} | {"settings.json"}
        require(paths == record["files"].keys(), "Изменился состав копии")
        for path in paths:
            require(checksum(home / path) == record["files"][path], "Изменилась копия файла")
    return record


def create(home: Path, destination: Path, version: int, build: str = "") -> dict[str, Any]:
    """Вызывать под тем же эксклюзивным замком, что и Database."""
    require(not destination.exists(), "Для копии укажите новый каталог")
    if not build and (home / "releases/current").is_file():
        build = read_regular(home / "releases/current", 64).decode()
    with (
        tempfile.TemporaryDirectory(dir=destination.parent) as tmp,
        closing(connect(home)) as db,
    ):
        archive = Path(tmp)
        capacity(home, archive, db)
        counts = inspect(db, version)
        put(archive, HOLD, b"")
        (archive / DATABASE).touch(mode=0o600)
        with closing(sqlite3.connect(archive / DATABASE)) as copy:
            db.backup(copy)
            for table in ("history_fts", "knowledge_fts", "artifacts_fts"):
                copy.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
        settings = home / "settings.json"
        saved = json.loads(read_regular(settings, 131072)) if settings.exists() else {}
        filtered = encode({k: saved[k] for k in PUBLIC & saved.keys()})
        put(archive, "settings.json", filtered)
        files = {"settings.json": sha256(filtered).hexdigest()}
        for name, limit in entries(home, db):
            data = read_regular(home / name, limit)
            require(len(data) <= limit, "Файл не поместился в копию")
            digest = sha256(data).hexdigest()
            if "/objects/" in name:
                require(digest == Path(name).name, "Нарушена целостность вложения")
            put(archive, name, data)
            files[name] = digest
        record = {
            "schema": version,
            "build": build,
            "counts": counts,
            "files": files,
            "database": checksum(archive / DATABASE),
        }
        put(archive, "manifest.json", encode(record))
        verify(archive, version)
        publish(archive, destination)
        return counts


def publish(folder: Path, destination: Path) -> None:
    require(not destination.exists(), "Выберите свободный каталог")
    folder.rename(destination)
    fd = os.open(destination.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def restore(
    home: Path, source: Path, destination: Path, version: int, *, journal: Path | None = None
) -> dict[str, Any]:
    """Только доверенная копия. Публиковать новую папку после наложения актуальных удалений."""
    from .db import _open

    require(
        not destination.exists()
        and not destination.is_relative_to(home)
        and not destination.is_relative_to(source),
        "Нужен новый отдельный каталог",
    )
    record = verify(source, version)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        target = Path(tmp)
        put(target, HOLD, b"")
        (target / "workspace").mkdir(mode=0o700)
        for key in (*record["files"], DATABASE):
            if key.startswith("state/ganesha.erasures/"):
                continue
            path = source / key
            require(path == path.resolve() and path.is_relative_to(source), "Ссылка в копии")
            new = target / key
            new.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            new.touch(mode=0o600)
            shutil.copyfile(path, new)
            expected = record["database"] if key == DATABASE else record["files"][key]
            require(checksum(new) == expected, "Копия изменилась при чтении")
        with closing(connect(target)) as old:
            identity, erased = old.execute(
                "SELECT installation,erased FROM memory_state"
            ).fetchone()
        if journal is None:
            with closing(connect(home)) as current:
                installation, required = current.execute(
                    "SELECT installation,erased FROM memory_state"
                ).fetchone()
            require(
                installation == identity and required >= erased,
                "Нужен актуальный журнал этой установки",
            )
            journal = (home / DATABASE).with_suffix(".erasures")
        else:
            require(
                not (home / DATABASE).exists() and journal.is_dir(),
                "Отдельный журнал нужен только при утрате исходной базы",
            )
            required = erased
        for path in journal.glob("*.json"):
            put(target, "state/ganesha.erasures/" + path.name, read_regular(path, 10_000_000))
        with closing(_open(target / DATABASE, False)) as db:
            require(
                db.execute("SELECT erased FROM memory_state").fetchone()[0] >= required,
                "Не хватает записей удаления",
            )
            counts = inspect(db, version)
        publish(target, destination)
        return counts

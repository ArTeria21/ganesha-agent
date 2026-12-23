"""Рабочие Markdown-копии владельца. Редакцию и источники хранит SQLite."""

import json
import re
import sqlite3
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path

from .db import Database
from .files import atomic_write, read_regular
from .memory import BOOK, START, append, current
from .tools import ToolFailure

LIMIT = 410000


def folder(home: Path) -> Path:
    path = home.resolve(strict=True) / "memory"
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or not path.is_dir() or path.stat().st_mode & 0o077:
        raise PermissionError("Нужен приватный каталог memory без ссылок")
    return path


def location(home: Path, key: str) -> Path:
    if not re.fullmatch(BOOK, key):
        raise RuntimeError("Укажите имя обычной заметки, например identity или knowledge/topic")
    return folder(home) / (key.replace("/", "-") + ".md")


def encoded(revision: int, body: str) -> bytes:
    return f"<!-- ganesha {revision} -->\n{body}".encode()


def unpack(data: bytes) -> tuple[int, str]:
    head, _, body = data.partition(b"\n")
    match = re.fullmatch(rb"<!-- ganesha ([0-9]+) -->", head.strip())
    if not match or len(data) > LIMIT:
        raise RuntimeError("Сохраните заголовок с номером редакции и проверьте размер записи")
    return int(match[1]), body.decode()


def export(db: sqlite3.Connection, home: Path, key: str, *, initial: bool = False) -> str:
    row = db.execute("SELECT * FROM current_memory WHERE name=?", (key,)).fetchone()
    if initial and (not row or row["author"] != "initial"):
        return ""
    if not row:
        raise RuntimeError("Нет записи с таким именем")
    path = location(home, key)
    content = encoded(row["id"], row["body"])
    previous = None
    if path.exists():
        if initial:
            return ""
        data = read_regular(path, LIMIT)
        if data == content:
            return str(path)
        rev, body = unpack(data)
        prior = db.execute("SELECT body FROM memories WHERE id=? AND name=?", (rev, key)).fetchone()
        if not prior or body not in (prior[0], row["body"]):
            raise RuntimeError("В файле есть правки. Сохраните их перед экспортом.")
        previous = sha256(data).hexdigest()
    atomic_write(path, content, previous=previous)
    return str(path)


async def refresh(store: Database, home: Path, after: int = 0) -> int:
    """Сверить рабочие копии с уже зафиксированными редакциями, по одной за проход SQLite."""
    for revision, key in await store.rows(
        "SELECT id,name FROM current_memory WHERE id>? ORDER BY id", after
    ):
        after = revision
        if not re.fullmatch(BOOK, key):
            continue
        try:
            await store.run(partial(export, home=home, key=key))
        except (OSError, ValueError, RuntimeError, OverflowError) as exc:
            print(
                f"Не удалось обновить Markdown для memo:{revision} ({type(exc).__name__}). "
                "Проверьте доступ и собственные правки файла.",
                file=sys.stderr,
            )
    return after


async def watch(store: Database, home: Path) -> None:
    """При запуске догнать в том числе запись, после которой служба прервалась."""
    after = 0
    while True:
        changed = store.changed
        after = await refresh(store, home, after)
        await changed.wait()


def start_files(db: sqlite3.Connection, home: Path) -> None:
    if db.execute("SELECT exported FROM memory_state").fetchone()[0]:
        return
    for key in START:
        export(db, home, key, initial=True)
    db.execute("UPDATE memory_state SET exported=1")


def import_file(db: sqlite3.Connection, home: Path, key: str) -> str:
    rev, body = unpack(read_regular(location(home, key), LIMIT))
    if len(body) > 100000:
        raise RuntimeError("Запись длиннее 100 000 знаков")
    try:
        row = current(db, key, rev)
        if not row:
            raise RuntimeError("Запись удалена")
        if row["body"] == body:
            return f"Без изменений, memo:{rev}"
        return append(
            db,
            key=key,
            kind=row["kind"],
            job=None,
            previous=rev,
            body=body,
            refs=json.loads(row["refs"]),
            cue=row["cue"],
            local=row["room"],
            happened=row["happened"],
            archive=bool(row["archived"]),
        )
    except ToolFailure as exc:
        raise RuntimeError(str(exc)) from None

"""Одно соединение и один поток на всё время жизни службы."""

import asyncio
import fcntl
import os
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Self

from .schema import MIGRATIONS, VERSION

APP_ID = 0x47414E45


def check_fts(db: sqlite3.Connection) -> None:
    db.execute("CREATE VIRTUAL TABLE temp.probe USING fts5(text)")
    try:
        db.execute("INSERT INTO probe VALUES ('Привет мир')")
        if not db.execute("SELECT 1 FROM probe WHERE probe MATCH 'привет'").fetchone():
            raise RuntimeError("FTS5 не находит русский текст")
    finally:
        db.execute("DROP TABLE temp.probe")


def _open(path: Path, create: bool) -> sqlite3.Connection:
    if path.is_symlink():
        raise PermissionError("База не может быть символической ссылкой")
    if not path.exists():
        if not create:
            raise FileNotFoundError("Нет базы данных. Проверьте путь или выполните ganesha init")
        path.touch(mode=0o600, exist_ok=False)
    if (
        not path.is_file()
        or path.stat().st_mode & 0o600 != 0o600
        or not os.access(path, os.R_OK | os.W_OK)
    ):
        raise PermissionError("Требуется доступ к файлу БД на чтение и запись")
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        app = db.execute("PRAGMA application_id").fetchone()[0]
        empty = not version and not app and not db.execute("SELECT 1 FROM sqlite_schema").fetchone()
        if not (empty and create or app == APP_ID and 1 <= version <= VERSION):
            raise RuntimeError(f"Чужая база или несовместимая версия схемы {version}")
        if version < VERSION:
            if not create:
                raise RuntimeError("Для обновления схемы выполните ganesha init")
            sql = "\n".join(MIGRATIONS[version:])
            db.executescript(
                f"BEGIN;{sql} PRAGMA application_id={APP_ID}; PRAGMA user_version={VERSION};"
            )
        db.execute(
            "SELECT id,source,external_id,route,actor,payload,status,received,session,answer,stop,task FROM inbox LIMIT 0"
        )
        db.execute("SELECT source,position FROM offsets LIMIT 0")
        db.execute(
            "SELECT id,job,model,response,digest,provider_id,replayed,interrupted,consumed,problem FROM turns LIMIT 0"
        )
        db.execute(
            "SELECT turn,ordinal,call_id,name,effect,state,result,action,resolution FROM calls LIMIT 0"
        )
        db.execute("SELECT job,part,route,body,state,message_id FROM outbox LIMIT 0")
        with db:
            check_fts(db)
        return db
    except BaseException:
        db.close()
        raise


class Database:
    def __init__(self, path: Path, *, create: bool = False):
        self.path = path
        self.create = create
        self.changed = asyncio.Event()
        self.writes = asyncio.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite")

    def _start(self) -> None:
        self._lock = self.path.with_suffix(".lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._db = _open(self.path, self.create)
        except BaseException:
            self._lock.close()
            raise

    def _stop(self) -> None:
        if hasattr(self, "_db"):
            try:
                self._db.close()
            finally:
                self._lock.close()

    async def __aenter__(self) -> Self:
        try:
            await asyncio.get_running_loop().run_in_executor(self._pool, self._start)
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        try:
            await asyncio.shield(asyncio.get_running_loop().run_in_executor(self._pool, self._stop))
        finally:
            await asyncio.to_thread(self._pool.shutdown)

    async def run[T](self, operation: Callable[[sqlite3.Connection], T]) -> T:
        """Все чтения и записи операции выполняются в одной транзакции."""

        loop = asyncio.get_running_loop()

        def execute() -> T:
            before = self._db.total_changes
            with self._db:
                self._db.execute("BEGIN")
                result = operation(self._db)
            if self._db.total_changes != before:
                loop.call_soon_threadsafe(self._notify)
            return result

        return await loop.run_in_executor(self._pool, execute)

    def _notify(self) -> None:
        # Каждый наблюдатель берёт событие до чтения БД, пока его никто не сбросил.
        self.changed.set()
        self.changed = asyncio.Event()

    async def execute(self, sql: str, *params: object) -> int:
        return await self.run(lambda db: db.execute(sql, params).rowcount)

    async def rows(self, sql: str, *params: object) -> list[sqlite3.Row]:
        return await self.run(lambda db: db.execute(sql, params).fetchall())

"""Одно соединение и один поток на всё время жизни службы."""

import asyncio
import fcntl
import os
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from . import releases, snapshots
from .schema import MIGRATIONS, VERSION

APP_ID = snapshots.APP_ID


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
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        app = db.execute("PRAGMA application_id").fetchone()[0]
        empty = not version and not app and not db.execute("SELECT 1 FROM sqlite_schema").fetchone()
        if not (empty and create or app == APP_ID and 1 <= version <= VERSION):
            raise RuntimeError(f"Чужая база или несовместимая версия схемы {version}")
        if version < VERSION:
            if not create:
                raise RuntimeError("Для обновления схемы выполните ganesha init")
            root = path.parent.parent / "releases"
            if (root / "current").exists() and releases.current(root).schema != VERSION:
                raise releases.Invalid(
                    "Выбранная сборка несовместима с новой схемой. Сохраните копию старой "
                    "программой и выполните ручной переход по docs/operations.md."
                )
            sql = "\n".join(MIGRATIONS[version:])
            db.executescript(
                f"BEGIN;{sql} PRAGMA application_id={APP_ID}; PRAGMA user_version={VERSION};"
            )
        db.execute(
            "SELECT id,source,external_id,route,actor,payload,status,received,session,answer,stop,task,generation FROM inbox LIMIT 0"
        )
        db.execute("SELECT source,position FROM offsets LIMIT 0")
        db.execute(
            "SELECT id,job,model,response,digest,provider_id,replayed,interrupted,consumed,problem FROM turns LIMIT 0"
        )
        db.execute(
            "SELECT turn,ordinal,call_id,name,effect,state,result,action,resolution,target,requested,reused FROM calls LIMIT 0"
        )
        db.execute(
            "SELECT job,part,route,body,state,message_id,retry_at,error,kind,file_id,markup,delivered,attempted,finding FROM outbox LIMIT 0"
        )
        db.execute(
            "SELECT singleton,bot,owner,paired_message,received,findings_topic FROM telegram LIMIT 0"
        )
        db.execute("SELECT route,session,generation,menu,choices FROM routes LIMIT 0")
        db.execute("SELECT model,operation,checked FROM probes LIMIT 0")
        db.execute("SELECT profile,model FROM preferences LIMIT 0")
        db.execute("SELECT provider,updated,error,denied,requested FROM catalogs LIMIT 0")
        db.execute("SELECT provider,model,operation,details FROM models LIMIT 0")
        db.execute(
            "SELECT job,profile,model,started,state,ceiling,amount,input_tokens,output_tokens,error FROM costs LIMIT 0"
        )
        db.execute(
            "SELECT job,kind,file_id,name,size,album,mode,artifact,mime,seconds,charge,transcript,note,heard FROM media LIMIT 0"
        )
        db.execute(
            "SELECT id,job,turn,ordinal,operation,fingerprint,sent_keys,started,state,charge,usage,refs,found,error FROM web LIMIT 0"
        )
        db.execute("SELECT id,request,cache_key,data FROM sources LIMIT 0")
        db.execute("SELECT task,name,data FROM research LIMIT 0")
        db.execute("SELECT installation,erased,erased_source,exported FROM memory_state LIMIT 0")
        db.execute("SELECT id,name,body,previous,refs,verdict,display FROM current_memory LIMIT 0")
        db.execute(
            "SELECT id,job,model,preferred,mode,reason,metrics,forms,groups_json,tools,state,created,reply,input_tokens,output_tokens FROM context_views LIMIT 0"
        )
        db.execute("SELECT source,reply,digest FROM continuations LIMIT 0")
        db.execute("SELECT job,shown,kind,choice,amount,digest,expires FROM decisions LIMIT 0")
        db.execute(
            "SELECT job,position,turn,ordinal,fingerprint,marker,state,receipt FROM actions LIMIT 0"
        )
        db.execute(
            "SELECT id,skill,job,parent,created,origin,ref,digest,original,files,description,license,report FROM skill_versions LIMIT 0"
        )
        db.execute("SELECT job,digest FROM package_checks LIMIT 0")
        db.execute("SELECT skill,version,enabled FROM skills LIMIT 0")
        db.execute("SELECT job,skill,version,opened,revoked FROM skill_bindings LIMIT 0")
        db.execute("SELECT server,source,spec,enabled FROM mcp_servers LIMIT 0")
        db.execute("SELECT job,server,source,opened,revoked FROM mcp_bindings LIMIT 0")
        db.execute("""SELECT job,runner,model,folder,identity,instruction,seconds,previous,state,stop,
            version,pid,thread,turn,session_file,baseline,fingerprint,changes,events,answer,exit_code,stamp,experiment,candidate
            FROM coding LIMIT 0""")
        db.execute("SELECT job,run,kind,packet,reply,used FROM coding_notes LIMIT 0")
        db.execute(
            "SELECT job,root,peer,binding,remote,context,method,message_id,state,result FROM delegations LIMIT 0"
        )
        db.execute("SELECT job,remote,context,fingerprint,waiting FROM peer_inputs LIMIT 0")
        db.execute("""SELECT id,revision,title,kind,body,rule,zone,route,next_at,state,template,cursor
                          FROM plans LIMIT 0""")
        db.execute("SELECT plan,job FROM plan_inputs LIMIT 0")
        db.execute("SELECT seq,job FROM activity LIMIT 0")
        db.execute("SELECT id,job,subject,facts,sources,body,expires,venue FROM findings LIMIT 0")
        db.execute(
            "SELECT job,plan,revision,due,manual,started,ended,attempts,retry_at,outcome,alert_profile,frontier,note FROM runs LIMIT 0"
        )
        with db:
            check_fts(db)
            if version < 8:
                from .memory import seed

                seed(db)
                if sqlite3.sqlite_version_info >= (3, 42, 0):
                    for table in ("knowledge_fts", "history_fts", "artifacts_fts"):
                        db.execute(f"INSERT INTO {table}({table},rank) VALUES('secure-delete',1)")
            from .forget import restore

            restore(db, path)
            if 2 <= version < 9:
                from .turns import group_digest

                # До схемы 9 явная квитанция была только у последней
                # нативной группы в запросе. Остальные остаются защищены.
                for row in db.execute(
                    """SELECT t.*,r.id AS reply FROM turns t JOIN turns r
                       ON r.consumed=t.id AND r.model=t.model
                       WHERE t.problem IS NULL AND r.problem IS NULL"""
                ):
                    results = db.execute(
                        "SELECT * FROM calls WHERE turn=? ORDER BY ordinal", (row["id"],)
                    ).fetchall()
                    if results and all(r["result"] is not None for r in results):
                        db.execute(
                            "INSERT OR IGNORE INTO continuations VALUES (?,?,?)",
                            (row["id"], row["reply"], group_digest(row, results)),
                        )
        return db
    except BaseException:
        db.close()
        raise


class Database:
    def __init__(self, path: Path, *, create: bool = False):
        self.path = path
        self.create = create
        self.retry_transient = False
        self.changed = asyncio.Event()
        self.writes = asyncio.Lock()
        self.credentials: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.browser = asyncio.Lock()
        self.cli = asyncio.Lock()
        self.programs = asyncio.Semaphore(2)
        self.readers = asyncio.Semaphore(4)
        self.paper_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.paper_next: dict[str, float] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite")

    def _start(self) -> None:
        self._lock = self.path.with_suffix(".lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            snapshots.reviewed(self.path.parent.parent)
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

    async def run[T](
        self,
        operation: Callable[[sqlite3.Connection], T],
        *,
        durable: bool = False,
        committed: Callable[[T], None] | None = None,
    ) -> T:
        """Все чтения и записи операции выполняются в одной транзакции.

        durable сохраняет место операции в очереди, даже если ожидание отменили.
        committed вызывается один раз после фиксации, даже если её обогнала отмена. Его сбой
        не отменяет и не повторяет зафиксированную операцию.
        """

        loop = asyncio.get_running_loop()

        def execute() -> T:
            before = self._db.total_changes
            with self._db:
                self._db.execute("BEGIN")
                result = operation(self._db)
            if self._db.total_changes != before:
                loop.call_soon_threadsafe(self._notify)
            return result

        def notify(result: T) -> None:
            if committed:
                try:
                    committed(result)
                except Exception as exc:  # noqa: BLE001 — транзакция уже зафиксирована
                    print(f"Сбой уведомления о записи ({type(exc).__name__})", file=sys.stderr)

        # После отката повторяем только транзакцию. Сеть и инструменты остаются снаружи.
        while True:
            try:
                work = self._pool.submit(execute)
                future = asyncio.wrap_future(work)
                try:
                    result = await (asyncio.shield(future) if durable or committed else future)
                except asyncio.CancelledError:
                    # Не начатую транзакцию снимаем, у начатой узнаём исход. Повтора нет.
                    if committed and not work.cancel():
                        while not future.done():
                            with suppress(asyncio.CancelledError):
                                await asyncio.wait([future])
                        if not future.exception():
                            notify(future.result())
                    raise
                notify(result)
                return result
            except sqlite3.OperationalError as exc:
                if not self.retry_transient or getattr(exc, "sqlite_errorcode", None) not in (
                    sqlite3.SQLITE_FULL,
                    sqlite3.SQLITE_BUSY,
                ):
                    raise
                # Не удерживать остановку в обработчике отмены. При старте recover сверит started.
                task = asyncio.current_task()
                if task and task.cancelling():
                    raise asyncio.CancelledError from None
                print("Нет места или база занята. Повтор записи через 2 с.", file=sys.stderr)
                await asyncio.sleep(2)

    async def watched[T](
        self,
        check: Callable[[sqlite3.Connection], object],
        operation: Callable[[], Coroutine[Any, Any, T]],
    ) -> T:
        """Прервать вызов отозванного расширения, перепроверить доступ до выдачи результата."""
        changed = self.changed
        await self.run(check)
        task = asyncio.create_task(operation())
        try:
            while not task.done():
                notice = asyncio.create_task(changed.wait())
                try:
                    await asyncio.wait([task, notice], return_when=asyncio.FIRST_COMPLETED)
                finally:
                    notice.cancel()
                    await asyncio.gather(notice, return_exceptions=True)
                changed = self.changed
                await self.run(check)
            return task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _notify(self) -> None:
        # Каждый наблюдатель берёт событие до чтения БД, пока его никто не сбросил.
        self.changed.set()
        self.changed = asyncio.Event()

    async def execute(self, sql: str, *params: object) -> int:
        return await self.run(lambda db: db.execute(sql, params).rowcount)

    async def rows(self, sql: str, *params: object) -> list[sqlite3.Row]:
        return await self.run(lambda db: db.execute(sql, params).fetchall())

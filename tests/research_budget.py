"""Общий реестр разрешённых запросов стенда. Все суммы в миллионных долях USD."""

import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

ACTIVE_SECONDS = 180


class NoReservation(ValueError):
    """Запрос отклонён до отправки, остальные разрешения действуют."""


def state(row: sqlite3.Row) -> str:
    if row["amount"] is not None:
        return "closed"
    if row["started"] is None:
        return "reserved"
    pid = row["pid"]
    if pid and pid > 0 and time.time() - row["started"] < ACTIVE_SECONDS:
        try:
            os.kill(pid, 0)  # Только проверка существования процесса, без отправки сигнала.
        except OSError:
            pass
        else:
            return "running"
    return "unknown"


def require(ok: object, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def identifier(value: str) -> str:
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}", value), "Недопустимый ID")
    return value


class Ledger:
    """Один файл на обе версии, все испытания, повторы и независимую проверку."""

    def __init__(self, root: Path):
        require(root.is_absolute() and root.resolve(strict=True) == root, "Нужен абсолютный путь")
        require(root.is_dir() and not root.stat().st_mode & 0o077, "Нужен приватный каталог")
        require(not any((p / ".git").exists() for p in (root, *root.parents)), "Только вне Git")
        self.file = root / "budget.sqlite3"

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        require(not self.file.is_symlink(), "Ссылка вместо реестра")
        with closing(sqlite3.connect(self.file.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db

    def create(self, *, api: int, parallel: int) -> None:
        """Лимиты задаются явно один раз, до первого резерва."""
        require(all(type(n) is int and n >= 0 for n in (api, parallel)), "Неверные лимиты")
        self.file.touch(mode=0o600, exist_ok=False)
        with self.transaction() as db:
            db.execute("CREATE TABLE caps(op TEXT PRIMARY KEY, cap INTEGER NOT NULL)")
            db.executemany("INSERT INTO caps VALUES (?,?)", [("api", api), ("parallel", parallel)])
            db.execute("""CREATE TABLE calls (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, op TEXT NOT NULL REFERENCES caps,
                ceiling INTEGER NOT NULL, reserved INTEGER NOT NULL DEFAULT (unixepoch()),
                attempt TEXT, started INTEGER, pid INTEGER, amount INTEGER,
                proof TEXT, CHECK(amount IS NULL OR amount BETWEEN 0 AND ceiling))""")
            db.execute("""CREATE VIEW balance AS
                SELECT op,cap,coalesce(sum(amount),0) AS spent,
                    coalesce(sum(ceiling) FILTER(WHERE amount IS NULL),0) AS held,
                    cap-coalesce(sum(coalesce(amount,ceiling)),0) AS available
                FROM caps LEFT JOIN calls USING(op) GROUP BY op""")

    @staticmethod
    def check(db: sqlite3.Connection) -> None:
        require(not db.execute("SELECT 1 FROM balance WHERE available<0").fetchone(), "Лимит")
        pending = db.execute("SELECT * FROM calls WHERE started IS NOT NULL AND amount IS NULL")
        require(all(state(row) == "running" for row in pending), "UNKNOWN — требуется сверка")

    def reserve(self, owner: str, key: str, op: str, ceiling: int) -> None:
        """Только импорт полученного разрешения. Создание второго с тем же ID запрещено."""
        require(type(ceiling) is int and ceiling > 0, "Неверный резерв")
        with self.transaction() as db:
            db.execute(
                "INSERT INTO calls(id,owner,op,ceiling) VALUES (?,?,?,?)",
                (identifier(key), identifier(owner), op, ceiling),
            )
            self.check(db)

    def ready(self) -> None:
        with self.transaction() as db:
            self.check(db)

    def start(self, owner: str, attempt: str, op: str, upper: int) -> str:
        """До сети закрепляем за запросом весь резерв вплоть до сверки."""
        require(type(upper) is int and upper > 0, "Нет верхней цены")
        with self.transaction() as db:
            self.check(db)
            row = db.execute(
                """UPDATE calls SET attempt=?,started=unixepoch(),pid=? WHERE id=(
                   SELECT id FROM calls WHERE owner=? AND op=? AND started IS NULL
                   AND amount IS NULL AND ceiling>=? ORDER BY rowid LIMIT 1) RETURNING id""",
                (identifier(attempt), os.getpid(), identifier(owner), op, upper),
            ).fetchone()
            if not row:
                raise NoReservation("Нет подходящего резерва")
            return str(row[0])

    def unknown(self, key: str) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE calls SET pid=NULL WHERE id=? AND amount IS NULL AND started IS NOT NULL",
                (key,),
            )

    def settle(self, key: str, amount: int, proof: dict[str, Any]) -> None:
        require(type(amount) is int and amount >= 0 and proof.get("ref"), "Нет подтверждения")
        with self.transaction() as db:
            result = db.execute(
                """UPDATE calls SET amount=?,proof=? WHERE id=? AND amount IS NULL
                   AND started IS NOT NULL AND ceiling>=?""",
                (amount, json.dumps(proof), key, amount),
            )
            require(result.rowcount, "Запрос не начат, уже сверен или превышен резерв")

    def release(self, key: str) -> None:
        """Отзыв только неиспользованного резерва. ID остаётся занятым."""
        with self.transaction() as db:
            self.check(db)
            result = db.execute(
                """UPDATE calls SET amount=0,proof='{"cancelled_before_send":true}'
                   WHERE id=? AND amount IS NULL AND started IS NULL""",
                (key,),
            )
            require(result.rowcount, "Отзыв невозможен")

    def report(self) -> dict[str, list[dict[str, Any]]]:
        with self.transaction() as db:
            return {
                "balance": [dict(row) for row in db.execute("SELECT * FROM balance")],
                "calls": [
                    dict(row) | {"state": state(row)}
                    for row in db.execute("SELECT * FROM calls ORDER BY rowid")
                ],
            }

"""Диагностика getUpdates не участвует в подтверждении входящих сообщений."""

import asyncio
import os
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from .files import atomic_write, checksum, read_regular


def stamp(value: int) -> str:
    return datetime.fromtimestamp(value, UTC).strftime("%d.%m %H:%M:%S UTC")


class PollState(BaseModel):
    pid: int = Field(default_factory=os.getpid, gt=0, le=2**31 - 1)
    success: int = Field(default=0, ge=0, le=2**34)
    first: int = Field(default=0, ge=0, le=2**34)
    cause: Annotated[str, Field(pattern=r"^[a-zA-Z]{0,60}$")] = ""
    failures: int = 0
    recovered: int = Field(default=0, ge=0, le=2**34)

    def save(self, path: Path) -> None:
        try:
            if path.is_symlink():
                raise OSError
            previous = checksum(path) if path.is_file() else None
            atomic_write(path, self.model_dump_json().encode(), previous=previous)
        except (OSError, ValueError):
            print("Не удалось записать диагностику Telegram.", file=sys.stderr)

    async def observe(self, path: Path, error: Exception | None = None, delay: int = 0) -> None:
        now = int(time.time())
        if error is not None:
            self.failures += 1
            if self.failures == 1:
                self.first = now
                self.cause = type(error).__name__
                self.recovered = 0
                print(
                    f"Ошибка приёма Telegram ({self.cause}) · {stamp(now)}. Повтор через {delay} с.",
                    file=sys.stderr,
                )
        else:
            if self.failures:
                self.recovered = now
                print(
                    f"Приём Telegram восстановлен · {stamp(now)}. "
                    f"Ошибок {self.failures}, прошло {max(0, now - self.first)} с.",
                    file=sys.stderr,
                )
                self.failures = 0
            elif 0 <= now - self.success < 10:
                return  # При активной переписке ограничиваем запись отметки на диск.
            self.success = now
        await asyncio.to_thread(self.save, path)


def describe(db: sqlite3.Connection, *, busy: bool | None) -> str:
    path = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent / "telegram-poll.json"
    process = "база занята, проверьте ganesha service status" if busy else "служба не запущена"
    try:
        state = PollState.model_validate_json(read_regular(path, 1024), strict=True)
    except (OSError, ValueError):
        return f"Процесс · {process}\nПриём Telegram · пока нет данных getUpdates"
    if busy is not False:
        try:
            os.kill(state.pid, 0)
        except OSError:
            pass
        else:
            process = f"PID {state.pid} существует"
    lines = [f"Процесс · {process}"]
    if state.failures:
        lines.append(
            f"Приём Telegram · серия ошибок с {stamp(state.first)} · {state.cause} · {state.failures}"
        )
    elif state.recovered:
        lines.append(
            f"Приём Telegram · восстановлен {stamp(state.recovered)} "
            f"после {state.cause} в {stamp(state.first)}"
        )
    else:
        lines.append("Приём Telegram · getUpdates")
    if state.success:
        age = int(time.time()) - state.success
        lines.append(f"Последний успешный опрос · {stamp(state.success)} · {age} с назад")
        if age > 90 or age < 0:
            lines.append("Нет свежей отметки приёма.")
    else:
        lines.append("Нет успешного опроса.")
    return "\n".join(lines)

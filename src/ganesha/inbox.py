import re
import sqlite3
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

from .config import Settings
from .db import Database
from .work import interrupt

Id = Annotated[str, StringConstraints(min_length=1)]


class Input(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    external_id: Id
    route: Id
    actor: Literal["owner", "background", "schedule", "peer", "control"]
    text: str
    update_id: int | None = None
    sent_at: int | None = None
    reply_to: int | None = None
    reply_part: int | None = None
    reply_media: int | None = None
    unquoted: bool = True

    @field_validator("text")
    @classmethod
    def hide_login(cls, value: str) -> str:
        if re.search(r"(?i)\b(?:mcp|a2a)\b", value):
            from .mcp_tools import redact

            value = redact(value)
        # Владелец может прислать саму ссылку в вопросе об ошибке входа.
        return re.sub(
            r"(?i)\bhttps?://(?:accounts\.google\.com/|[^/\s]+/oauth/google[?#]|"
            r"127\.0\.0\.1:\d+/login/)\S*",
            "[ссылка входа скрыта]",
            value,
        )


def insert(db: sqlite3.Connection, source: str, item: Input) -> tuple[int, bool]:
    """Принять один вход в общей транзакции адаптера. Вернуть ID и признак нового входа."""
    key = source, item.external_id
    # Команда меню применяется в той же транзакции. Текст живёт в задании,
    # в том числе при повторном вводе после ошибки в дате.
    if item.actor == "control" and re.match(r"^/jobs(?:\s|$)", item.text):
        item = item.model_copy(update={"text": "/jobs"})
    inserted = db.execute(
        """INSERT INTO inbox(source,external_id,route,actor,payload)
           VALUES (?,?,?,?,?) ON CONFLICT(source,external_id) DO NOTHING""",
        (*key, item.route, item.actor, item.model_dump_json()),
    )
    if inserted.rowcount:
        job = inserted.lastrowid
        assert job is not None
        task = job
        if item.actor == "owner":
            prior = db.execute(
                """SELECT status,stop,task FROM inbox
                WHERE route=? AND actor='owner' AND id<? ORDER BY id DESC LIMIT 1""",
                (item.route, job),
            ).fetchone()
            if prior and prior["status"] in ("running", "queued") and not prior["stop"]:
                task = prior["task"]
            interrupt(db, item.route)
        db.execute("UPDATE inbox SET task=? WHERE id=?", (task, job))
        return job, True
    row = db.execute("SELECT id FROM inbox WHERE source=? AND external_id=?", key).fetchone()
    return int(row[0]), False


async def accept(
    store: Database,
    source: str,
    items: list[Input],
    *,
    offset: int | None = None,
    settings: Settings | None = None,
) -> list[int]:
    """Сохранить проверенный адаптером пакет. После отмены перечитать position.

    Начатая транзакция может завершиться уже после отмены ожидания.
    """
    packet = tuple(items)
    if not source or (offset is not None and offset < 0):
        raise ValueError("Некорректный источник или позиция")

    def save(db: sqlite3.Connection) -> list[int]:
        ids = []
        for item in packet:
            job, fresh = insert(db, source, item)
            if fresh and source == "terminal" and item.route == "local":
                from .consent import capture

                capture(db, job, item)
            if fresh and settings and item.actor == "owner":
                from . import a2a

                a2a.capture(db, settings, job, item)
            ids.append(job)
        if offset is not None:
            db.execute(
                """INSERT INTO offsets VALUES (?,?) ON CONFLICT(source)
                   DO UPDATE SET position=max(position,excluded.position)""",
                (source, offset),
            )
        return ids

    return await store.run(save)


async def position(store: Database, source: str) -> int | None:
    def read(db: sqlite3.Connection) -> int | None:
        row = db.execute("SELECT position FROM offsets WHERE source=?", (source,)).fetchone()
        return int(row[0]) if row else None

    return await store.run(read)

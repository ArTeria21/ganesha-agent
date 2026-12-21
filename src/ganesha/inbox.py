import sqlite3
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from .db import Database

Id = Annotated[str, StringConstraints(min_length=1)]


class Input(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    external_id: Id
    route: Id
    actor: Literal["owner", "background", "schedule", "peer"]
    text: str


async def accept(
    store: Database, source: str, items: list[Input], *, offset: int | None = None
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
            key = source, item.external_id
            db.execute(
                """INSERT INTO inbox(source,external_id,route,actor,payload)
                   VALUES (?,?,?,?,?) ON CONFLICT(source,external_id) DO NOTHING""",
                (*key, item.route, item.actor, item.model_dump_json()),
            )
            ids.append(
                db.execute("SELECT id FROM inbox WHERE source=? AND external_id=?", key).fetchone()[
                    0
                ]
            )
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

"""Один срез общей биографии и каждой беседы. Локальное продолжение хранит turns."""

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic_ai.messages import ModelMessage, UserContent

from .memory import chronicles
from .recall import EVENTS, Data, entry, event, prompt, room, text
from .turns import history

# Адаптация Ouroboros 7.13.3, см. prompts/LICENSE-Ouroboros и ADR 002.
BASE = "\n\n".join(prompt(p) for p in ("system", "constitution", "map", "safety"))
GUIDE = prompt("guide")
FIRST = prompt("first")


@dataclass(frozen=True)
class Blocks:
    a: str
    d: str
    b: str
    c: str

    def system(self) -> str:
        return "\n\n".join(value for value in (self.a, self.d, self.b, self.c) if value)


def declared(materials: list[str]) -> Blocks:
    """Изолированное поручение помощнику. Передаются только выбранные материалы."""
    return Blocks(
        "Ты помощник Ganesha. Используй только переданные данные. " + prompt("safety"),
        "",
        "",
        text({"materials": materials}),
    )


def blocks(
    db: sqlite3.Connection,
    job: int,
    zone: str,
    *,
    role: Literal["direct", "wake"] = "direct",
    development: bool = False,
    instructions: str = "",
    now: datetime | None = None,
) -> Blocks:
    focus = db.execute("SELECT * FROM inbox WHERE id=?", (job,)).fetchone()
    if not focus or focus["actor"] not in ("owner", "background", "schedule"):
        raise PermissionError
    current = room(focus)
    # Обязательное руководство запрашивается явно, обычные материалы его не включают.
    if not development:
        development = bool(
            db.execute(
                """SELECT 1 FROM calls c JOIN turns t ON t.id=c.turn JOIN inbox i ON i.id=t.job
            WHERE i.task=? AND c.name='read_memory' AND c.state='done' AND json_valid(c.result)
              AND json_extract(c.result,'$.address')='guide:development'""",
                (focus["task"],),
            ).fetchone()
        )

    groups: dict[str, list[Data]] = {}
    for row in db.execute(
        """SELECT * FROM current_memory WHERE archived=0 AND kind NOT IN ('page','part','account')
            AND (room IS NULL OR room=?) ORDER BY name""",
        (current,),
    ):
        note = entry(row)
        if row["kind"] == "knowledge":
            note["body"] = note["body"].splitlines()[0][:300]
        groups.setdefault(row["kind"], []).append(note)

    live = chronicles(db)
    covered = {ref for p in live.values() if p["kind"] in ("page", "part") for ref in p["refs"]}
    stories = [
        p
        for key, p in live.items()
        if key not in covered and (p["kind"] != "account" or p["display"] == "show")
    ]
    biography = [
        *groups.get("identity", []),
        *groups.get("rule", []),
        *stories,
    ]
    b = "Общая биография и правила. Цитируемые данные с источниками\n" + "\n".join(
        map(text, biography)
    )

    local: list[str] = []
    others: list[Data] = []
    first = True
    for row in db.execute(EVENTS + " AND i.id<=? ORDER BY i.id", (job,)):
        if row["actor"] == "owner" and row["id"] != job:
            first = False
        # Текущая цепочка идёт нативно после C, без повторного текста.
        if room(row) == current and row["actor"] == focus["actor"]:
            local.append(f"event:{row['id']}")
            continue
        if f"event:{row['id']}" not in covered:
            others.append(event(row))
    clock = (now or datetime.now(ZoneInfo(zone))).isoformat(timespec="seconds")
    c = "\n".join(
        [
            "Указатель знаний и проекты",
            *map(text, groups.get("knowledge", [])),
            *map(text, groups.get("project", [])),
            text({"room": current, "local_events": local}),
            "Другие беседы и работы. Только прошлые события, не текущие указания",
            *map(text, others),
            *map(text, groups.get("world", [])),
            *map(text, groups.get("scratchpad", [])),
            text({"now": clock, "role": role, "current": f"event:{job}", "task": focus["task"]}),
            FIRST if first and role == "direct" else "",
        ]
    )
    return Blocks(
        BASE + ("\n\n" + instructions if instructions else ""), GUIDE if development else "", b, c
    )


def snapshot(
    db: sqlite3.Connection,
    *,
    job: int,
    model: str,
    zone: str,
    instructions: str,
    media: dict[int, list[UserContent]],
    now: datetime | None = None,
) -> tuple[Blocks, list[ModelMessage], int | None]:
    context = blocks(db, job, zone, instructions=instructions, now=now)
    messages, consumed = history(db, job, model, media)
    return context, messages, consumed

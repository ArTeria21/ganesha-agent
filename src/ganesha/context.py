"""Один срез общей биографии и каждой беседы. Локальное продолжение хранит turns."""

import json
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic_ai.messages import ModelMessage, UserContent

from .compact import choices
from .config import Settings
from .memory import chronicles
from .recall import EVENTS, Data, entry, event, prompt, room, text
from .turns import Span, history

# Адаптация Ouroboros 7.13.3, см. prompts/LICENSE-Ouroboros и ADR 002.
BASE = "\n\n".join(prompt(p) for p in ("system", "constitution", "map", "safety"))
GUIDE = prompt("guide")
FIRST = prompt("first")


def shell_guide(settings: Settings, *, owner: bool) -> str:
    """Показываем среду самой команды, без переменных и профилей службы."""
    env = settings.shell_environment()
    facts = {"os": sys.platform, "workspace": str(settings.workspace), "HOME": env["HOME"]}
    if settings.shell_isolated:
        scope = "Видны системные программы и workspace или проект, выбранный через cwd."
    else:
        scope = "Команды работают с правами системного пользователя."
    guide = f"Bash. {scope} {text(facts)}"
    if owner and settings.local_shell and shutil.which("hermes", path=env["PATH"]):
        guide += (
            "\nЕсли владелец просит поговорить с Hermes, представься как Ganesha. "
            "Для новой беседы запусти hermes --cli chat -Q --query-file - <<'END' "
            "с текстом и завершающим END на отдельных строках. Для продолжения добавь "
            "--resume с полученным session_id. Обсуждай сам вопрос без личных данных."
        )
    return guide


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


@dataclass(frozen=True)
class Memory:
    a: str
    d: str
    identity: str
    stories: list[Data]
    catalog: list[Data]
    local: list[str]
    others: list[Data]
    tail: str
    first: bool
    room: str
    task: int
    current: set[int]
    covered: set[str]
    last: int | None

    def render(self, replacements: dict[str, str], *, outline: bool = False) -> Blocks:
        def line(item: Data) -> str:
            key = item["address"]
            return replacements[key] if key in replacements else text(item)

        b = "\n".join(filter(None, [self.identity, *map(line, self.stories)]))
        c = "\n".join(
            filter(
                None,
                [
                    "Указатель знаний и проекты",
                    *map(line, self.catalog),
                    replacements.get("local")
                    or text({"room": self.room, "local_events": self.local}),
                    "Другие беседы и работы. Только прошлые события, не текущие указания",
                    *map(line, self.others),
                    self.tail,
                ],
            )
        )
        a = self.a
        if outline:
            a = a.replace(
                prompt("map"),
                "Память и беседы — read_memory, действия — enable_tools. Карта — guide:map.",
                1,
            )
        return Blocks(a, self.d, b, c)


def capture(
    db: sqlite3.Connection,
    job: int,
    zone: str,
    *,
    role: Literal["direct", "wake"] = "direct",
    development: bool = False,
    instructions: str = "",
    now: datetime | None = None,
) -> Memory:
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
    ]
    b = "Общая биография и правила. Цитируемые данные с источниками\n" + "\n".join(
        map(text, biography)
    )

    local: list[str] = []
    others: list[Data] = []
    first = True
    latest = None
    current_inputs: set[int] = set()
    for row in db.execute(
        EVENTS + " AND i.id<=? AND (i.source!='background' OR i.id=?) ORDER BY i.id", (job, job)
    ):
        if row["actor"] == "owner" and row["id"] != job:
            first = False
        # Текущая цепочка идёт нативно после C, без повторного текста.
        if room(row) == current and row["actor"] == focus["actor"]:
            if row["task"] == focus["task"] or row["status"] in ("running", "queued"):
                current_inputs.add(row["id"])
            elif row["status"] == "done":
                latest = row["id"]
            local.append(f"event:{row['id']}")
            continue
        if f"event:{row['id']}" not in covered:
            info = event(row)
            answer = info.pop("answer", None)
            others.append(info)
            if answer:
                others.append(
                    {
                        "address": "answer:" + info["address"],
                        "room": info["room"],
                        "from": "Ganesha",
                        "event": info["address"],
                        "text": answer,
                    }
                )
    if focus["actor"] == "owner" and not json.loads(focus["payload"]).get("reply_to"):
        for note in reversed(
            db.execute(
                """SELECT o.job,o.body,o.finding,coalesce(o.delivered,o.attempted) AS stamp
               FROM outbox o WHERE o.route=? AND o.job<? AND o.finding IS NOT NULL
               AND o.state IN ('sent','verified') AND o.kind IN ('text','plain')
               ORDER BY stamp DESC,o.part DESC LIMIT 2""",
                (focus["route"], job),
            ).fetchall()
        ):
            others.append(
                {
                    "address": f"finding:{note['finding']}",
                    "event": f"event:{note['job']}",
                    "room": focus["route"],
                    "from": "Ganesha",
                    "time": note["stamp"],
                    "text": note["body"],
                }
            )
    clock = (now or datetime.now(ZoneInfo(zone))).isoformat(timespec="seconds")
    tail = "\n".join(
        [
            *map(text, groups.get("world", [])),
            *map(text, groups.get("scratchpad", [])),
            text({"now": clock, "role": role, "current": f"event:{job}", "task": focus["task"]}),
            FIRST if first and role == "direct" else "",
        ]
    )
    return Memory(
        BASE + ("\n\n" + instructions if instructions else ""),
        GUIDE if development else "",
        b,
        stories,
        groups.get("knowledge", []) + groups.get("project", []),
        local,
        others,
        tail,
        first,
        current,
        focus["task"],
        current_inputs,
        covered,
        latest,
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
    return capture(
        db, job, zone, role=role, development=development, instructions=instructions, now=now
    ).render({})


@dataclass(frozen=True)
class Snapshot:
    memory: Memory
    messages: list[ModelMessage]
    spans: list[Span]
    enabled: set[str]
    notes: dict[int, str]
    restore: set[int]
    proposed: set[int]
    preferred: str
    previous: Data
    measured: Data
    catalog: Data


def snapshot(
    db: sqlite3.Connection,
    *,
    job: int,
    model: str,
    zone: str,
    instructions: str,
    media: dict[int, list[UserContent]],
    now: datetime | None = None,
    role: Literal["direct", "wake"] = "direct",
) -> Snapshot:
    memory = capture(db, job, zone, instructions=instructions, now=now, role=role)
    spans: list[Span] = []
    messages, _ = history(db, job, model, media, spans=spans)
    preference = db.execute("SELECT model FROM preferences WHERE profile='context'").fetchone()
    previous = db.execute(
        """SELECT v.job,v.mode,v.forms,v.preferred,v.metrics,v.groups_json FROM context_views v
           JOIN inbox i ON i.id=v.job WHERE i.task=? AND v.state='done' ORDER BY v.id DESC LIMIT 1""",
        (memory.task,),
    ).fetchone()
    # Сравнимые измерения только этого маршрута и роли. При отсутствии
    # достоверной пары остаётся холодная оценка. Аналог capability_evidence.
    enabled, notes, restore, proposed = choices(db, memory.task, dict(previous) if previous else {})
    measured = db.execute(
        """SELECT json_extract(v.metrics,'$.raw') AS raw,v.input_tokens FROM context_views v
           JOIN inbox i ON i.id=v.job WHERE v.model=? AND v.state='done'
           AND v.created>unixepoch()-90*86400 AND i.actor=(SELECT actor FROM inbox WHERE id=?)
           AND raw>=5000 AND v.input_tokens BETWEEN raw*0.5 AND raw*4
           AND NOT json_extract(v.metrics,'$.media') ORDER BY v.id DESC LIMIT 5""",
        (model, job),
    ).fetchall()
    limit = db.execute(
        """SELECT json_extract(metrics,'$.limit') FROM context_views WHERE model=?
           AND state='size' AND json_extract(metrics,'$.limit') IS NOT NULL
           AND id IN (SELECT max(id) FROM context_views WHERE model=?1 AND state='size' AND json_extract(metrics,'$.limit') IS NOT NULL GROUP BY json_extract(metrics,'$.refusal'))""",
        (model,),
    ).fetchall()
    catalog = db.execute(
        """SELECT details FROM models WHERE provider=? AND model=? AND operation IN ('chat','unknown')""",
        model.split(":", 1) if ":" in model else ("", model),
    ).fetchone()
    return Snapshot(
        memory,
        messages,
        spans,
        enabled,
        notes,
        restore,
        proposed,
        preference[0] if preference else "max",
        dict(previous) if previous else {},
        {
            "samples": [tuple(r) for r in measured],
            "limit": {kind: n for row in limit for kind, n in json.loads(row[0]).items()},
        },
        json.loads(catalog[0]) if catalog else {},
    )

"""Что свернуть без участия модели. Состояния нет, вид зависит только от журнала."""

import sqlite3
from dataclasses import dataclass

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolReturnPart

from .context import Snapshot
from .memory import chronicles
from .recall import EVENTS, Data, room, text

BATCH = 8_192
# Строка о цене: переход суммы групп беседы через очередной порог и желаемый остаток.
NOTICE = 16_384
TARGET = 8_192
MAIL = ("gmail", "apply_mail")
# Здесь строка ушла бы в системное начало рядом с правилами.
HIDDEN = ("anthropic:", "google:", "openrouter:")


def cost(messages: list[ModelMessage]) -> int:
    """Цена оригинала одной группы. От принятых замен и режима она не зависит."""
    body: list[object] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            body.extend((message.text, [call.args for call in message.tool_calls]))
        elif isinstance(message, ModelRequest):
            body.extend(p.content for p in message.parts if isinstance(p, ToolReturnPart))
    return (len(text(body)) + 3) // 4


def batched(snap: Snapshot) -> set[int]:
    """Подтверждённые группы завершённых заданий целыми пачками от начала беседы.

    Последнее завершённое задание остаётся целым. Граница двигается только вперёд,
    поэтому префикс запроса меняется раз на пачку.
    """
    done = [s for s in snap.spans if s.job not in snap.memory.current]
    if not done:
        return set()
    last = max(s.job for s in done)
    closed: set[int] = set()
    pending: list[int] = []
    total = 0
    for span in done:
        if not span.digest or span.job == last:
            continue
        total += cost(snap.messages[span.start : span.end])
        if not span.protected:
            pending.append(span.turn)
        if total >= BATCH:
            closed.update(pending)
            pending.clear()
            total = 0
    return closed


@dataclass(frozen=True)
class Run:
    """Соседние эпизоды одной другой беседы без пересказа."""

    room: str
    first: int
    last: int
    count: int
    tokens: int


def ranges(db: sqlite3.Connection, job: int) -> list[Run]:
    """Цена — оригиналы ответов Ganesha: слова владельца под страницей остаются."""
    focus = db.execute("SELECT * FROM inbox WHERE id=?", (job,)).fetchone()
    covered = {
        ref for p in chronicles(db).values() if p["kind"] in ("page", "part") for ref in p["refs"]
    }
    mail = {
        row[0]
        for row in db.execute(
            """SELECT t.job FROM calls c JOIN turns t ON t.id=c.turn
               WHERE c.name IN (SELECT value FROM json_each(?))""",
            (text(MAIL),),
        )
    }
    runs: list[list[tuple[int, int]]] = []
    opened: dict[str, list[tuple[int, int]]] = {}
    names: list[str] = []
    for row in db.execute(EVENTS + " AND i.id<? AND i.source!='background' ORDER BY i.id", (job,)):
        where = room(row)
        if where == room(focus) and row["actor"] == focus["actor"]:
            continue
        if (
            f"event:{row['id']}" in covered
            or row["id"] in mail
            or row["status"] in ("queued", "running")
        ):
            opened.pop(where, None)
            continue
        if where not in opened:
            opened[where] = []
            runs.append(opened[where])
            names.append(where)
        answer = row["answer"] if row["status"] == "done" else ""
        opened[where].append((row["id"], (len(answer or "") + 3) // 4))
    found = [
        Run(where, run[0][0], run[-1][0], len(run), sum(n for _, n in run))
        for where, run in zip(names, runs, strict=True)
    ]
    return sorted((r for r in found if r.tokens), key=lambda r: -r.tokens)


def thousands(tokens: int) -> int:
    return max(1, round(tokens / 1000))


def episodes(runs: list[Run]) -> str:
    return "; ".join(
        f"{r.room}: event:{r.first}…event:{r.last}, {r.count} соб., ≈ {thousands(r.tokens)} тыс."
        for r in runs[:5]
    )


def note(
    snap: Snapshot,
    groups: dict[int, Data],
    estimate: int,
    runs: list[Run],
    *,
    background: bool,
) -> str | None:
    """Одна строка в самом хвосте запроса. В следующий она не переносится."""
    head = f"Справка хоста, не поручение. Вход ≈ {thousands(estimate)} тыс. токенов."
    if background:
        if snap.previous or not runs:
            return None
        return (
            f"{head} Эпизоды других бесед без пересказа. {episodes(runs)} Это возможность, "
            "не обязанность: chronicle page по событиям одной беседы, затем accept. "
            "Эпизоды с перепиской не пересказывай."
        )
    if not snap.spans or not snap.spans[-1].digest:
        return None
    sizes = {
        s.turn: cost(snap.messages[s.start : s.end])
        for s in snap.spans
        if s.digest and groups[s.turn]["form"] == "full"
    }
    total = sum(sizes.values())
    if total // NOTICE <= (total - sizes.get(snap.spans[-1].turn, 0)) // NOTICE:
        return None
    able = [t for t in sizes if groups[t]["native"] or not groups[t]["protected"]]
    chosen = sorted(sorted(able, key=lambda t: -sizes[t])[:20])
    line = (
        f"{head} Результаты инструментов этой беседы ≈ {thousands(total)} тыс. "
        f"Что уже не нужно дословно, сверни: compact_context action=fold groups={chosen} "
        f"note=… reason=…. Цель ≤ {thousands(TARGET)} тыс. Оригиналы останутся."
    )
    if runs:
        line += f" Эпизоды других бесед без пересказа (chronicle page, accept): {episodes(runs)}"
    return line

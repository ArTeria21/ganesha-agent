"""Данные собственного времени. Читаем журнал и текущие редакции без отдельной истории."""

import re
import sqlite3
from datetime import datetime
from itertools import pairwise
from statistics import median

from .recall import TIME, Data
from .tools import ToolFailure
from .work import active

SAMPLE = 256
PAGE = 3
OWNER = f"""SELECT {TIME} AS stamp FROM inbox m
    WHERE actor='owner' AND status!='forgotten' AND source NOT IN ('timer','background')
    AND id<=? AND {TIME} BETWEEN 0 AND ?"""
# frontier отличает собственное время от task даже после удаления расписания.
PUBLICATION = """CROSS JOIN runs r ON r.job=o.job CROSS JOIN inbox i ON i.id=o.job
    WHERE o.finding IS NOT NULL AND o.kind IN ('text','plain') AND o.job<=?
    AND r.frontier IS NOT NULL AND r.manual IS NULL AND i.status!='forgotten'"""


def contact(db: sqlite3.Connection, job: int, now: datetime) -> Data:
    end = now.timestamp()

    def elapsed(stamp: float) -> Data:
        return {
            "at": datetime.fromtimestamp(stamp, now.tzinfo).isoformat(timespec="seconds"),
            "elapsed_seconds": int(end - stamp),
        }

    first = db.execute(OWNER + " ORDER BY stamp LIMIT 1", (job, end)).fetchone()
    sample = db.execute(OWNER + " ORDER BY stamp DESC LIMIT ?", (job, end, SAMPLE)).fetchall()
    dates = sorted({datetime.fromtimestamp(r[0], now.tzinfo).date() for r in sample})
    gaps = [(b - a).days for a, b in pairwise(dates)]
    rhythm: Data = {
        "last_n_inputs": len(sample),
        "limit": SAMPLE,
        "active_dates": len(dates),
        "completed_gaps": len(gaps),
        "median_days": None,
    }
    if dates:
        rhythm.update(since=str(dates[0]), open_days=(now.date() - dates[-1]).days)
    if len(gaps) >= 2:
        typical = median(gaps)
        rhythm.update(median_days=typical, difference_days=rhythm["open_days"] - typical)

    sent = db.execute(
        "SELECT o.job,o.state,o.delivered,o.attempted FROM outbox o INDEXED BY published_time "
        + PUBLICATION
        + """ AND o.state IN ('sent','verified')
            ORDER BY coalesce(o.delivered,o.attempted) DESC,o.job DESC LIMIT 1""",
        (job,),
    ).fetchone()
    unknown = db.execute(
        "SELECT o.job,o.attempted FROM outbox o INDEXED BY unknown_time "
        + PUBLICATION
        + " AND o.state='unknown' ORDER BY o.attempted DESC,o.job DESC LIMIT 1",
        (job,),
    ).fetchone()
    result: Data = {
        "zone": str(now.tzinfo),
        "first_available": elapsed(first[0]) if first else None,
        "last_incoming": elapsed(sample[0][0]) if sample else None,
        "rhythm": rhythm,
        "last_confirmed_wake": None,
    }
    if sent:
        item: Data = {"event": f"event:{sent['job']}", "state": sent["state"]}
        if sent["delivered"] is not None:
            item["sent"] = elapsed(sent["delivered"])
        elif sent["attempted"] is not None:
            item["attempt_only"] = elapsed(sent["attempted"])
        result["last_confirmed_wake"] = item
    if unknown:
        result["unknown_delivery"] = {
            "event": f"event:{unknown['job']}",
            "attempt": elapsed(unknown[1]) if unknown[1] is not None else None,
        }
    return result


# В cue явно указаны происхождение и (для задания) редакция расписания.
CUE = re.compile(r"(decision|promise|hypothesis|joint)(?:@([1-9][0-9]{0,17}))?")
IDEAS = """SELECT id, cue, happened, substr(body,1,241) AS brief
    FROM memories m INDEXED BY wake_ideas
    WHERE id=(SELECT max(id) FROM memories WHERE name=m.name)
    AND name GLOB 'knowledge/intent-*' AND kind='knowledge' AND room IS NULL
    AND archived=0 AND cue IN ('decision','promise','hypothesis','joint')
    AND id<? ORDER BY id DESC LIMIT ?"""
PLANS = """SELECT id,revision,state,kind,rule,zone FROM plans
    WHERE state IN ('on','paused') AND kind!='wake' AND id<? ORDER BY id DESC LIMIT ?"""


def in_agenda(note: sqlite3.Row) -> bool:
    name: str = note["name"]
    match = CUE.fullmatch(note["cue"])
    if not match:
        return False
    if match[2]:
        return bool(re.fullmatch(r"knowledge/plan-[1-9][0-9]*", name))
    return name.startswith("knowledge/intent-")


def basis(note: sqlite3.Row, origin: str) -> Data:
    brief = note["brief"]
    return {
        "address": f"memo:{note['id']}",
        "origin": origin,
        "reviewed_on": note["happened"],
        "summary": brief[:240] + ("…" if len(brief) > 240 else ""),
    }


def plan(db: sqlite3.Connection, row: sqlite3.Row, job: int) -> Data:
    item = dict(row)
    item["basis"] = None
    # Не открываем scheduled_jobs, его body, название из текста, маршрут или профиль.
    source = db.execute(
        """SELECT i.id FROM plan_inputs a JOIN inbox i ON i.id=a.job
        WHERE a.plan=? AND a.job<=? AND i.actor='owner' AND i.status!='forgotten'
        AND i.source!='timer' ORDER BY a.job DESC LIMIT 1""",
        (row["id"], job),
    ).fetchone()
    if source:
        item["input"] = f"event:{source[0]}"
    if row["kind"] == "task":
        run = db.execute(
            """SELECT r.job,r.outcome FROM runs r JOIN inbox i ON i.id=r.job
            WHERE r.job=(SELECT max(job) FROM runs WHERE plan=? AND job<=?)
            AND r.revision=? AND i.source='background' AND i.status!='forgotten'""",
            (row["id"], job, row["revision"]),
        ).fetchone()
        if run:
            item.update(run=f"event:{run['job']}", outcome=run["outcome"])
    note = db.execute(
        """SELECT id,cue,happened,substr(body,1,241) AS brief FROM current_memory
           WHERE id=(SELECT max(id) FROM memories WHERE name=?) AND kind='knowledge' AND archived=0 AND room IS NULL""",
        (f"knowledge/plan-{row['id']}",),
    ).fetchone()
    if note and (match := CUE.fullmatch(note["cue"])):
        if match[2] == str(row["revision"]):
            item["basis"] = basis(note, match[1])
        elif match[2]:
            item["obsolete"] = f"memo:{note['id']}"
    return item


def page(db: sqlite3.Connection, job: int, section: str, before: int = 2**63 - 1) -> Data:
    rows = db.execute(PLANS if section == "plans" else IDEAS, (before, PAGE + 1)).fetchall()
    result: Data = {
        "items": [
            plan(db, row, job) if section == "plans" else basis(row, row["cue"])
            for row in rows[:PAGE]
        ]
    }
    if len(rows) > PAGE:
        result["read_memory"] = f"wake:{section}:{rows[PAGE - 1]['id']}"
    return result


def continuation(db: sqlite3.Connection, job: int, address: str) -> Data:
    match = re.fullmatch(r"wake:(plans|ideas):([1-9][0-9]{0,18})", address)
    if (
        not match
        or int(match[2]) >= 2**63
        or not active(db, job)
        or not db.execute(
            """SELECT 1 FROM runs r JOIN plans p ON p.id=r.plan WHERE r.job=? AND r.ended IS NULL
           AND p.kind='wake' AND p.state='on' AND p.revision=r.revision""",
            (job,),
        ).fetchone()
    ):
        raise ToolFailure("Нет действующего пробуждения или неверный адрес.")
    return page(db, job, match[1], int(match[2]))

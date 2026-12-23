"""Один таймер службы. Слот живёт в SQLite, ожидания и сетевые обращения — снаружи."""

import asyncio
import sqlite3
import time
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from . import background, google_api
from .config import Settings
from .db import Database
from .schedule import enqueue, get
from .timetable import ONCE, local, next_due, timezone
from .tools import Rejected, ToolFailure
from .work import active, claim, finish, mark_interrupted, settle

if TYPE_CHECKING:
    from .engine import Engine

RUN = """SELECT r.*,p.cursor,p.title,p.kind,p.body,p.zone,p.route,
         p.revision=r.revision AND p.state!='deleted' AS current
         FROM runs r JOIN plans p ON p.id=r.plan"""
BACKOFF = (60, 300)


def current(db: sqlite3.Connection, job: int) -> bool:
    row = db.execute(RUN + " WHERE r.job=?", (job,)).fetchone()
    if not row or not row["current"]:
        return False
    return bool(not row["ended"] or row["kind"] != "google_access" or row["alert_profile"])


def close(db: sqlite3.Connection, run: sqlite3.Row, now: int, outcome: str) -> None:
    db.execute(
        "UPDATE runs SET outcome=?,ended=?,retry_at=0 WHERE job=?", (outcome, now, run["job"])
    )
    if run["current"] and not run["manual"]:
        reschedule(db, run["plan"], max(now, run["due"]))


def reschedule(db: sqlite3.Connection, number: int, now: int) -> None:
    plan = get(db, number)
    due = None
    if not ONCE.fullmatch(plan["rule"]):
        due = next_due(plan["rule"], timezone(plan["zone"]), now)
    db.execute(
        "UPDATE plans SET next_at=?,state=? WHERE id=?", (due, "on" if due else "done", number)
    )


def forget_run(db: sqlite3.Connection, job: int) -> None:
    # При восстановлении копии журнал может опережать последнюю попытку.
    run = db.execute(RUN + " WHERE r.job=?", (job,)).fetchone()
    if run and run["ended"] is None:
        close(db, run, int(time.time()), "forgotten")
    if run and run["alert_profile"]:
        db.execute("UPDATE runs SET alert_profile=NULL WHERE job=?", (job,))


def complete(db: sqlite3.Connection, job: int, now: int, outcome: str, result: str) -> None:
    run = db.execute(RUN + " WHERE r.job=? AND r.ended IS NULL", (job,)).fetchone()
    if not run:
        return
    if not run["current"] or not active(db, job):
        settle(db, job)
        close(db, run, now, "interrupted" if run["started"] else "cancelled")
        return
    retries = run["attempts"] - 1
    if outcome == "temporary" and retries < len(BACKOFF):
        db.execute("UPDATE runs SET retry_at=? WHERE job=?", (now + BACKOFF[retries], job))
        db.execute("UPDATE inbox SET status='queued',answer=? WHERE id=?", (result, job))
        return
    alert = None
    if run["kind"] == "reminder":
        label = "Пробное напоминание" if run["manual"] else "Напоминание"
        alert = f"{label} №{run['plan']} · {local(run['due'], run['zone'])}\n{result}"
    elif outcome != "ok":
        profile = run["body"]
        if not db.execute(
            "SELECT 1 FROM runs WHERE alert_profile=? AND outcome=?", (profile, outcome)
        ).fetchone():
            google_api.clear_alert(db, profile)
            db.execute("UPDATE runs SET alert_profile=? WHERE job=?", (profile, job))
            alert = f"{run['title']} · задание №{run['plan']}\n{result}"
    finish(db, job, "done" if outcome == "ok" else "failed", result)
    close(db, run, now, outcome)
    if alert:
        db.execute(
            "INSERT INTO outbox(job,part,route,body) VALUES (?,0,?,?)", (job, run["route"], alert)
        )


def recover(db: sqlite3.Connection) -> None:
    """Прерванную сетевую проверку не запускаем заново при каждом старте."""
    db.execute("UPDATE runs SET retry_at=0 WHERE outcome='budget' AND ended IS NULL")
    # Прерванную генерацию или запрос помощнику не оплачиваем ещё раз.
    interrupted = db.execute("""SELECT id FROM inbox i WHERE source='background' AND status='running'
            AND ((SELECT state FROM context_views WHERE job=i.id ORDER BY id DESC LIMIT 1) IN ('sending','cancelled')
            OR EXISTS (SELECT 1 FROM costs WHERE job=i.id AND state='reserved')
            OR EXISTS (SELECT 1 FROM calls c JOIN turns t ON t.id=c.turn WHERE t.job=i.id
                        AND c.name='background_opinion' AND c.state='started'))""").fetchall()
    for (job,) in interrupted:
        finish(db, job, "failed", "Фоновый запрос прерван. Оплата требует сверки.")
    for (job,) in db.execute(
        "SELECT id FROM inbox WHERE source='timer' AND status='running'"
    ).fetchall():
        complete(
            db,
            job,
            int(time.time()),
            "interrupted",
            "Проверка прервана. Состояние доступа неизвестно.",
        )


class ModelRun(NamedTuple):
    job: int
    payload: str


def tick(db: sqlite3.Connection, now: int) -> tuple[list[tuple[int, str]], int | None]:
    for row in db.execute(
        """SELECT * FROM plans p WHERE state='on' AND next_at<=?
        AND NOT EXISTS (SELECT 1 FROM runs WHERE plan=p.id AND ended IS NULL)
        ORDER BY next_at,p.id""",
        (now,),
    ).fetchall():
        if enqueue(db, row, row["next_at"]) is None:
            # Копия старше журнала удалений. Забытый запуск не восстанавливать.
            reschedule(db, row["id"], now)

    checks: list[tuple[int, str]] = []
    for row in db.execute(
        RUN
        + """ JOIN inbox i ON i.id=r.job
        WHERE r.ended IS NULL AND i.status='queued' AND r.retry_at<=? ORDER BY r.job""",
        (now,),
    ).fetchall():
        job = row["job"]
        if not (payload := claim(db, job)):
            continue
        if row["outcome"] == "budget":
            mark_interrupted(db, job)
        db.execute(
            "UPDATE runs SET started=coalesce(started,?),attempts=attempts+1,retry_at=0,outcome=NULL WHERE job=?",
            (now, job),
        )
        if row["kind"] == "reminder":
            complete(db, job, now, "ok", row["body"])
        elif row["kind"] in background.KINDS:
            checks.append(ModelRun(job, payload))
        else:
            checks.append((job, row["body"]))
    alarm = db.execute("""SELECT min(t) FROM (
        SELECT next_at AS t FROM plans p WHERE state='on'
           AND NOT EXISTS (SELECT 1 FROM runs WHERE plan=p.id AND ended IS NULL)
        UNION ALL SELECT retry_at FROM runs WHERE ended IS NULL AND retry_at>0)""").fetchone()[0]
    return checks, alarm


async def check(store: Database, settings: Settings, job: int, profile: str) -> None:
    def valid(db: sqlite3.Connection) -> None:
        if not active(db, job) or not current(db, job):
            raise Rejected("Задание отменено.")

    try:
        result = await store.watched(
            valid, lambda: google_api.check_access(settings, store, profile)
        )
        outcome = "ok"
    except google_api.RetryLater as exc:
        outcome, result = "temporary", str(exc)
    except google_api.Inconclusive as exc:
        outcome, result = "unknown", str(exc)
    except ToolFailure:
        outcome, result = (
            "access",
            (
                "Проверьте подключение Google. Если нужен повторный вход, попросите подключить Google в чате."
            ),
        )
    except (OSError, ValueError):
        outcome, result = "error", "Проверьте локальный профиль Google."
    await store.run(lambda db: complete(db, job, int(time.time()), outcome, result))


async def serve(engine: "Engine") -> None:
    store = engine.store
    async with asyncio.TaskGroup() as tasks:
        while True:
            changed = store.changed
            checks, alarm = await store.run(partial(tick, now=int(time.time())))
            for check_run in checks:
                job, data = check_run
                if isinstance(check_run, ModelRun):
                    tasks.create_task(engine.run_claimed(job, data), name=f"background {job}")
                else:
                    tasks.create_task(
                        check(store, engine.settings, job, data), name=f"access {job}"
                    )
            # Пересмотреть срок после сна машины или изменения часов.
            try:
                async with asyncio.timeout(min(60, max(0, alarm - time.time())) if alarm else None):
                    await changed.wait()
            except TimeoutError:
                pass

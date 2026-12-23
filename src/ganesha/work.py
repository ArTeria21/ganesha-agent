"""Переходы работы внутри транзакции SQLite. Никакого сетевого ожидания."""

import json
import sqlite3

CONFIRMED = ("apply_mail", "apply_event")
PREPARED = ("install_skill", "connect_mcp")
UNCERTAIN = "Результат действия неизвестен. Сверьте его. Автоматического повтора не будет."
TIMEOUT = "Истёк лимит времени команды."


def active(db: sqlite3.Connection, job: int) -> bool:
    return (
        db.execute(
            "SELECT 1 FROM inbox WHERE id=? AND status='running' AND stop IS NULL", (job,)
        ).fetchone()
        is not None
    )


def finish(db: sqlite3.Connection, job: int, state: str, answer: str | None = None) -> None:
    if (
        state in ("cancelled", "superseded")
        and db.execute(
            "UPDATE inbox SET stop=coalesce(stop,?) WHERE id=? AND status='running'", (state, job)
        ).rowcount
    ):
        # Веткой владеет исполнитель до выхода из текущего шага.
        return
    row = db.execute(
        "SELECT stop FROM inbox WHERE id=? AND status IN ('queued','running')", (job,)
    ).fetchone()
    if row and row["stop"] is None:
        _close(db, job, state, answer)


def settle(db: sqlite3.Connection, job: int) -> None:
    """Вызывать после завершения всех задач исполнителя или при восстановлении."""
    row = db.execute("SELECT stop FROM inbox WHERE id=? AND status='running'", (job,)).fetchone()
    if row and row["stop"]:
        _close(db, job, row["stop"])
    elif row:
        _close(db, job, "failed", "Исполнитель прерван.")


def _close(db: sqlite3.Connection, job: int, state: str, answer: str | None = None) -> None:
    # Сам вызов может лишь читать данные. Ниже учитываем фактический старт записи.
    db.execute(
        """UPDATE calls SET state='cancelled',result='Вызов отменён' WHERE state='started'
           AND (name IN (SELECT value FROM json_each(?)) OR (name='a2a_action' AND action IS NULL))
           AND turn IN (SELECT id FROM turns WHERE job=?)""",
        (json.dumps(CONFIRMED + PREPARED), job),
    )
    db.execute(
        """UPDATE calls SET
           result=CASE WHEN state='started' AND effect='write' THEN ? ELSE 'Вызов отменён' END,
           state=CASE WHEN state='started' AND effect='write' THEN 'unknown' ELSE 'cancelled' END
           WHERE turn IN (SELECT id FROM turns WHERE job=?) AND result IS NULL""",
        (UNCERTAIN, job),
    )
    # При истёкшем решении или утрате доступа после рестарта начатая
    # сетевая операция по-прежнему требует сверки.
    db.execute(
        """UPDATE calls SET state='unknown',result=?
              WHERE (turn,ordinal) IN (SELECT turn,ordinal FROM actions WHERE job=? AND state='started')
                AND resolution IS NULL""",
        (UNCERTAIN, job),
    )
    unknown = db.execute(
        """SELECT name,result FROM calls JOIN turns ON turns.id=calls.turn
            WHERE job=? AND state='unknown' AND resolution IS NULL""",
        (job,),
    ).fetchone()
    if unknown:
        state = "uncertain"
        reason = (
            TIMEOUT + " "
            if unknown["name"] == "shell" and (unknown["result"] or "").startswith(TIMEOUT)
            else ""
        )
        answer = f"Задание {job}. {reason}{UNCERTAIN} Подробности в ganesha inspect {job}."
    if answer and db.execute("SELECT 1 FROM decisions WHERE job=?", (job,)).fetchone():
        from .consent import with_receipts

        answer = with_receipts(db, job, answer, state)
    if answer and state == "failed":
        from .schedule import describe

        for (result,) in db.execute(
            """SELECT result FROM calls c JOIN turns t ON t.id=c.turn
               WHERE t.job=? AND c.name='schedule_job' AND c.state='done' AND NOT c.reused
               ORDER BY c.turn,c.ordinal""",
            (job,),
        ):
            answer += "\nУже применено · " + describe(json.loads(result))
    row = db.execute(
        """UPDATE inbox SET status=?,answer=? WHERE id=? RETURNING route,actor""",
        (state, answer, job),
    ).fetchone()
    if row["actor"] == "owner":
        db.execute("INSERT OR IGNORE INTO activity(job) VALUES(?)", (job,))
    if row["actor"] == "background":
        from . import background

        background.finish(db, job, state)
    if answer and row["actor"] in ("owner", "control"):
        db.execute(
            "INSERT INTO outbox(job,part,route,body) VALUES (?,0,?,?)", (job, row["route"], answer)
        )


def resolve(db: sqlite3.Connection, job: int, outcome: str) -> None:
    from .coding_worker import resolve as resolve_coding

    if resolve_coding(db, job, outcome):
        return
    if (
        outcome not in ("applied", "absent")
        or not db.execute(
            """UPDATE calls SET resolution=? WHERE state='unknown' AND resolution IS NULL
           AND turn IN (SELECT id FROM turns WHERE job=?)""",
            (outcome, job),
        ).rowcount
    ):
        raise RuntimeError("У задания нет ожидающего сверки действия")
    verdict = "выполнено" if outcome == "applied" else "не выполнено"
    db.execute(
        "UPDATE inbox SET status='resolved',answer=? WHERE id=?",
        (f"Владелец сверил результат: {verdict}.", job),
    )
    db.execute("UPDATE outbox SET state='cancelled' WHERE job=? AND state='pending'", (job,))


def interrupt(db: sqlite3.Connection, route: str) -> None:
    db.execute(
        """UPDATE inbox SET stop='superseded' WHERE route=? AND status='running'
               AND actor='owner' AND stop IS NULL""",
        (route,),
    )


def claim(db: sqlite3.Connection, job: int) -> str | None:
    row = db.execute(
        "SELECT route,actor,payload FROM inbox WHERE id=? AND status='queued'", (job,)
    ).fetchone()
    if not row:
        return None
    if (
        row["actor"] == "owner"
        and db.execute(
            "SELECT 1 FROM inbox WHERE route=? AND actor='owner' AND id>?",
            (row["route"], job),
        ).fetchone()
    ):
        finish(db, job, "superseded")
        return None
    if db.execute(
        """SELECT 1 FROM inbox WHERE route=? AND (status='running' OR (status='queued' AND id<?))""",
        (row["route"], job),
    ).fetchone():
        return None
    db.execute("UPDATE inbox SET status='running' WHERE id=?", (job,))
    return str(row["payload"])


def mark_interrupted(db: sqlite3.Connection, job: int) -> None:
    """При возобновлении сверить уже выполненные действия, даже если у модели новые ID."""
    db.execute(
        """UPDATE turns SET interrupted=1 WHERE id=(
           SELECT max(id) FROM turns WHERE job=? AND problem IS NULL)""",
        (job,),
    )


def recover(db: sqlite3.Connection) -> None:
    """Вызывать при старте под блокировкой, до запуска обработчиков."""
    from .scheduler import recover as recover_timers

    recover_timers(db)
    db.execute("UPDATE context_views SET state='unknown' WHERE state='sending'")
    db.execute("UPDATE costs SET state='unknown',error='Запрос прерван' WHERE state='reserved'")
    db.execute("UPDATE web SET state='unknown',error='Запрос прерван' WHERE state='started'")
    # Поддерживаем только чтения MCP. После обрыва завершаем их без автоматической
    # переотправки. Новое обращение к справочнику не требует ручной сверки.
    db.execute("""UPDATE calls SET state='failed',result='Чтение MCP прервано. Вызов не повторялся.'
        WHERE state='started' AND effect='read' AND name GLOB 'mcp__*'""")
    # До фиксации action участнику A2A не отправляли команду.
    db.execute("""UPDATE calls SET state='failed',result='Проверка A2A прервана, команда не отправлена.'
        WHERE name='a2a_action' AND action IS NULL AND state='started'""")
    # Начатый ответ входящему участнику мог быть оплачен. Не заказываем его второй раз.
    db.execute("""UPDATE inbox SET status='failed',answer='Подготовка ответа прервана.'
                WHERE actor='peer' AND status='running'""")
    # Подготовка пакета не переключает версию. Не платим ещё раз за прерванную проверку.
    db.execute(
        """UPDATE calls SET state='rejected',result='Проверка прервана, версия не установлена. Нужен новый запрос.'
                  WHERE state='started' AND name IN (SELECT value FROM json_each(?))""",
        (json.dumps(PREPARED),),
    )
    # Подтверждённое действие возобновляется по журналу отдельных попыток.
    # До первой записи в журнале сетевых изменений быть не могло.
    db.execute(
        """UPDATE calls SET state='pending' WHERE state='started'
                  AND name IN (?,?) AND turn IN (
                    SELECT t.id FROM turns t JOIN inbox i ON t.job=i.id
                    JOIN decisions d ON d.job=i.id WHERE i.status='running' AND i.stop IS NULL)""",
        CONFIRMED,
    )
    # Повтор правки по номеру не создаёт нового сообщения.
    db.execute("""UPDATE outbox SET state='pending' WHERE state='sending'
                  AND message_id IS NOT NULL AND kind IN ('progress','summary')""")
    db.execute(
        "UPDATE outbox SET state='unknown',error='Прервано при отправке' WHERE state='sending'"
    )
    db.execute("""UPDATE outbox SET state='cancelled' WHERE state='pending'
                  AND job IN (SELECT job FROM outbox WHERE part>=0 AND state IN ('unknown','failed'))""")
    for row in db.execute("SELECT id,stop FROM inbox WHERE status='running'").fetchall():
        job = row["id"]
        if row["stop"]:
            settle(db, job)
        elif db.execute(
            """SELECT 1 FROM calls JOIN turns ON turns.id=calls.turn
               WHERE job=? AND state='started' AND effect='write'""",
            (job,),
        ).fetchone():
            finish(db, job, "uncertain", UNCERTAIN)
        else:
            db.execute(
                """UPDATE calls SET state='pending' WHERE state='started' AND effect='read'
                   AND turn IN (SELECT id FROM turns WHERE job=?)""",
                (job,),
            )
            mark_interrupted(db, job)
            db.execute("UPDATE inbox SET status='queued' WHERE id=?", (job,))

"""Один процесс coding-агента на службу. Обычная реплика не останавливает его ход."""

import asyncio
import json
import sqlite3
import time
from functools import partial
from typing import Any

from . import coding, coding_files, evolution, releases
from .codex_cli import AppServer, Refused, alive, occupied, version
from .coding_protocol import Dialogue, Update, connect
from .config import Settings
from .db import Database
from .recall import text
from .tools import Rejected


def event(db: sqlite3.Connection, job: int, update: Update) -> None:
    if update.kind == "pi_receipt" and update.packet:
        db.execute("UPDATE coding SET turn=? WHERE job=?", (update.packet["id"], job))
        return
    if update.kind == "resolved" and update.packet:
        db.execute(
            """UPDATE coding_notes SET used=1 WHERE run=? AND used=0
           AND kind IN ('permission','question') AND json_extract(packet,'$.id')=?""",
            (job, update.packet["id"]),
        )
        return
    if update.kind != "event":
        coding.notice(db, job, update.kind, update.body, update.packet)
    previous = json.loads(db.execute("SELECT events FROM coding WHERE job=?", (job,)).fetchone()[0])
    previous.append(
        update.body[:250]
        if update.kind not in ("permission", "question", "async")
        else "Ожидается ответ владельца."
    )
    db.execute(
        "UPDATE coding SET events=?,stamp=unixepoch() WHERE job=?", (text(previous[-16:]), job)
    )


type Command = tuple[str, dict[str, Any], str] | float | None


def control(db: sqlite3.Connection, job: int) -> Command:
    """Решение на передачу или время до автоматического отказа."""
    if db.execute("SELECT stop FROM coding WHERE job=?", (job,)).fetchone()[0]:
        return "stop", {}, ""
    row = db.execute(
        """SELECT n.*,i.payload,o.delivered,o.state
            FROM coding_notes n LEFT JOIN inbox i ON i.id=n.reply LEFT JOIN outbox o ON n.job=o.job AND o.part=0
            WHERE n.run=? AND n.used=0 AND (n.reply IS NOT NULL OR (n.kind='permission'
              AND (o.state NOT IN ('pending','sending') OR json_extract(n.packet,'$.revoked'))))
            ORDER BY (n.kind='permission' AND (json_extract(n.packet,'$.revoked') IS 1
                      OR json_extract(i.payload,'$.text') IS '/deny')) DESC,
                     n.reply IS NULL,n.reply,o.delivered LIMIT 1""",
        (job,),
    ).fetchone()
    if not row:
        return None
    packet = json.loads(row["packet"])
    words = packet.get("text") or (
        json.loads(row["payload"])["text"].strip() if row["payload"] else ""
    )
    kind = row["kind"]
    if kind == "steer" and coding.earlier_correction(db, job, row["reply"]):
        return None
    if kind in ("steer", "question", "async"):
        # Запрос мог открыться между постановкой уточнения и его передачей.
        coding.revoke_permissions(db, job)
    if kind == "permission":
        remaining = (
            0
            if packet.get("revoked")
            else (row["delivered"] or 0) + coding.PERMISSION_TTL - time.time()
        )
        if remaining > 0 and not row["reply"]:
            return remaining
        if remaining <= 0 or (
            words == "/allow"
            and db.execute(
                """SELECT 1 FROM inbox i JOIN inbox j ON i.route=j.route AND i.session=j.session
                WHERE j.id=? AND i.id>j.id AND i.actor='owner' AND i.status IN ('queued','running') LIMIT 1""",
                (job,),
            ).fetchone()
        ):
            kind = "decline"
    db.execute("UPDATE coding_notes SET used=1 WHERE job=?", (row["job"],))
    return kind, packet, words


async def wait_event(
    client: AppServer, changed: asyncio.Event, delay: float
) -> dict[str, Any] | None:
    if client.events:
        return await client.event()
    data = asyncio.create_task(client.event())
    notice = asyncio.create_task(changed.wait())
    try:
        await asyncio.wait((data, notice), timeout=delay, return_when=asyncio.FIRST_COMPLETED)
    finally:
        data.cancel()
        notice.cancel()
        await asyncio.gather(data, notice, return_exceptions=True)
    return None if data.cancelled() else data.result()


async def follow(store: Database, job: int, dialogue: Dialogue, until: float) -> Update:
    stopping = False
    async with asyncio.timeout(None) as deadline:
        while True:
            changed = store.changed
            left = until - asyncio.get_running_loop().time()
            command: Command = None
            if not stopping:
                if left <= 0:
                    command = ("stop", {}, "")
                elif not dialogue.client.events:
                    command = await store.run(lambda db: control(db, job))
            if isinstance(command, float):
                left = min(left, command)
            elif command:
                kind, packet, words = command
                if kind == "stop":
                    stopping = True
                    deadline.reschedule(asyncio.get_running_loop().time() + 5)
                    try:
                        await dialogue.stop()
                    except Refused:
                        pass  # Одновременно могло прийти завершение. Дождёмся факта.
                else:
                    try:
                        if kind == "decline":
                            await dialogue.reply("permission", packet, "/deny")
                            note = "Команда отклонена. Срок разрешения истёк, нет доставки или есть уточнение."
                        else:
                            note = await dialogue.reply(kind, packet, words)
                    except Refused:
                        note = "Исполнитель не принял уточнение в этот ход."
                    await store.run(partial(event, job=job, update=Update("receipt", note)))
                    continue
            data = await wait_event(dialogue.client, changed, 5 if stopping else left)
            if data is None or not (observed := await dialogue.event(data)):
                continue
            if observed.kind in ("done", "cancelled", "failed"):
                if stopping and observed.kind == "cancelled" and left <= 0:
                    observed.body = "Истёк лимит времени. " + observed.body
                return observed
            await store.run(partial(event, job=job, update=observed))


def resolve(db: sqlite3.Connection, job: int, outcome: str) -> bool:
    row = db.execute("SELECT * FROM coding WHERE job=? AND state='check'", (job,)).fetchone()
    if not row or outcome not in ("applied", "absent"):
        return False
    if alive(row["pid"]):
        raise RuntimeError("Группа процессов CLI ещё существует. Сначала проверьте её.")
    if row["baseline"] is not None:
        raise RuntimeError("Дождитесь сверки файлов службой после выхода прежней группы CLI.")
    db.execute("UPDATE coding SET state='resolved' WHERE job=?", (job,))
    event(db, job, Update("event", "Владелец сверил результат: " + outcome))
    return True


def finish(
    db: sqlite3.Connection,
    job: int,
    state: str,
    body: str,
    code: int | None,
    changes: str | None,
    fingerprint: str | None,
    candidate: str | None = None,
) -> None:
    if candidate and db.execute("SELECT stop FROM coding WHERE job=?", (job,)).fetchone()[0]:
        candidate, state, body = None, "cancelled", "Подготовка отменена. Сборка не предложена."
    labels = {
        "cancelled": "остановлено",
        "failed": "ошибка",
        "done": "ход завершён",
        "check": "нужна сверка",
    }
    title = labels[state] + "."
    if state == "check":
        title += (
            f" Повтора не будет. Сверьте проект и ganesha inspect {job}, затем ganesha resolve."
        )
    if candidate:
        title = "Проверка завершена."
    elif changes:
        title += " Изменения на диске (включая параллельные правки):\n"
        title += "\n".join(line[:100] for line in changes.split("\n--- ", 1)[0].splitlines()[:5])
    elif changes is not None:
        title += " Видимых изменений файлов нет."
    if db.execute(
        "SELECT 1 FROM coding_notes WHERE run=? AND reply IS NOT NULL AND used=0", (job,)
    ).fetchone():
        title += " Последний ответ не передан исполнителю."
    db.execute("UPDATE coding_notes SET used=1 WHERE run=?", (job,))
    db.execute(
        """UPDATE outbox SET state='cancelled' WHERE state='pending' AND job IN
                  (SELECT job FROM coding_notes WHERE run=? AND kind IN ('question','async','permission','progress'))""",
        (job,),
    )
    db.execute(
        """UPDATE coding SET state=?,answer=?,changes=?,fingerprint=?,exit_code=?,
                 stamp=unixepoch(),baseline=NULL,candidate=? WHERE job=?""",
        (state, body[:8000], changes, fingerprint, code, candidate, job),
    )
    coding.notice(
        db,
        job,
        "result",
        title + ("\n" + (body if candidate else body[:1000]) if body else ""),
        diff=changes if candidate else None,
    )


def prepare(
    db: sqlite3.Connection,
    job: int,
    client: AppServer,
    session: Dialogue,
    version_id: str,
    before: bytes,
) -> bool:
    return bool(
        db.execute(
            """UPDATE coding SET state='starting',version=?,pid=?,thread=?,
            session_file=?,baseline=? WHERE job=? AND state='preparing' AND stop=0""",
            (version_id, client.process.pid, session.thread, session.file, before, job),
        ).rowcount
    )


def started(db: sqlite3.Connection, job: int, session: Dialogue) -> None:
    db.execute("UPDATE coding SET turn=?,state='running' WHERE job=?", (session.turn, job))
    folder = "отдельной копии" if session.row["experiment"] else session.row["folder"][:400]
    event(
        db,
        job,
        Update(
            "progress",
            f"{session.row['runner']} начал работу в {folder}.\n"
            "Ответьте на это сообщение для уточнения. /stop останавливает работу в теме.",
        ),
    )


async def history(settings: Settings, row: sqlite3.Row) -> str:
    try:
        async with asyncio.timeout(25), connect(settings, row, row) as cli:
            dialogue = Dialogue(cli, row)
            await dialogue.verify()
            status = await dialogue.history(row)
        return f" В истории {row['runner']} — {status[:50]}."
    except Exception:  # noqa: BLE001 — отказ отдельного CLI не мешает старту службы
        return " Историю CLI подтвердить не удалось."


async def after(
    settings: Settings, store: Database, job: int, state: str, body: str, code: int | None
) -> None:
    row = (await store.rows("SELECT * FROM coding WHERE job=?", job))[0]
    if alive(row["pid"]):

        def pending(db: sqlite3.Connection) -> None:
            note = "Остались процессы CLI. После их завершения служба сверит проект и историю."
            if db.execute(
                """UPDATE coding SET state='check',stop=1,answer=?,exit_code=?
                 WHERE job=? AND state!='check'""",
                (note, code, job),
            ).rowcount:
                event(db, job, Update("receipt", note))

        await store.run(pending)
        return
    if row["experiment"]:
        await check_experiment(settings, store, row, state, body, code)
        return
    changes = stamp = None
    if row["baseline"] is not None:
        try:
            path, identity = await asyncio.to_thread(coding_files.project, settings, row["folder"])
            if identity != row["identity"]:
                raise Rejected()
            stamp, changes = await asyncio.to_thread(coding_files.compare, path, row["baseline"])
        except (OSError, ValueError, Rejected):
            state, body = "check", "Не удалось сверить файлы проекта.\n" + body
        else:
            if state == "check" and settings.coder != "off":
                body += await history(settings, row)
    await store.run(lambda db: finish(db, job, state, body, code, changes, stamp))


async def check_experiment(
    settings: Settings, store: Database, row: sqlite3.Row, state: str, body: str, code: int | None
) -> None:
    job = row["job"]
    build = None
    if state == "check":
        # Процесс вышел. Удаляем его отдельную копию, проекта для ручной сверки нет.
        state, body = "failed", "Опыт прерван. Кандидата нет, повторного запуска не было."
    if state == "done":
        await store.execute(
            "UPDATE coding SET state='verifying',pid=NULL,baseline=NULL WHERE job=?", job
        )
        try:
            build = await evolution.evaluate(settings, store, row)
            body = evolution.report(build)
        except evolution.Cancelled:
            state, body = "cancelled", "Проверка остановлена."
        except sqlite3.Error:
            raise
        except Exception as exc:  # noqa: BLE001 — ни один сбой проверки не должен прервать службу
            state = "failed"
            body = (
                str(exc)
                if isinstance(exc, releases.Invalid)
                else f"Сбой проверки ({type(exc).__name__})."
            )
    await asyncio.to_thread(evolution.discard, settings, row)
    await store.run(
        lambda db: finish(
            db,
            job,
            state,
            body,
            code,
            build.patch if build else None,
            None,
            build.key if build else None,
        )
    )


async def reconcile(settings: Settings, store: Database) -> None:
    """Сверка при новом старте службы. Даже пустая история не означает отсутствия записи."""
    for row in await store.rows(
        """SELECT * FROM coding WHERE state IN ('preparing','starting','running','verifying')
           OR (state='check' AND baseline IS NOT NULL)"""
    ):
        job = row["job"]
        if row["state"] == "verifying":
            await after(
                settings, store, job, "failed", "Проверка прервана. Сборка не предложена.", None
            )
            continue
        if row["state"] == "preparing":
            await after(
                settings, store, job, "failed", "Служба остановлена до передачи поручения.", None
            )
            continue
        await after(
            settings,
            store,
            job,
            "check",
            "Поручение прервано. Проверьте результат.",
            row["exit_code"],
        )


async def execute(settings: Settings, store: Database, row: sqlite3.Row) -> None:
    job = row["job"]
    client = None
    try:
        until = asyncio.get_running_loop().time() + row["seconds"]
        async with asyncio.timeout_at(until) as deadline:
            if settings.coder == "off" or (
                row["runner"] == "pi" and row["model"] != settings.pi_model
            ):
                raise Rejected("Настройки исполнителя изменились.")
            if row["experiment"]:
                path = await asyncio.to_thread(evolution.setup, settings, row)
            else:
                path, identity = await asyncio.to_thread(
                    coding_files.project, settings, row["folder"]
                )
                if identity != row["identity"]:
                    raise Rejected("Папка проекта была заменена.")
            version_id = await version(settings, row["runner"])
            before, digest = await asyncio.to_thread(coding_files.baseline, path)
            previous = None
            if row["previous"]:
                previous = (await store.rows("SELECT * FROM coding WHERE job=?", row["previous"]))[
                    0
                ]
                if previous["fingerprint"] != digest:
                    raise Rejected(
                        "После сверки проект изменился. Проверьте его и дайте новое поручение."
                    )
            async with connect(settings, row, previous) as client:
                session = Dialogue(client, row)
                await session.open(previous)
                if await store.run(
                    lambda db: prepare(db, job, client, session, version_id, before)
                ):
                    await session.start()
                    await store.run(lambda db: started(db, job, session))
                    deadline.reschedule(None)
                    outcome = await follow(store, job, session, until)
                else:
                    outcome = Update("cancelled", "Остановлено до отправки задания.")
            state, body = outcome.kind, outcome.body
            if client.process.returncode != 0 and session.turn:
                state, body = "check", "CLI завершился с ошибкой.\n" + body
    except asyncio.CancelledError:
        raise  # Сверка при следующем запуске под блокировкой базы.
    except sqlite3.Error:
        raise
    except Exception as exc:  # noqa: BLE001 — парсер и процесс изолированы от других заданий
        current = (await store.rows("SELECT state FROM coding WHERE job=?", job))[0][0]
        state = "check" if current in ("starting", "running") else "failed"
        body = (
            str(exc)
            if isinstance(exc, (Rejected, releases.Invalid))
            else f"Проверьте CLI, доступ и срок работы ({type(exc).__name__})."
        )
    if client and client.warnings:
        await store.run(
            lambda db: event(
                db, job, Update("event", f"Диагностика stderr · {client.warnings} байт.")
            )
        )
    await after(settings, store, job, state, body, client.process.returncode if client else None)


def claim(db: sqlite3.Connection) -> sqlite3.Row | None:
    row: sqlite3.Row | None = db.execute("""UPDATE coding SET state='preparing' WHERE job=(
        SELECT job FROM coding WHERE state='queued' ORDER BY job LIMIT 1) RETURNING *""").fetchone()
    return row


async def supervise(settings: Settings, store: Database) -> None:
    async with store.cli:
        await reconcile(settings, store)
    while True:
        while await occupied(store):  # noqa: ASYNC110 — чужая группа процессов не посылает событий
            await asyncio.sleep(1)
        if await store.rows("SELECT 1 FROM coding WHERE state='check' AND baseline IS NOT NULL"):
            async with store.cli:
                await reconcile(settings, store)
        changed = store.changed
        row = await store.run(claim)
        if not row:
            await changed.wait()
        elif row["stop"]:
            await after(
                settings, store, row["job"], "cancelled", "Остановлено до подготовки.", None
            )
        else:
            async with store.cli:
                await execute(settings, store, row)

"""Смена бесед и остановка фиксируются вместе с командой, до ответа транспорту."""

import json
import re
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

from .config import Settings
from .inbox import Input, insert
from .media import Upload, retry_input
from .routing import model_menu
from .work import finish

COMMANDS = (
    ("new", "Начать новый разговор в этой теме"),
    ("resume", "Вернуться к недавнему разговору"),
    ("model", "Посмотреть и выбрать модель"),
    ("jobs", "Открыть задания и расписание"),
    ("check", "Показать версию и проверить обновления"),
    ("update", "Подготовить обновление и показать изменения"),
    ("stop", "Остановить работу в этой теме"),
)


def stop(db: sqlite3.Connection, route: str, closed: list[int] | None = None) -> bool:
    # В closed попадут реплики, закрытые в очереди. До движка они уже не дойдут.
    pending = db.execute(
        """SELECT id,status FROM inbox WHERE route=? AND actor='owner'
           AND status IN ('queued','running')""",
        (route,),
    ).fetchall()
    for row in pending:
        finish(db, row["id"], "cancelled")
        if closed is not None and row["status"] == "queued":
            closed.append(row["id"])
    outgoing = db.execute(
        """UPDATE outbox SET state='cancelled' WHERE route=? AND state='pending'
           AND job IN (SELECT id FROM inbox WHERE route=? AND actor='owner' AND status='done')""",
        (route, route),
    )
    from . import coding, telegram_update

    cancelled = coding.cancel(db, route)
    update = telegram_update.cancel(db, route)
    return bool(pending or outgoing.rowcount or cancelled or update)


def stop_request(
    db: sqlite3.Connection,
    route: str,
    job: int,
    target: str | None,
    closed: list[int] | None = None,
) -> str:
    from .coding import ACTIVE

    runs = [
        int(row[0])
        for row in db.execute(
            f"""SELECT job FROM coding c JOIN inbox i ON i.id=c.job
        WHERE i.route=? AND c.state IN ({",".join("?" for _ in ACTIVE)})""",
            (route, *ACTIVE),
        )
    ]
    if target and target != "all":
        if int(target) not in runs:
            return "В этой теме нет активного поручения CLI с таким номером."
        db.execute("UPDATE coding SET stop=1 WHERE job=?", (int(target),))
        return "Запрошена остановка поручения №" + target + "."
    if not target and len(runs) > 1:
        return "Укажите поручение " + ", ".join(f"/stop {run}" for run in runs) + " или /stop all."
    db.execute("UPDATE routes SET generation=? WHERE route=?", (job, route))
    return "Остановка запрошена." if stop(db, route, closed) else "Активной работы в этой теме нет."


def clear_menu(db: sqlite3.Connection, route: str) -> None:
    db.execute(
        """UPDATE outbox SET state='cancelled' WHERE state='pending'
                  AND job=(SELECT menu FROM routes WHERE route=?)""",
        (route,),
    )
    db.execute("UPDATE routes SET menu=NULL,choices=NULL WHERE route=?", (route,))


def switch(
    db: sqlite3.Connection,
    route: str,
    session: int,
    job: int,
    closed: list[int] | None = None,
) -> None:
    stop(db, route, closed)
    clear_menu(db, route)
    db.execute("UPDATE routes SET session=?,generation=? WHERE route=?", (session, job, route))


def menu(db: sqlite3.Connection, source: str, route: str, job: int, zone: ZoneInfo) -> str:
    rows = db.execute(
        """SELECT first.session, first.route, first.payload,
                  coalesce(json_extract(last.payload,'$.sent_at'),last.received) AS stamp FROM
           (SELECT min(id) AS start,max(id) AS end FROM inbox
            WHERE source=? AND actor='owner' AND status!='forgotten' GROUP BY session ORDER BY end DESC LIMIT 10) s
           JOIN inbox first ON first.id=s.start JOIN inbox last ON last.id=s.end
           ORDER BY last.id DESC""",
        (source,),
    ).fetchall()
    clear_menu(db, route)
    if not rows:
        return "Сохранённых разговоров пока нет."
    lines = ["Выберите номер разговора или напишите /resume 3."]
    for number, row in enumerate(rows, 1):
        title = " ".join(Input.model_validate_json(row["payload"]).text.split())[:48]
        title = title or "Вложение"
        stamp = datetime.fromtimestamp(row["stamp"], zone).strftime("%d.%m %H:%M")
        topic = row["route"].rsplit(":", 1)[1]
        where = f"тема {topic}" if topic != "0" else "личка"
        lines.append(f"{number}. {title} · {stamp} · {where}")
    db.execute(
        "UPDATE routes SET menu=?,choices=? WHERE route=?",
        (job, json.dumps([r["session"] for r in rows]), route),
    )
    return "\n".join(lines)


def resume(
    db: sqlite3.Connection,
    source: str,
    route: str,
    job: int,
    number: int,
    choices: list[int],
    closed: list[int] | None = None,
) -> str:
    if not 1 <= number <= len(choices):
        return "Такого номера в списке нет."
    session = choices[number - 1]
    target = str(
        db.execute(
            "SELECT route FROM inbox WHERE source=? AND session=? AND actor='owner' LIMIT 1",
            (source, session),
        ).fetchone()[0]
    )
    clear_menu(db, route)
    if not db.execute(
        "SELECT 1 FROM routes WHERE route=? AND session=?", (target, session)
    ).fetchone():
        switch(db, target, session, job, closed)
    topic = target.rsplit(":", 1)[1]
    if target == route:
        return "Продолжаем выбранный разговор здесь."
    return (
        f"Разговор открыт в теме {topic}." if topic != "0" else "Разговор открыт в личке без темы."
    )


def receive(
    db: sqlite3.Connection,
    source: str,
    item: Input,
    zone: ZoneInfo,
    *,
    is_reply: bool,
    to_menu: bool,
    unquoted: bool = True,
    has_quote: bool = False,
    verified_quote: str | None = None,
    settings: Settings | None = None,
    upload: Upload | None = None,
    closed: list[int] | None = None,
) -> None:
    route = item.route
    text = item.text.strip()
    number = re.fullmatch(r"(?:/resume\s+)?([0-9]{1,2})", text)
    shown = None
    if number:
        shown = db.execute(
            """SELECT r.menu,r.choices, NOT EXISTS (
                    SELECT 1 FROM inbox WHERE route=r.route AND actor='owner' AND id>r.menu
               ) AS immediate FROM routes r JOIN outbox o ON o.job=r.menu
               WHERE r.route=? AND o.state='sent' AND o.part=0""",
            (route,),
        ).fetchone()
    selecting = number and (to_menu or (not is_reply and shown and shown["immediate"]))
    coding_reply = bool(
        item.reply_to
        and not upload
        and text not in ("/new", "/resume", "/check")
        and not text.startswith(("/stop", "/release", "/update", "/delivery"))
        and db.execute(
            """SELECT 1 FROM coding_notes n JOIN outbox o ON n.job=o.job
            WHERE n.job=? AND o.kind='coding' AND o.route=?
              AND n.kind IN ('progress','permission','question','async')""",
            (item.reply_to, route),
        ).fetchone()
    )
    if not upload and (
        coding_reply or re.match(r"^/[a-zA-Z0-9_]{1,32}(?=\s|$)", text) or selecting or not text
    ):
        item = item.model_copy(update={"actor": "control", "text": text})
    if not unquoted or upload or (is_reply and not item.reply_to):
        item = item.model_copy(update={"unquoted": False})
    job, fresh = insert(db, source, item)
    if not fresh:
        return
    db.execute(
        "INSERT INTO routes(route,session,generation) VALUES (?,?,?) ON CONFLICT DO UPDATE SET session=excluded.session,generation=excluded.generation WHERE routes.session=0",
        (route, job, job),
    )
    db.execute(
        """UPDATE inbox SET (session,generation)=
                  (SELECT session,generation FROM routes WHERE route=?) WHERE id=?""",
        (route, job),
    )
    if upload:
        db.execute(
            "INSERT INTO media(job,kind,file_id,name,size,album) VALUES (?,?,?,?,?,?)",
            (job, upload.kind, upload.file_id, upload.name, upload.size, upload.album),
        )
    if coding_reply:
        from .coding import receive as reply_to_coder

        reply_to_coder(db, job, item)
        return
    if item.actor == "owner":
        if verified_quote:
            # Пустое имя недоступно программе. Привязка к конкретному входу
            # сохраняет Input старых версий и стирается вместе с этим входом.
            db.execute("INSERT INTO research VALUES (?,'',?)", (job, verified_quote))
        if item.unquoted:
            # Собственные слова могут быть прямым поручением. Любое выделение,
            # даже если его не удалось сверить, исключает согласие на предложение.
            if not has_quote:
                from .consent import capture

                capture(db, job, item)
            if settings:
                from . import a2a

                a2a.capture(db, settings, job, item)
        return
    from .google_api import DISCONNECT

    if DISCONNECT.fullmatch(text):
        # Команда адресована хосту. С этого момента новые обращения к профилю закрыты.
        return
    if settings and re.match(r"^/release(?:\s|$)", text):
        from .telegram_update import ordered

        if ordered(db, job, item):
            return
        answer = (
            "Нужна точная команда из отчёта об обновлении в этой теме, без цитаты и оформления. "
            "После /stop и /new отчёт нужно показать заново · /release show ИДЕНТИФИКАТОР. "
            "Подготовить новое обновление · /update"
        )
    elif settings and (text == "/check" or re.match(r"^/update(?:\s|$)", text)):
        from .telegram_update import request

        answer = request(db, source, job, item)
    elif text == "/new":
        switch(db, route, job, job, closed)
        db.execute("INSERT INTO activity(job) VALUES(?)", (job,))
        answer = "Новый разговор."
    elif match := re.fullmatch(r"/stop(?: (all|[1-9]\d{0,17}))?", text):
        answer = stop_request(db, route, job, match[1], closed)
    elif settings and re.match(r"^/jobs(?:\s|$)", text):
        from .schedule import menu as schedules

        answer = (
            schedules(db, settings, route, job, text[5:])
            if item.unquoted
            else "Отправьте команду без цитаты."
        )
    elif settings and re.match(r"^/model(?:\s|$)", text):
        answer = model_menu(db, settings, text[6:].strip())
    elif match := re.fullmatch(r"/delivery(?: ([1-9][0-9]{0,17}))?", text):
        from .progress import offer_delivery

        if item.unquoted and not is_reply:
            target = int(match[1]) if match[1] else None
            finish(db, job, "done", offer_delivery(db, target, route=route))
            return
        answer = "Отправьте /delivery в нужной теме отдельным сообщением без цитаты."
    elif match := re.fullmatch(r"/retry ([1-9][0-9]{0,17})", text):
        if retry_input(db, item, job, int(match[1])):
            return
        answer = "Можно повторить только последнее неразобранное вложение в этой беседе."
    elif text == "/resume":
        answer = menu(db, source, route, job, zone)
    elif number:
        if is_reply and (not shown or item.reply_to != shown["menu"]):
            answer = "Список устарел. Откройте /resume."
        elif not shown:
            answer = "Сначала откройте список через /resume."
        else:
            choices = json.loads(shown["choices"])
            answer = resume(db, source, route, job, int(number[1]), choices, closed)
    elif not text:
        answer = "Не удалось прочитать сообщение. Пришлите текст."
    else:
        answer = "Доступны " + ", ".join(f"/{name}" for name, _ in COMMANDS) + "."
    finish(db, job, "done", answer)
    if text == "/resume":
        db.execute(
            "UPDATE outbox SET kind='menu' WHERE job=? AND job IN (SELECT menu FROM routes)", (job,)
        )

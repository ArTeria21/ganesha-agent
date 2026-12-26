"""Расписания владельца. Из беседы, меню и мастера меняется одна и та же запись."""

import re
import sqlite3
import time
from typing import ClassVar, Literal

from pydantic import Field, PositiveInt

from . import background, google_api
from .config import Settings
from .inbox import Input, insert
from .recall import Data, text
from .timetable import ONCE, local, next_due, timezone
from .tools import Context, Rejected, TransactionTool
from .work import finish

GUIDE = """По просьбе владельца используй schedule_job. reminder напомнит без модели, task выполнит
открытое поручение на модели фона, wake даст Ganesha собственное время с заданным интервалом.
Для task и wake укажи в body цель и когда прислать сообщение. В фоне доступны заметки, календарь
на чтение, рабочая среда и веб. Никаких почтовых поручений в фоне, даже через помощника.
Не обещай результат до проверки условий. Сообщения приходят в тему создания.
Это работа Ganesha в Telegram, она не меняет календарь. Для google_access сначала возьми точный ID
профиля из google_accounts. Проверка только обновляет доступ, писем не читает. Не планируй работу с почтой.
Разовый срок — местная дата со временем ISO. Календарное правило — пять числовых полей cron.
Интервал every 30m отсчитывается от окончания. Перед правкой узнай номер и revision через scheduled_jobs.
Назови номер и ближайший местный срок. Запуск вручную ставится в очередь, результат смотри в истории."""
type Kind = Literal["reminder", "google_access", "task", "wake"]


def get(db: sqlite3.Connection, number: int) -> sqlite3.Row:
    row: sqlite3.Row | None = db.execute(
        "SELECT * FROM plans WHERE id=? AND state!='deleted'", (number,)
    ).fetchone()
    if not row:
        raise Rejected("Нет такого задания. Проверьте /jobs.")
    return row


def destination(db: sqlite3.Connection, route: str) -> str:
    row = db.execute("SELECT bot,owner FROM telegram").fetchone()
    if not row:
        raise Rejected("Сначала привяжите личку Telegram через мастер.")
    prefix = f"telegram:{row['bot']}:{row['owner']}:"
    if route == "local":
        route = prefix + "0"
    if not route.startswith(prefix) or not route[len(prefix) :].isdigit():
        raise Rejected("Нужна личка привязанного бота.")
    db.execute("INSERT OR IGNORE INTO routes(route,session,generation) VALUES (?,0,0)", (route,))
    return route


def enqueue(
    db: sqlite3.Connection, plan: sqlite3.Row, due: int, manual: int | None = None
) -> int | None:
    if db.execute("SELECT 1 FROM runs WHERE plan=? AND ended IS NULL", (plan["id"],)).fetchone():
        raise Rejected("Задание уже выполняется или ожидает запуска.")
    slot = f"manual:{manual}" if manual else f"due:{due}"
    model = plan["kind"] in background.KINDS
    job, fresh = insert(
        db,
        "background" if model else "timer",
        Input(
            actor="background" if model else "schedule",
            route=f"plan:{plan['id']}",
            external_id=f"{plan['id']}:{plan['revision']}:{slot}",
            text=plan["body"] if model else plan["title"],
        ),
    )
    if not fresh:
        if manual:
            raise Rejected("Этот запуск уже учтён.")
        return None
    if not manual:
        # Срок уже занят, даже если позже изменят или приостановят проверку.
        db.execute("UPDATE plans SET next_at=NULL WHERE id=?", (plan["id"],))
    db.execute("UPDATE inbox SET session=id WHERE id=?", (job,))
    db.execute(
        "INSERT INTO runs(job,plan,revision,due,manual,frontier) VALUES (?,?,?,?,?,?)",
        (
            job,
            plan["id"],
            plan["revision"],
            due,
            manual,
            background.frontier(db, plan["cursor"]) if plan["kind"] == "wake" else None,
        ),
    )
    return job


def revoke(db: sqlite3.Connection, number: int, now: int) -> None:
    for (job,) in db.execute(
        "SELECT job FROM runs WHERE plan=? AND ended IS NULL", (number,)
    ).fetchall():
        finish(db, job, "cancelled")
        db.execute(
            """UPDATE runs SET ended=?,outcome='cancelled' WHERE job=?
                      AND job IN (SELECT id FROM inbox WHERE status='cancelled')""",
            (now, job),
        )
    db.execute(
        """UPDATE runs SET alert_profile=NULL WHERE plan=? AND job IN
                    (SELECT job FROM outbox WHERE state IN ('pending','failed'))""",
        (number,),
    )
    db.execute(
        """UPDATE outbox SET state='cancelled' WHERE state='pending'
                  AND job IN (SELECT job FROM runs WHERE plan=?)""",
        (number,),
    )


def clear_unmonitored(db: sqlite3.Connection) -> None:
    # Доставленная тревога относится к профилю, даже если изменили один план из двух.
    db.execute("""UPDATE runs SET alert_profile=NULL WHERE alert_profile IS NOT NULL
        AND NOT EXISTS (SELECT 1 FROM plans WHERE kind='google_access'
                        AND body=alert_profile AND state!='deleted')""")


def remove(db: sqlite3.Connection, number: int) -> None:
    db.execute(
        """UPDATE plans SET revision=revision+1,state='deleted',next_at=NULL,
                  title='',body='' WHERE id=? AND state!='deleted'""",
        (number,),
    )
    clear_unmonitored(db)


def details(db: sqlite3.Connection, row: sqlite3.Row, *, history: bool = False) -> Data:
    plan = dict(row)
    zone, due = row["zone"], row["next_at"]
    del plan["template"], plan["cursor"]
    if row["kind"] in background.KINDS:
        plan["profile"] = "background"
    plan["next_at"] = local(due, zone) if due else None
    if history:
        plan["history"] = [
            dict(item)
            for item in db.execute(
                """SELECT r.job AS run_job,
                    CASE WHEN i.source='background' THEN 'event:'||r.job END AS event,r.revision,r.due,r.manual IS NOT NULL AS manual,
                    r.started,r.ended,r.attempts,r.outcome,r.note,i.status,substr(i.answer,1,1000) AS answer,
                    (SELECT group_concat(DISTINCT model) FROM costs WHERE job=i.id) AS services,
                    (SELECT group_concat(DISTINCT c.name) FROM calls c JOIN turns t ON t.id=c.turn WHERE t.job=i.id AND c.state='done') AS used,
                    (SELECT group_concat(id) FROM findings WHERE job=i.id) AS findings,
                    (SELECT group_concat(state) FROM outbox WHERE job=i.id AND part>=0) AS delivery
                    FROM runs r JOIN inbox i ON i.id=r.job
                    WHERE plan=? AND i.status!='forgotten' ORDER BY r.job DESC LIMIT 10""",
                (row["id"],),
            )
        ]
        # Напоминания и проверки доступа read_memory не открывает, адрес им не обещаем.
        for item in plan["history"]:
            if not item["event"]:
                del item["event"]
    else:
        plan.pop("body")
    return plan


def listing(db: sqlite3.Connection, number: int | None, offset: int = 0) -> list[Data]:
    if number:
        return [details(db, get(db, number), history=True)]
    return [
        details(db, row)
        for row in db.execute(
            """SELECT * FROM plans WHERE state!='deleted'
           ORDER BY state='done',id DESC LIMIT 25 OFFSET ?""",
            (offset,),
        )
    ]


class ScheduledJobs(TransactionTool):
    """Расписания владельца, по 25 с offset. С number — параметры и десять запусков, время в истории в секундах UTC. У запусков на модели фона есть event, действия покажет read_memory."""

    name = "scheduled_jobs"
    effect: ClassVar[Literal["read", "write"]] = "read"
    number: PositiveInt | None = Field(default=None, lt=2**63)
    offset: int = Field(default=0, ge=0, lt=2**63)

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        if ctx.message.actor != "owner":
            raise Rejected("Расписания доступны владельцу.")
        return text(listing(db, self.number, self.offset))


class ScheduleJob(TransactionTool):
    """Создать или изменить задание. create требует kind, body и rule. Для остальных действий нужны number и revision."""

    name = "schedule_job"
    action: Literal["create", "edit", "run", "pause", "resume", "delete"]
    number: PositiveInt | None = Field(default=None, lt=2**63)
    revision: PositiveInt | None = Field(default=None, lt=2**63)
    title: str | None = Field(default=None, max_length=100)
    kind: Kind | None = None
    body: str | None = Field(
        default=None,
        max_length=4000,
        description="Текст напоминания, цель фонового хода или ID профиля для google_access",
    )
    rule: str | None = Field(
        default=None,
        max_length=120,
        description="2028-04-15 17:00, every 15m (s,m,h,d) или 30 9 * * 1-5",
    )
    zone: str | None = Field(
        default=None, max_length=100, description="IANA. По умолчанию зона владельца"
    )

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        if ctx.message.actor != "owner":
            raise Rejected("Расписание меняет владелец.")
        return text(self.change(db, ctx.settings, ctx.message.route, ctx.job, int(time.time())))

    def change(
        self,
        db: sqlite3.Connection,
        settings: Settings,
        route: str,
        job: int | None,
        now: int,
        *,
        template: str | None = None,
    ) -> Data:
        if self.action == "create":
            if self.number or self.revision or not self.kind or not self.body or not self.rule:
                raise Rejected("Укажите kind, body и rule без номера и версии.")
            if (
                template
                and db.execute("SELECT 1 FROM plans WHERE template=?", (template,)).fetchone()
            ):
                raise Rejected("Шаблон уже применялся. Проверьте /jobs или создайте новое задание.")
            row = None
            route = destination(db, route)
        else:
            if not self.number or not self.revision:
                raise Rejected("Для изменения укажите number и revision из scheduled_jobs.")
            row = get(db, self.number)
            if self.revision != row["revision"]:
                raise Rejected("Версия изменилась. Перечитайте расписание.")
            if self.action != "edit":
                if any(
                    prop is not None
                    for prop in (self.title, self.kind, self.body, self.rule, self.zone)
                ):
                    raise Rejected("Для изменения параметров используйте edit.")
                if self.action == "run":
                    assert job
                    if row["kind"] in background.KINDS:
                        background.check_model(db, settings)
                        if waiting := db.execute(
                            """UPDATE runs SET retry_at=0 WHERE plan=? AND outcome='budget'
                                 AND ended IS NULL RETURNING job""",
                            (row["id"],),
                        ).fetchone():
                            return {**details(db, row), "queued": waiting[0]}
                    launch = enqueue(db, row, now, job)
                    return {**details(db, row), "queued": launch}
                return control(db, row, self.action, now)
            if self.kind and self.kind != row["kind"]:
                raise Rejected("Для другого действия создайте отдельное задание.")
            route = row["route"]

        old = dict(row) if row else {}
        kind = old.get("kind", self.kind)
        body = (self.body if self.body is not None else old.get("body", "")).strip()
        zone = self.zone if self.zone is not None else old.get("zone", settings.timezone)
        rule = self.rule if self.rule is not None else old.get("rule", "")
        rule = " ".join(rule.split())
        if not body:
            raise Rejected("Укажите содержание задания.")
        title = self.title
        if title is None:
            title = old.get("title", "")
            if row and kind != "google_access" and title == automatic_title(row["body"]):
                title = ""
        if kind in background.KINDS:
            background.check_model(db, settings)
            if kind == "wake":
                from .timetable import INTERVAL

                if not INTERVAL.fullmatch(rule):
                    raise Rejected("Задайте интервал собственного времени, например every 2h.")
                if (
                    not row
                    and db.execute(
                        "SELECT 1 FROM plans WHERE kind='wake' AND state!='deleted'"
                    ).fetchone()
                ):
                    raise Rejected("Собственное время уже настроено. Измените задание через /jobs.")
        if kind == "google_access" and (not row or self.body is not None):
            if not re.fullmatch(r"[a-f0-9]{24}", body):
                raise Rejected("Укажите ID профиля из google_accounts.")
            try:
                _, account = google_api.choose(settings.home, body)
                google_api.client_for(settings, account)
            except (OSError, ValueError):
                raise Rejected("Проверьте локальный профиль Google.") from None
        title = " ".join(title.split()) or (
            "Доступ Google" if kind == "google_access" else automatic_title(body)
        )
        if row and row["next_at"] and rule == row["rule"] and zone == row["zone"]:
            due = row["next_at"]
        else:
            due = next_due(rule, timezone(zone), now)
        if db.execute(
            """SELECT 1 FROM plans WHERE kind=? AND body=? AND rule=? AND zone=? AND route=?
            AND state IN ('on','paused') AND id!=?""",
            (kind, body, rule, zone, route, self.number or 0),
        ).fetchone():
            raise Rejected("Такое расписание уже есть. Проверьте /jobs.")
        if row:
            number = row["id"]
            revoke(db, number, now)
            db.execute(
                """UPDATE plans SET revision=revision+1,title=?,body=?,rule=?,zone=?,next_at=?,
                          state=CASE WHEN state='done' THEN 'on' ELSE state END WHERE id=?""",
                (title, body, rule, zone, due, number),
            )
            if kind == "google_access" and body != row["body"]:
                clear_unmonitored(db)
        else:
            number = db.execute(
                """INSERT INTO plans(title,kind,body,rule,zone,route,next_at,template)
                         VALUES(?,?,?,?,?,?,?,?)""",
                (title, kind, body, rule, zone, route, due, template),
            ).lastrowid
            assert number
            if kind == "wake":
                db.execute(
                    "UPDATE plans SET cursor=(SELECT max(cursor) FROM plans WHERE kind='wake') WHERE id=?",
                    (number,),
                )
                background.seed(db)
        if job:
            db.execute("INSERT OR IGNORE INTO plan_inputs(plan,job) VALUES (?,?)", (number, job))
        return details(db, get(db, number))


def automatic_title(body: str) -> str:
    return " ".join(body.split())[:64]


def control(db: sqlite3.Connection, row: sqlite3.Row, action: str, now: int) -> Data:
    number = row["id"]
    if action == "delete":
        revoke(db, number, now)
        remove(db, number)
        return {"id": number, "state": "deleted"}
    if (action, row["state"]) not in {("pause", "on"), ("resume", "paused")}:
        raise Rejected("Проверьте состояние задания в /jobs.")
    state = "paused" if action == "pause" else "on"
    due = row["next_at"]
    if ONCE.fullmatch(row["rule"]):
        if not due:
            state = "done"
    elif action == "resume" and (not due or due <= now):
        due = next_due(row["rule"], timezone(row["zone"]), now)
    revoke(db, number, now)
    db.execute(
        "UPDATE plans SET revision=revision+1,state=?,next_at=? WHERE id=?", (state, due, number)
    )
    return details(db, get(db, number))


TOOLS = (ScheduledJobs, ScheduleJob)


HELP = """Управление заданиями
/jobs 3 · параметры и история
/jobs run 3 · запустить сейчас
/jobs pause 3 · пауза
/jobs resume 3 · продолжить
/jobs edit 3 30 9 * * 1 · изменить срок
/jobs edit 3 | Новый текст напоминания
/jobs delete 3 · удалить
/jobs remind every 2h | Размяться
/jobs check 0 9 * * * | ID профиля Google
/jobs task 0 18 * * 5 | Проверь афишу, сообщи о новых занятиях
/jobs wake every 2h | Собственное время
Можно и обычными словами, например «Напомни завтра в девять позвонить Анне»."""


def describe(plan: Data) -> str:
    if "queued" in plan:
        return f"Запуск №{plan['queued']} в очереди. История · /jobs {plan['id']}"
    state = {"on": "включено", "paused": "пауза", "done": "завершено", "deleted": "удалено"}[
        plan["state"]
    ]
    if plan["state"] == "deleted":
        return f"Задание №{plan['id']} удалено."
    when = f" · {plan['next_at']} {plan['zone']}" if plan["next_at"] else ""
    return f"№{plan['id']} · {plan['title']} · {state}{when}"


def menu(db: sqlite3.Connection, settings: Settings, route: str, job: int, words: str) -> str:
    """Команда внутри транзакции приёма. При ошибке правки нет, ответ остаётся."""
    from pydantic import ValidationError

    from .tools import ToolFailure

    words = words.strip()
    try:
        if page := re.fullmatch(r"(?:list ([0-9]{1,9}))?", words):
            offset = int(page[1] or "0")
            items = listing(db, None, offset)
            more = f"\n/jobs list {offset + 25} · следующие" if len(items) == 25 else ""
            return (
                "\n".join(map(describe, items)) + more + "\n\n" + HELP
                if items
                else "Заданий нет.\n\n" + HELP
            )
        if re.fullmatch(r"[1-9]\d{0,17}", words):
            plan = listing(db, int(words))[0]
            lines = [describe(plan), f"{plan['rule']} · {plan['zone']} · {plan['body']}"]
            for launch in plan["history"]:
                when = local(launch["due"], plan["zone"])
                what = "вручную" if launch["manual"] else "по расписанию"
                delivery = f" · доставка {launch['delivery']}" if launch["delivery"] else ""
                info = " · ".join(str(launch[k]) for k in ("services", "used", "note") if launch[k])
                if launch["started"] and launch["ended"]:
                    info += f" · {launch['ended'] - launch['started']} с"
                if launch["findings"]:
                    info += f" · находки №{launch['findings']}"
                lines.append(
                    f"{when} · {what} · {launch['run_job']} · {launch['outcome'] or launch['status']}{delivery}\n{info}\n{launch['answer'] or ''}"
                )
            return "\n".join(lines)
        if new := re.fullmatch(r"(remind|check|task|wake) +([^|]+)\|(.+)", words, re.DOTALL):
            modes: dict[str, Kind] = {
                "remind": "reminder",
                "check": "google_access",
                "task": "task",
                "wake": "wake",
            }
            change = ScheduleJob(
                action="create",
                kind=modes[new[1]],
                rule=new[2],
                body=new[3],
            )
        elif op := re.fullmatch(
            r"(run|pause|resume|edit|delete) +([1-9]\d{0,17})(?: +(.+))?", words, re.DOTALL
        ):
            row = get(db, int(op[2]))
            if (op[1] == "edit") != bool(op[3]):
                return HELP
            rule, sep, body = (op[3] or "").partition("|")
            change = ScheduleJob.model_validate(
                {
                    "action": op[1],
                    "number": row["id"],
                    "revision": row["revision"],
                    "rule": rule.strip() or None,
                    "body": body if sep else None,
                }
            )
        else:
            return HELP
        result = change.change(db, settings, route, job, int(time.time()))
        return describe(result)
    except ValidationError:
        return "Проверьте параметры задания.\n" + HELP
    except ToolFailure as exc:
        return str(exc)

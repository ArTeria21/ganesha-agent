"""Собственные ходы и поручения. Решение о публикации вступает в силу при завершении."""

import json
import re
import sqlite3
import time
from datetime import datetime, timedelta
from typing import Annotated, ClassVar, Literal, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import routing, wake
from .config import Settings
from .costs import Unavailable
from .formatting import formatted, links, units
from .public_web import public_url
from .recall import Data, prompt, text
from .tools import Context, Rejected, Tool, TransactionTool
from .work import active

KINDS = ("task", "wake")
GUIDE = prompt("background")
AGENDA = "knowledge/own-time"


def ensure_enabled(db: sqlite3.Connection, settings: Settings) -> None:
    if not routing.selected(db, settings, "background"):
        raise Unavailable("Модель фона выключена.")


def check_model(db: sqlite3.Connection, settings: Settings) -> None:
    route = routing.selected(db, settings, "background")
    if not route:
        raise Rejected("Сначала выберите модель фона через /model фон или мастер.")
    try:
        provider, _ = routing.available(db, settings, route)
        if provider == "openai-codex":
            from .direct import CodexProfile

            CodexProfile(settings.home / "codex.json").check_file()
        elif route not in settings.tariffs or settings.background_budget_usd <= 0:
            raise Rejected("Для платного фона задайте тариф и лимит расходов в мастере.")
    except OSError:
        raise Rejected("Для подписки выполните ganesha login.") from None
    except Unavailable as issue:
        raise Rejected(str(issue)) from None


def seed(db: sqlite3.Connection) -> None:
    # Не восстанавливаем даже после явного забывания или архивирования записи.
    if (
        db.execute("SELECT count(*) FROM plans WHERE kind='wake'").fetchone()[0] == 1
        and not db.execute("SELECT 1 FROM memories WHERE name=?", (AGENDA,)).fetchone()
    ):
        from .memory import append

        append(
            db,
            key=AGENDA,
            kind="knowledge",
            job=None,
            refs=[],
            body="Мои вопросы для свободного времени. Что мне самому хотелось бы понять или попробовать? Могу менять эту запись и возвращаться к незавершённому.",
        )


def frontier(db: sqlite3.Connection, cursor: int) -> int:
    # Номер завершения, а не приёма. Долгая беседа может закончиться после пробуждения.
    return int(
        db.execute(
            """SELECT coalesce(max(seq),?1) FROM
           (SELECT seq FROM activity WHERE seq>?1 ORDER BY seq LIMIT 80)""",
            (cursor,),
        ).fetchone()[0]
    )


WEEKDAYS = ("пн", "вт", "ср", "чт", "пт", "сб", "вс")


def calendar(zone: str, now: datetime | None = None) -> Data:
    now = now.astimezone(ZoneInfo(zone)) if now else datetime.now(ZoneInfo(zone))
    # Малые модели ошибаются в дне недели даже при известной дате.
    return {
        "now": now.isoformat(timespec="minutes"),
        "dates": {
            str(day): WEEKDAYS[day.weekday()]
            for day in (now.date() + timedelta(days=n) for n in range(31))
        },
    }


def own_note(db: sqlite3.Connection) -> Data | None:
    """Своя запись для wake. В общих знаниях от неё видна только первая строка."""
    row = db.execute(
        "SELECT id,body FROM current_memory WHERE name=? AND archived=0 AND room IS NULL",
        (AGENDA,),
    ).fetchone()
    if not row:
        return None
    address, body = f"memo:{row['id']}", row["body"]
    if len(body) > 4000:
        # Начало с замыслом и свежий хвост. Целиком запись читается по адресу.
        gap = (
            f"[пропуск: это не вся запись. Целиком она читается read_memory {address}, "
            "длинный ответ дочитывается по offset. Замена без полного чтения сотрёт скрытое.]"
        )
        body = f"{body[:1000]}\n{gap}\n{body[-3000:]}"
    return {"address": address, "body": body}


def agenda(db: sqlite3.Connection, job: int, now: datetime | None = None, cached: str = "") -> str:
    """Часы и повестка действующего запуска. Постоянные правила отдельно в GUIDE."""
    from .scheduler import RUN

    run = db.execute(RUN + " WHERE r.job=? AND r.ended IS NULL", (job,)).fetchone()
    if not run or not run["current"] or not active(db, job):
        raise Rejected("Нет действующего фонового запуска.")
    if cached:
        return cached
    now = now or datetime.now(ZoneInfo(run["zone"]))
    data: Data = {
        **calendar(run["zone"], now),
        "kind": run["kind"],
        "plan": run["plan"],
        "due": run["due"],
        "zone": run["zone"],
        "previous": [
            # В своё время можно вернуться к записи, не перечитывая причины прошлых пауз.
            {"event": f"event:{row['job']}", "ended": row["ended"]}
            if run["kind"] == "wake"
            else dict(row)
            for row in db.execute(
                """SELECT r.job,r.ended,r.outcome,r.note,substr(i.answer,1,600) AS log
               FROM runs r JOIN inbox i ON i.id=r.job
               WHERE r.plan=? AND r.ended IS NOT NULL AND i.status!='forgotten'
               ORDER BY r.job DESC LIMIT 2""",
                (run["plan"],),
            )
        ],
        "recent": [
            dict(row)
            for row in db.execute(
                """SELECT substr(f.subject,1,240) AS subject,f.venue,f.facts,o.state
               FROM findings f JOIN outbox o ON o.finding=f.id
               JOIN inbox i ON i.id=f.job
               WHERE i.id<=? AND i.status!='forgotten' AND o.kind IN ('text','plain')
               AND o.state NOT IN ('cancelled','failed') ORDER BY f.id DESC LIMIT 16""",
                (job,),
            )
        ],
    }
    if run["kind"] == "wake":
        data["contact"] = wake.contact(db, job, now)
        for section in ("plans", "ideas"):
            data[section] = wake.page(db, job, section)
        if note := own_note(db):
            data["own_time"] = note
    if run["frontier"] is not None:
        data["from"] = run["cursor"]
        data["through"] = run["frontier"]
        events = data["events"] = [
            dict(row)
            for row in db.execute(
                """SELECT a.seq,i.route,i.session,CASE WHEN i.actor='control' THEN 'closed'
               ELSE 'event:'||i.id END AS event,i.id AS through_id,
               (SELECT 'event:'||max(p.id) FROM inbox p WHERE p.route=i.route AND p.session=i.session
                AND p.actor='owner' AND p.status!='forgotten' AND p.id<i.id) AS last_event
               FROM activity a JOIN inbox i ON i.id=a.job
               WHERE a.seq>? AND a.seq<=? AND i.status!='forgotten' ORDER BY a.seq""",
                (run["cursor"], run["frontier"]),
            )
        ]
        for item in events:
            # through_id это граница беседы, читать по нему нечего.
            if item["event"] != "closed":
                del item["last_event"]
    return text(data)


def normalize(value: str) -> str:
    return " ".join(re.sub(r"https?://\S+", "", value.casefold()).split()).strip(" \t.,…!;:–—-")


def contains_link(source: Data, link: str) -> bool:
    if link in (source.get("url"), source.get("final_url")):
        return True
    if "excerpt_links" in source:
        return link in source["excerpt_links"]
    return any(
        url == link and not (edge and source.get("preview_only"))
        for url, edge in links(source.get("excerpt") or "")
    )


class Event(BaseModel):
    """Возможность посетить событие. Поля в местном времени и формулировках организатора."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    organizer: str = Field(min_length=1, max_length=150)
    venue: str = Field(
        min_length=1,
        max_length=240,
        description="Скопируй место целиком из источника без перевода и перестановок",
    )
    starts_at: str = Field(description="Местная дата и время начала ISO 8601 с UTC-смещением")
    price: str = Field(
        min_length=1, max_length=120, description="Цена с валютой, бесплатно или неизвестно"
    )
    registration: Literal[
        "open", "closed", "sold_out", "cancelled", "waiting", "free_entry", "unknown"
    ]
    link: str = Field(
        min_length=1, max_length=1500, description="Прямая ссылка у организатора из источника"
    )

    def start(self) -> datetime:
        try:
            stamp = datetime.fromisoformat(self.starts_at)
            if stamp.tzinfo is not None:
                return stamp
        except ValueError:
            pass
        raise Rejected("Для события нужна точная дата с местным временем и смещением UTC.")

    def line(self) -> str:
        status = {
            "open": "запись открыта",
            "closed": "запись закрыта",
            "sold_out": "мест нет",
            "cancelled": "отменено",
            "waiting": "лист ожидания",
            "free_entry": "вход без записи",
            "unknown": "статус записи неизвестен",
        }[self.registration]
        stamp = self.start()
        day = WEEKDAYS[stamp.weekday()]
        local = stamp.isoformat(timespec="minutes").replace("T", " ")
        when = f"{day}, {local[:16]} UTC{local[16:]}"
        return f"{self.organizer} · {when} · {self.venue}\n{self.price} · {status} · [У организатора]({self.link})"


class Finding(BaseModel):
    """Личная мысль или вопрос — достаточно body. Для находки из веба укажи источники и event."""

    model_config = ConfigDict(extra="forbid", strict=True)
    sources: list[Annotated[int, Field(gt=0, lt=2**63)]] = Field(
        default_factory=list,
        max_length=30,
        description="Номера source из веб-материалов этого запуска",
    )
    subject: str | None = Field(
        default=None,
        min_length=1,
        max_length=240,
        description="Предмет веб-находки без ссылки. Для event определится по данным события.",
    )
    facts: str | None = Field(
        default=None,
        min_length=1,
        max_length=400,
        description="Существенные факты веб-находки без URL. Для event определятся по данным события.",
    )
    body: str = Field(
        min_length=1,
        max_length=4000,
        description="Готовое сообщение. Для события только название, причина и что нового, реквизиты добавит хост.",
    )
    event: Event | None = Field(
        default=None,
        description="Для афиши, посещения или изменения условий укажи объект, для прочих веб-находок явно null.",
    )
    files: bool = Field(
        default=False, description="Включить подготовленные через attach_file версии"
    )

    @property
    def personal(self) -> bool:
        return not (self.sources or self.event or self.subject or self.facts)

    @model_validator(mode="after")
    def explicit_event(self) -> Self:
        if not self.personal and "event" not in self.model_fields_set:
            raise ValueError("Для события заполни event, для прочих находок укажи event=null.")
        return self

    def content(self) -> tuple[str, str, str]:
        body = self.body.strip()
        if self.personal:
            return normalize(body), "личная мысль", body
        if event := self.event:
            # При повторе на другой афише текст рекомендации может быть совершенно другим.
            subject = normalize(f"{event.organizer} {event.start().isoformat(timespec='minutes')}")
            fee = re.sub(r"€|евро", " eur ", event.price.casefold())
            return subject, normalize(f"{fee} {event.registration}"), body + "\n" + event.line()
        return normalize(self.subject or ""), normalize(self.facts or ""), body


class BackgroundResult(TransactionTool):
    """Поделись мыслью, вопросом или находкой в findings. Пустой список оставляет всё в журнале. Последнее решение заменяет предыдущее и вступает в силу после завершения хода."""

    name = "background_result"
    effect: ClassVar[Literal["read", "write"]] = "read"
    outcome: Literal["quiet", "found", "unavailable", "partial"]
    reason: str = Field(min_length=1, max_length=600)
    findings: list[Finding] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def single_source_list(cls, data: object) -> object:
        # Небольшие модели закрывают скобки и ставят sources после массива.
        # Привязка однозначна только у одной находки без своего списка.
        if isinstance(data, dict) and "sources" in data:
            match data.get("findings"):
                case [dict() as only] if "sources" not in only:
                    data = data.copy()
                    data["findings"] = [{**only, "sources": data.pop("sources")}]
        return data

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        from .delivery import documents

        if ctx.message.actor != "background":
            raise Rejected("Только для фонового хода.")
        if self.outcome == "quiet" and self.findings:
            raise Rejected("Для публикации выбери found, для тишины оставь findings пустым.")
        if sum(item.files for item in self.findings) > 1:
            raise Rejected("Привяжи подготовленные документы к одной находке.")
        subjects = set()
        for item in self.findings:
            subject, facts, body = item.content()
            if units(body) > 4050:
                raise Rejected(
                    "Сократи каждую находку до одного сообщения, длинные материалы приложи файлом."
                )
            if not subject or not item.body.strip() or not facts or subject in subjects:
                raise Rejected("Укажи разные предметы, существенные факты и текст сообщения.")
            subjects.add(subject)
            evidence = []
            for number in item.sources:
                row = db.execute(
                    """SELECT s.data FROM sources s JOIN web w ON w.id=s.request
                    WHERE s.id=? AND w.job=? AND w.state='done' AND json_extract(s.data,'$.error') IS NULL""",
                    (number, ctx.job),
                ).fetchone()
                if not row:
                    raise Rejected("Укажи номер источника текущей работы.")
                evidence.append(json.loads(row["data"]))
            if event := item.event:
                if event.start().timestamp() <= time.time():
                    raise Rejected(
                        "Событие уже началось. Для длительной программы проверь ближайший доступный сеанс."
                    )
                try:
                    public_url(event.link)
                except ValueError as exc:
                    raise Rejected("Нужна публичная HTTP(S) ссылка организатора.") from exc
                if not any(contains_link(source, event.link) for source in evidence):
                    raise Rejected(
                        "Приведи номера source из этого хода и прямую ссылку из их URL или отрывка. При необходимости открой страницу организатора."
                    )
            if item.files and not documents(db, ctx.job):
                raise Rejected("Сначала подготовь файл через attach_file.")
        return self.model_dump_json()


class Opinion(Tool):
    """Спроси помощника по конкретному вопросу. Он получит только вопрос и materials, без инструментов и общей памяти. Та же модель и бюджет фона. Почта полностью исключена."""

    name = "background_opinion"
    effect: ClassVar[Literal["read", "write"]] = "read"
    question: str = Field(min_length=1, max_length=4000)
    materials: list[str] = Field(default_factory=list, max_length=20)

    async def execute(self, ctx: Context) -> str:
        from .context import declared

        if ctx.message.actor != "background" or not ctx.review:
            raise Rejected("Нет исполнителя в этой работе.")
        blocks = declared(self.materials)
        return await ctx.review(
            blocks.a + "\n" + GUIDE.split("\n\n", 1)[0],
            text(
                {
                    **calendar(ctx.settings.timezone),
                    "question": self.question,
                    "data": self.materials,
                }
            ),
        )


def tools(available: tuple[type[Tool], ...]) -> dict[str, type[Tool]]:
    from . import research, skills
    from .artifacts import AttachFile
    from .memory import MEMORY_TOOLS
    from .office import Calendar
    from .sources import OpenSource
    from .tools import LOCAL_TOOLS

    allowed = (
        *LOCAL_TOOLS,
        *MEMORY_TOOLS,
        AttachFile,
        Calendar,
        skills.ReadSkill,
        skills.RunSkillScript,
        OpenSource,
        research.Search,
        research.SearchPapers,
        research.Extract,
        research.ResearchPython,
        research.ReadPage,
        research.Browse,
    )
    return {t.name: t for t in (BackgroundResult, Opinion, *[x for x in available if x in allowed])}


def same_place(left: str | None, right: str | None) -> bool:
    # В одной афише к тому же залу могут приписать город. Другой номер зала значим.
    if left is None or right is None:
        return left == right
    a = set(re.findall(r"\w+", left.casefold()))
    b = set(re.findall(r"\w+", right.casefold()))
    return bool(a and b and (a <= b or b <= a))


def published_files(db: sqlite3.Connection, finding: int) -> list[str]:
    # У разных работ может быть одна подпись. Квитанция включает имя, размер и SHA-256.
    rows = db.execute(
        """SELECT body FROM outbox WHERE finding=? AND kind='document'
           AND state NOT IN ('cancelled','failed') ORDER BY part""",
        (finding,),
    )
    return [row[0] for row in rows]


def publish(db: sqlite3.Connection, run: sqlite3.Row, item: Finding, part: int) -> int:
    from .delivery import documents

    subject, facts, body = item.content()
    expires = int(item.event.start().timestamp()) if item.event else None
    if expires is not None and expires <= time.time():
        return part
    job = run["job"]
    files = documents(db, job) if item.files else []
    # Сравниваем с последним сообщением, а не со всеми ценами за всю историю.
    prior = db.execute(
        """SELECT f.id,f.facts,f.venue FROM findings f JOIN outbox o ON o.finding=f.id
           WHERE f.subject=? AND o.kind IN ('text','plain') AND o.state NOT IN ('cancelled','failed')
           ORDER BY f.id DESC LIMIT 1""",
        (subject,),
    ).fetchone()
    venue = item.event.venue if item.event else None
    if (
        prior
        and prior["facts"] == facts
        and same_place(venue, prior["venue"])
        and (not files or files == published_files(db, prior["id"]))
    ):
        return part
    number = db.execute(
        "INSERT INTO findings(job,subject,facts,sources,body,expires,venue) VALUES(?,?,?,?,?,?,?)",
        (job, subject, facts, text(item.sources), body, expires, venue),
    ).lastrowid
    # Находка всегда занимает ровно одно сообщение. Файлы получают её же адрес.
    [(message, style)] = formatted(body if item.personal else f"Находка №{number}\n{body}")
    db.execute(
        "INSERT INTO outbox(job,part,route,body,markup,finding) VALUES(?,?,?,?,?,?)",
        (job, part, run["route"], message, style, number),
    )
    part += 1
    for payload in files:
        db.execute(
            "INSERT INTO outbox(job,part,route,kind,body,finding) VALUES(?,?,?,'document',?,?)",
            (job, part, run["route"], payload, number),
        )
        part += 1
    return part


def notify_failure(db: sqlite3.Connection, run: sqlite3.Row, state: str) -> None:
    if db.execute(
        """SELECT 1 FROM runs r JOIN outbox o ON o.job=r.job
        WHERE r.plan=? AND r.revision=? AND r.outcome=? AND o.state NOT IN ('failed','cancelled')
        AND NOT EXISTS (SELECT 1 FROM runs later WHERE later.plan=r.plan AND later.job>r.job
                        AND later.outcome!=r.outcome)""",
        (run["plan"], run["revision"], state),
    ).fetchone():
        return
    plan, job = run["plan"], run["job"]
    result = (
        f"Исход действия неизвестен. Сверьте его через ganesha inspect {job}."
        if state == "uncertain"
        else "Не удалось завершить поручение."
    )
    db.execute(
        "INSERT INTO outbox(job,part,route,body) VALUES(?,0,?,?)",
        (
            job,
            run["route"],
            f"Задание №{plan} · {run['title']}\n{result} Подробности в /jobs {plan}.",
        ),
    )


def finish(db: sqlite3.Connection, job: int, state: str) -> None:
    from .scheduler import RUN, close

    run = db.execute(RUN + " WHERE r.job=? AND r.ended IS NULL", (job,)).fetchone()
    if not run:
        return
    now = int(time.time())
    if not run["current"] or state != "done":
        if run["current"] and run["kind"] == "task" and state in ("failed", "uncertain"):
            notify_failure(db, run, state)
        close(db, run, now, state)
        return
    row = db.execute(
        """SELECT c.state,c.result FROM calls c JOIN turns t ON t.id=c.turn
           WHERE t.job=? AND c.name='background_result' ORDER BY c.turn DESC,c.ordinal DESC LIMIT 1""",
        (job,),
    ).fetchone()
    outcome = "quiet"
    if row and row["state"] == "done":
        report = BackgroundResult.model_validate_json(row["result"])
        outcome, note = report.outcome, report.reason
        part = skipped = 0
        # В старых квитанциях при quiet мог остаться список сообщений.
        for item in report.findings if outcome != "quiet" else ():
            new_part = publish(db, run, item, part)
            skipped += new_part == part
            part = new_part
        if skipped:
            note += f" Пропущено повторов или устаревших событий · {skipped}."
        db.execute("UPDATE runs SET note=? WHERE job=?", (note, job))
    if run["frontier"] is not None:
        db.execute("UPDATE plans SET cursor=? WHERE id=?", (run["frontier"], run["plan"]))
    close(db, run, now, outcome)


def wait_budget(db: sqlite3.Connection, job: int, reason: str) -> None:
    if not active(db, job):
        return
    # Ждём освобождения первого резерва. Изменение маршрута и ручной пуск будят раньше.
    now = int(time.time())
    retry = db.execute("""SELECT min(started+86400) FROM costs WHERE profile='background'
        AND state NOT IN ('reserved','unknown') AND started>unixepoch()-86400 AND coalesce(amount,ceiling)>0""").fetchone()[
        0
    ]
    db.execute("UPDATE inbox SET status='queued',answer=? WHERE id=?", (reason, job))
    db.execute(
        "UPDATE runs SET outcome='budget',retry_at=? WHERE job=?",
        (min(retry or now + 3600, now + 3600), job),
    )


def quote(db: sqlite3.Connection, finding: int) -> str:
    row = db.execute("SELECT id,body,sources FROM findings WHERE id=?", (finding,)).fetchone()
    links = ", ".join("source:" + str(n) for n in json.loads(row["sources"]))
    return f"Находка №{finding} · {row['body']}\nИсточники · {links or 'нет'}"

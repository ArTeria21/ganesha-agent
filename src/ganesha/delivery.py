"""Доставка адресована исходной работе. После неясного исхода не повторять."""

import asyncio
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field

from aiogram import Bot
from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramEntityTooLarge,
    TelegramForbiddenError,
    TelegramNotFound,
    TelegramRetryAfter,
    TelegramUnauthorizedError,
)
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    MessageEntity,
)

from .artifacts import AttachFile, document_info
from .consent import BUTTONS, button
from .db import Database
from .formatting import formatted, markup
from .progress import EDIT_INTERVAL, LIFETIME, Card, take_card
from .telegram import Address


@dataclass(frozen=True)
class Outgoing:
    job: int
    part: int
    text: str
    topic: int | None
    kind: str
    formatting: str | None = None
    login: str | None = field(default=None, repr=False)
    decision: str | None = None


def mark(
    db: sqlite3.Connection,
    job: int,
    part: int,
    state: str,
    error: str | None = None,
    *,
    message_id: str | None = None,
    retry: int = 0,
    file_id: str | None = None,
    plain: bool = False,
) -> None:
    if (
        message_id
        and db.execute(
            """SELECT 1 FROM outbox WHERE route=(SELECT route FROM outbox WHERE job=? AND part=?) AND message_id=?
               AND (job!=? OR part!=?)""",
            (job, part, message_id, job, part),
        ).fetchone()
    ):
        state, error = "unknown", "Номер сообщения уже использован"
        message_id = file_id = None
    changed = db.execute(
        """UPDATE outbox SET state=?,error=?,message_id=coalesce(?,message_id),retry_at=?,file_id=?,
                  delivered=?,
                  -- Карточка без разметки остаётся карточкой, по ней ещё принимают решение.
                  markup=CASE WHEN ? AND kind='coding' THEN NULL ELSE markup END,
                  kind=CASE WHEN ? AND kind!='coding' THEN 'plain' ELSE kind END
                  WHERE job=? AND part=? AND (state='sending' OR (state='pending' AND ?='failed'))""",
        (
            state,
            error,
            message_id,
            time.time() + retry if retry else 0,
            file_id,
            time.time() if state == "sent" else None,
            plain,
            plain,
            job,
            part,
            state,
        ),
    )
    if changed.rowcount and part >= 0 and state in ("unknown", "failed"):
        db.execute(
            """UPDATE outbox SET state='cancelled' WHERE job=? AND state='pending'""", (job,)
        )


def documents(db: sqlite3.Connection, job: int, *, attachments: bool = True) -> list[str]:
    """Последняя попытка по пути и одна квитанция на каждую генерацию."""
    rows = db.execute(
        """SELECT result FROM (
            SELECT c.result,c.state,c.turn,c.ordinal,
                   row_number() OVER (PARTITION BY c.name,coalesce(c.target,c.result)
                                ORDER BY c.turn DESC,c.ordinal DESC) AS recent
            FROM calls c JOIN turns t ON t.id=c.turn WHERE t.job=? AND (
                (? AND c.name=? AND c.target IS NOT NULL)
                OR (c.name='generate_image' AND c.state='done' AND json_valid(c.result)))
        ) WHERE recent=1 AND state='done' ORDER BY turn,ordinal""",
        (job, attachments, AttachFile.name),
    )
    return [r[0] for r in rows]


def prepare_parts(db: sqlite3.Connection, row: sqlite3.Row) -> tuple[str, str | None]:
    """Сохранить порядок и исходный текст каждой части перед первой передачей."""
    job = row["job"]
    try:
        # Сводка сверяется дословно. Разметка в названии или описании — часть события.
        parts = [
            (row["kind"], value, data)
            for value, data in formatted(row["body"], plain=button(row["body"]) == "event")
        ]
    except ValueError:
        parts = [
            ("text", "Длинный фрагмент не помещается в сообщение. Полный ответ в файле.", None),
            ("answer", row["body"], None),
        ]
    if not parts:
        raise ValueError("Нет видимого текста")
    if row["actor"] == "owner" and row["status"] in ("done", "failed"):
        parts.extend(
            ("document", payload, None)
            for payload in documents(db, job, attachments=row["status"] == "done")
        )
    _, body, style = parts[0]
    db.execute("UPDATE outbox SET body=?,markup=? WHERE job=? AND part=0", (body, style, job))
    db.executemany(
        "INSERT INTO outbox(job,part,route,kind,body,markup) VALUES (?,?,?,?,?,?)",
        [
            (job, i, row["route"], kind, value, data)
            for i, (kind, value, data) in enumerate(parts[1:], 1)
        ],
    )
    return body, style


def take(db: sqlite3.Connection, address: Address, route: str) -> Outgoing | Card | int | None:
    topic = address.topic(route)
    row = db.execute(
        """SELECT o.*,i.actor,i.status,i.generation,r.generation AS current,r.menu FROM outbox o JOIN inbox i ON i.id=o.job
           JOIN routes r ON r.route=o.route
           WHERE o.route=? AND o.state IN ('pending','sending') AND o.kind NOT IN ('progress','summary') ORDER BY o.job,o.part LIMIT 1""",
        (route,),
    ).fetchone()
    if not row:
        return take_card(db, route)
    if row["state"] == "sending":
        return None
    job, part, body = row["job"], row["part"], row["body"]
    if row["actor"] in ("schedule", "background"):
        from .scheduler import current

        if not current(db, job):
            db.execute("UPDATE runs SET alert_profile=NULL WHERE job=?", (job,))
            db.execute(
                "UPDATE outbox SET state='cancelled' WHERE job=? AND state='pending'", (job,)
            )
            return 0
    if (
        row["finding"] is not None
        and db.execute(
            "SELECT 1 FROM findings WHERE id=? AND expires<=unixepoch()", (row["finding"],)
        ).fetchone()
    ):
        db.execute(
            """UPDATE outbox SET state='cancelled',error='Событие началось'
                WHERE finding=? AND state='pending'""",
            (row["finding"],),
        )
        return 0
    if (
        (
            row["actor"] == "owner"
            or (row["actor"] == "control" and row["kind"] in ("coding", "answer"))
        )
        and row["status"] != "uncertain"
        and row["current"] != row["generation"]
    ) or (row["kind"] == "menu" and job != row["menu"]):
        db.execute("UPDATE outbox SET state='cancelled' WHERE job=? AND state='pending'", (job,))
        return 0
    delay = float(row["retry_at"]) - time.time()
    if delay > 0:
        return math.ceil(delay)
    # Документ читается с диска до отметки о начале внешнего действия.
    kind = row["kind"]
    if kind in ("document", "answer"):
        return Outgoing(job, part, body, topic, row["kind"])
    db.execute(
        "UPDATE outbox SET state='sending',attempted=? WHERE job=? AND part=?",
        (time.time(), job, part),
    )
    if kind == "coding":
        return Outgoing(job, part, body, topic, "text" if row["markup"] else "plain", row["markup"])
    if kind == "google":
        from .google_login import link

        url = link(db, job) if row["status"] in ("running", "done") else None
        if not url:
            body = "Ссылка входа в Google устарела. Для подключения запросите новую."
        return Outgoing(job, part, body, topic, kind, login=url)
    style = row["markup"]
    if (
        not part
        and row["finding"] is None
        and not style
        and not db.execute("SELECT 1 FROM outbox WHERE job=? AND part>0", (job,)).fetchone()
    ):
        try:
            body, style = prepare_parts(db, row)
        except ValueError:
            mark(db, job, part, "failed", "Ошибка деления текста или описания файла")
            return 0
    if row["actor"] not in ("owner", "background") or row["status"] != "done":
        kind = "plain"
    decision = None
    if (
        row["actor"] == "owner"
        and row["status"] == "done"
        and not db.execute("SELECT 1 FROM outbox WHERE job=? AND part>?", (job, part)).fetchone()
    ):
        decision = button(markup.validate_json(style)[0] if style and kind == "text" else body)
    return Outgoing(job, part, body, topic, kind, style, decision=decision)


async def show_card(bot: Bot, store: Database, address: Address, route: str, card: Card) -> int:
    # После take могла измениться граница удаления. Поздняя квитанция
    # также не возобновит повтор: mark принимает только активную отправку.
    if not await store.rows(
        """SELECT 1 FROM outbox o JOIN inbox i ON i.id=o.job
           WHERE o.job=? AND i.task=? AND o.route=? AND o.state='sending'
           AND i.status!='forgotten' AND o.body=?""",
        card.job,
        card.task,
        route,
        card.text,
    ):
        return 0
    topic = address.topic(route)
    message_id, error = None, None
    state, delay = "sent", EDIT_INTERVAL
    keyboard = None
    if card.buttons:
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=name, callback_data=data) for name, data in card.buttons]
            ]
        )
    try:
        if card.message_id:
            result = await bot.edit_message_text(
                chat_id=address.owner,
                message_id=card.message_id,
                text=card.text,
                reply_markup=keyboard,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                parse_mode=None,
                request_timeout=5,
            )
        else:
            result = await bot.send_message(
                chat_id=address.owner,
                message_thread_id=topic,
                text=card.text,
                reply_markup=keyboard,
                link_preview_options=LinkPreviewOptions(is_disabled=True),
                disable_notification=True,
                parse_mode=None,
                request_timeout=5,
            )
        if (
            isinstance(result, bool)
            or result.chat.id != address.owner
            or result.chat.type != "private"
            or result.message_thread_id != topic
            or result.message_id <= 0
            or card.message_id
            and card.message_id != result.message_id
        ):
            state, error = "unknown", "Нет подтверждения карточки"
        else:
            message_id = str(result.message_id)
    except TelegramRetryAfter as limited:
        state, delay = "pending", max(1, limited.retry_after)
    except TelegramBadRequest as exc:
        if not card.message_id or "message is not modified" not in exc.message.lower():
            state, error = "failed", type(exc).__name__
    except (TelegramForbiddenError, TelegramNotFound, TelegramUnauthorizedError) as exc:
        state, error = "failed", type(exc).__name__
    except Exception as exc:  # noqa: BLE001 — правку по известному ID можно повторить
        state, error = ("pending" if card.message_id else "unknown"), type(exc).__name__
        delay = 5
    await store.run(
        lambda db: mark(db, card.job, 0, state, error, message_id=message_id, retry=delay)
    )
    return 0


async def deliver(bot: Bot, store: Database, address: Address, route: str) -> int | None:
    outgoing = await store.run(lambda db: take(db, address, route))
    if isinstance(outgoing, Card):
        return await show_card(bot, store, address, route, outgoing)
    if not isinstance(outgoing, Outgoing):
        return outgoing
    state = "sent"
    message_id = error = file_id = None
    retry = 0
    plain = False
    document = None
    entities: list[MessageEntity] = []
    if outgoing.kind in ("document", "answer"):
        try:
            document = document_info(outgoing.kind, outgoing.text)
            data = (
                outgoing.text.encode()
                if outgoing.kind == "answer"
                else await asyncio.to_thread(document.load, store.path.parent)
            )
        except (ValueError, OSError):
            await store.run(
                lambda db: mark(
                    db,
                    outgoing.job,
                    outgoing.part,
                    "failed",
                    "Подготовленная версия файла недоступна",
                )
            )
            return 0

        # Пока шло чтение, /stop мог отменить ещё ожидающую часть.
        def start_file(db: sqlite3.Connection) -> int:
            from .scheduler import current

            if (
                not current(db, outgoing.job)
                and not db.execute(
                    """SELECT 1 FROM inbox i JOIN routes r ON r.route=i.route WHERE i.id=?
                   AND (i.actor='owner' OR json_extract(i.payload,'$.text') GLOB '/release show *' OR EXISTS (
                        SELECT 1 FROM coding_notes n WHERE n.job=i.id AND n.kind='result'))
                   AND i.generation=r.generation AND i.status IN ('done','failed')""",
                    (outgoing.job,),
                ).fetchone()
            ):
                return 0
            return db.execute(
                """UPDATE outbox SET state='sending',attempted=? WHERE job=? AND part=? AND state='pending'""",
                (time.time(), outgoing.job, outgoing.part),
            ).rowcount

        started = await store.run(start_file)
        if not started:
            return 0
    try:
        if document:
            result = await bot.send_document(
                chat_id=address.owner,
                message_thread_id=outgoing.topic,
                document=BufferedInputFile(data, filename=document.name),
                disable_content_type_detection=True,
                request_timeout=60 + math.ceil(document.size / 100_000),
                caption=f"Задание {outgoing.job} · SHA-256 {document.digest}",
            )
        else:
            body = outgoing.text
            if outgoing.kind == "text" and outgoing.formatting:
                body, entities = markup.validate_json(outgoing.formatting)
            key = None
            if outgoing.login:
                key = InlineKeyboardButton(text="Войти в Google", url=outgoing.login)
            elif outgoing.decision:
                key = InlineKeyboardButton(
                    text=BUTTONS[outgoing.decision][1],
                    callback_data=f"confirm:{outgoing.job}:{outgoing.decision}",
                )
            result = await bot.send_message(
                chat_id=address.owner,
                message_thread_id=outgoing.topic,
                text=body,
                entities=entities or None,
                parse_mode=None,
                disable_web_page_preview=True,
                reply_markup=InlineKeyboardMarkup(inline_keyboard=[[key]]) if key else None,
            )
        if (
            result.chat.id != address.owner
            or result.chat.type != "private"
            or result.message_thread_id != outgoing.topic
            or result.message_id <= 0
        ):
            state, error = "unknown", "Нет подтверждения адреса или номера"
        elif document and (
            not result.document
            or not result.document.file_id
            or result.document.file_size not in (None, document.size)
        ):
            state, error = "unknown", "Нет подтверждения документа"
        else:
            message_id = str(result.message_id)
            if result.document and document:
                file_id = result.document.file_id
    except TelegramRetryAfter as exc:
        state, error, retry = "pending", "Ограничение частоты", max(1, exc.retry_after)
    except TelegramBadRequest as exc:
        if entities and "can't parse entities" in exc.message.lower():
            plain = True
            state, error = "pending", "Разметка отклонена"
        else:
            state, error = "failed", type(exc).__name__
    except (
        TelegramForbiddenError,
        TelegramUnauthorizedError,
        TelegramNotFound,
        TelegramEntityTooLarge,
    ) as exc:
        state, error = "failed", type(exc).__name__
    except Exception as exc:  # noqa: BLE001 — обрыв мог произойти после приёма Telegram
        state, error = "unknown", type(exc).__name__
    await store.run(
        lambda db: mark(
            db,
            outgoing.job,
            outgoing.part,
            state,
            error,
            message_id=message_id,
            retry=retry,
            file_id=file_id,
            plain=plain,
        )
    )
    return retry


def retry_delivery(
    db: sqlite3.Connection, job: int, *, received: int | None = None, missing: int | None = None
) -> None:
    """Сверять только указанную владельцем часть. Отправкой по-прежнему владеет служба."""
    row = db.execute(
        """SELECT o.state,o.part FROM inbox i JOIN outbox o ON i.id=o.job JOIN routes r ON o.route=r.route
        WHERE i.id=? AND ((i.actor='owner' AND i.generation=r.generation AND
            (i.status='done' OR (i.status='failed' AND EXISTS(
             SELECT 1 FROM outbox WHERE job=i.id AND kind='document'))))
          OR (i.actor='control' AND i.generation=r.generation AND i.status='done' AND (
              json_extract(i.payload,'$.text') GLOB '/release *' OR EXISTS(
              SELECT 1 FROM coding_notes n JOIN coding c ON c.job=n.run
              WHERE n.job=i.id AND n.kind='result' AND c.candidate IS NOT NULL)))
          OR (i.actor IN ('schedule','background') AND i.status IN ('done','failed','uncertain')
              AND EXISTS(SELECT 1 FROM runs x JOIN plans p ON p.id=x.plan
              WHERE x.job=i.id AND x.revision=p.revision AND p.state!='deleted'
                AND (p.kind!='google_access' OR x.alert_profile=p.body))))
        AND o.part>=0 AND o.state IN ('failed','unknown') AND NOT EXISTS (
            SELECT 1 FROM outbox WHERE job=i.id AND state IN ('sending','pending')) ORDER BY o.part LIMIT 1""",
        (job,),
    ).fetchone()
    if not row:
        raise RuntimeError("Нет отклонённой доставки активной беседы. Проверьте статус и чат.")
    part = row["part"]
    if row["state"] == "unknown":
        if (received, missing) not in ((part + 1, None), (None, part + 1)):
            raise RuntimeError(
                f"Сверьте часть {part + 1} в чате. Укажите --received или --missing и её номер."
            )
        if received:
            db.execute(
                "UPDATE outbox SET state='verified',error=NULL WHERE job=? AND part=?", (job, part)
            )
    elif received is not None or missing is not None:
        raise RuntimeError("Часть отклонена. Для повтора не нужна сверка.")
    db.execute(
        """UPDATE outbox SET state='pending',error=NULL,retry_at=0
           WHERE job=?1 AND part>=?2 AND state IN ('failed','unknown','cancelled')
             AND NOT EXISTS (SELECT 1 FROM outbox next
                WHERE next.job=?1 AND next.part>?2 AND next.part<=outbox.part
                  AND next.state IN ('failed','unknown'))""",
        (job, part),
    )
    # Карточку редактируем только по известному номеру и после обычной очереди.
    # Отзываем выбор уже сейчас, в том числе при сверке из CLI.
    db.execute(
        """UPDATE outbox SET state='pending',markup=NULL WHERE kind='summary'
           AND state='sent' AND message_id IS NOT NULL AND job=(
              SELECT id FROM inbox WHERE source='progress' AND status!='forgotten'
              AND external_id=CAST((SELECT task FROM inbox WHERE id=?) AS TEXT))""",
        (job,),
    )
    # За время сверки другого сообщения находку могли уже передать, в том числе
    # с новой ценой. Не восстанавливаем ни прежний текст, ни его документы.
    db.execute(
        """UPDATE outbox SET state='cancelled',error='Есть более новая публикация'
        WHERE job=? AND state='pending' AND finding IN (
            SELECT old.id FROM findings old JOIN findings new
              ON new.subject=old.subject AND new.id>old.id
            JOIN outbox o ON o.finding=new.id
            WHERE old.job=? AND o.kind IN ('text','plain') AND o.state NOT IN ('failed','cancelled')
        )""",
        (job, job),
    )


def delivery_click(db: sqlite3.Connection, route: str, message: int, data: str) -> str:
    """Обработать решение владельца под тем же замком, что и приём callback."""
    stale = "Кнопка устарела. Сверьте доставку через /delivery в исходной теме."
    match = re.fullmatch(
        r"delivery:([1-9][0-9]{0,17}):([1-9][0-9]{0,5}):[a-f0-9]{16}:(miss|ok|retry)", data
    )
    if not match:
        return stale
    job, part, choice = int(match[1]), int(match[2]), match[3]
    if not db.execute(
        """SELECT 1 FROM inbox i JOIN routes r USING(route,session,generation)
           JOIN inbox card USING(route,session,generation,task)
           JOIN outbox o ON o.job=card.id JOIN outbox answer ON answer.job=i.id
           WHERE i.id=? AND i.route=? AND i.actor='owner' AND i.status IN ('done','failed')
           AND card.source='progress' AND card.status='done'
           AND o.kind='summary' AND o.route=i.route AND o.message_id=? AND o.state='sent'
           AND o.markup=? AND o.delivered>=unixepoch()-?
           AND answer.route=i.route AND answer.part=? AND answer.state=?""",
        (
            job,
            route,
            str(message),
            data.rsplit(":", 1)[0],
            LIFETIME,
            part - 1,
            "failed" if choice == "retry" else "unknown",
        ),
    ).fetchone():
        return stale
    try:
        retry_delivery(
            db,
            job,
            received=part if choice == "ok" else None,
            missing=part if choice == "miss" else None,
        )
    except RuntimeError:
        return stale
    if choice == "ok":
        return f"Получение части {part} отмечено. Дошлю только оставшиеся части."
    return f"Продолжу доставку с части {part}."


async def sender(bot: Bot, store: Database, address: Address, route: str) -> None:
    while True:
        event = store.changed
        delay = await deliver(bot, store, address, route)
        if delay is None:
            await event.wait()
        elif delay:
            try:
                async with asyncio.timeout(delay):
                    await event.wait()
            except TimeoutError:
                pass

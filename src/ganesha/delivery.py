"""Доставка адресована исходной работе. После неясного исхода не повторять."""

import asyncio
import math
import sqlite3
import time
from dataclasses import dataclass

import regex
from aiogram import Bot
from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNotFound,
    TelegramRetryAfter,
    TelegramUnauthorizedError,
)

from .db import Database
from .telegram import Address


def split_text(text: str, limit: int = 4096) -> list[str]:
    """Резать по границам графем. Лимит в единицах UTF-16 консервативен."""
    if len(text.encode("utf-16-le")) <= limit * 2:
        return [text]
    parts = []
    units = start = boundary = 0
    for match in regex.finditer(r"\X", text):
        size = len(match[0].encode("utf-16-le")) // 2
        if size > limit:
            raise ValueError("Одна графема превышает лимит Telegram")
        if units + size > limit:
            end = boundary if boundary > start else match.start()
            parts.append(text[start:end])
            start = end
            units = len(text[start : match.start()].encode("utf-16-le")) // 2
            if units + size > limit:
                parts.append(text[start : match.start()])
                start = match.start()
                units = 0
        units += size
        if match[0].isspace() and units > limit // 2:
            boundary = match.end()
    parts.append(text[start:])
    return parts


@dataclass(frozen=True)
class Outgoing:
    job: int
    part: int
    text: str
    topic: int | None


def mark(
    db: sqlite3.Connection,
    job: int,
    part: int,
    state: str,
    error: str | None = None,
    message_id: str | None = None,
    retry: int = 0,
) -> None:
    db.execute(
        """UPDATE outbox SET state=?,error=?,message_id=?,retry_at=?
                  WHERE job=? AND part=? AND state='sending'""",
        (state, error, message_id, time.time() + retry if retry else 0, job, part),
    )
    if state in ("unknown", "failed"):
        db.execute(
            """UPDATE outbox SET state='cancelled' WHERE job=? AND state='pending'""", (job,)
        )


def take(db: sqlite3.Connection, address: Address, route: str) -> Outgoing | int | None:
    topic = address.topic(route)
    row = db.execute(
        """SELECT o.*,i.actor,i.status,i.generation,r.generation AS current,r.menu FROM outbox o JOIN inbox i ON i.id=o.job
           JOIN routes r ON r.route=o.route
           WHERE o.route=? AND o.state IN ('pending','sending') ORDER BY o.job,o.part LIMIT 1""",
        (route,),
    ).fetchone()
    if not row or row["state"] == "sending":
        return None
    job, part, body = row["job"], row["part"], row["body"]
    if (
        row["actor"] == "owner"
        and row["status"] != "uncertain"
        and row["current"] != row["generation"]
    ) or (row["kind"] == "menu" and job != row["menu"]):
        db.execute("UPDATE outbox SET state='cancelled' WHERE job=? AND state='pending'", (job,))
        return 0
    delay = float(row["retry_at"]) - time.time()
    if delay > 0:
        return math.ceil(delay)
    db.execute("UPDATE outbox SET state='sending' WHERE job=? AND part=?", (job, part))
    if not part:
        try:
            pieces = split_text(body)
        except ValueError:
            mark(db, job, part, "failed", "Слишком длинный символ")
            return 0
        if len(pieces) > 1:
            body = pieces[0]
            db.execute("UPDATE outbox SET body=? WHERE job=? AND part=0", (body, job))
            db.executemany(
                "INSERT INTO outbox(job,part,route,body) VALUES (?,?,?,?)",
                [(job, i, route, piece) for i, piece in enumerate(pieces[1:], 1)],
            )
    return Outgoing(job, part, body, topic)


async def deliver(bot: Bot, store: Database, address: Address, route: str) -> int | None:
    outgoing = await store.run(lambda db: take(db, address, route))
    if not isinstance(outgoing, Outgoing):
        return outgoing
    state = "sent"
    message_id = error = None
    retry = 0
    try:
        result = await bot.send_message(
            chat_id=address.owner,
            message_thread_id=outgoing.topic,
            text=outgoing.text,
            parse_mode=None,
            disable_web_page_preview=True,
        )
        if (
            result.chat.id != address.owner
            or result.chat.type != "private"
            or result.message_thread_id != outgoing.topic
            or result.message_id <= 0
        ):
            state, error = "unknown", "Нет подтверждения адреса или номера"
        else:
            message_id = str(result.message_id)
    except TelegramRetryAfter as exc:
        state, error, retry = "pending", "Ограничение частоты", max(1, exc.retry_after)
    except (
        TelegramBadRequest,
        TelegramForbiddenError,
        TelegramUnauthorizedError,
        TelegramNotFound,
    ) as exc:
        state, error = "failed", type(exc).__name__
    except Exception as exc:  # noqa: BLE001 — обрыв мог произойти после приёма Telegram
        state, error = "unknown", type(exc).__name__
    await store.run(
        lambda db: mark(db, outgoing.job, outgoing.part, state, error, message_id, retry)
    )
    return retry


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

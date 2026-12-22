"""Обновление из общей main в Telegram. Подготовка идёт рядом с беседой, выпускает владелец."""

import asyncio
import re
import sqlite3
from contextlib import suppress
from functools import partial
from pathlib import Path

from aiogram.types import MessageEntity

from . import launcher, releases, rollout, update
from .config import Settings
from .db import Database
from .formatting import markup, split_text, units
from .inbox import Input, insert
from .releases import Invalid
from .work import finish

# Просьба ждёт в своём маршруте. Очередь темы и её /stop остаются свободными.
QUEUE = "update"
RELEASE = re.compile(r"/release (approve|reject|show) ([a-f0-9]{64})")
SHOW = "/release show "
RETRY = "Рабочая версия прежняя. Повторить · /update"
NEXT = "\n\nСейчас работает сборка {}\nПодготовить новое обновление · /update"


class Closed(Exception):
    pass


def request(db: sqlite3.Connection, source: str, job: int, item: Input) -> str:
    text = item.text
    if not item.unquoted or text not in ("/update", "/update check", "/check"):
        return (
            "Отправьте команду отдельным сообщением, без цитаты и оформления.\n"
            "Проверить и подготовить обновление · /update\nТолько проверить · /update check"
        )
    if db.execute("SELECT 1 FROM inbox WHERE status='queued' AND route=?", (QUEUE,)).fetchone():
        return "Обновление уже проверяется. Результат придёт в тему, где его запросили."
    insert(
        db,
        source,
        Input(actor="control", route=QUEUE, external_id=f"update:{job}", text=text, reply_to=job),
    )
    if text != "/update":
        return "Сверяю рабочую версию с main."
    return (
        "Сверяю рабочую версию с main. Если есть что обновить, проверю сборку и пришлю отчёт "
        "сюда. Обычно это несколько минут, на слабом сервере дольше. Беседа продолжает работать. "
        "Остановить · /stop"
    )


def wanted(db: sqlite3.Connection, job: int) -> None:
    if not db.execute("SELECT 1 FROM inbox WHERE id=? AND status='queued'", (job,)).fetchone():
        raise Closed


def answer(db: sqlite3.Connection, job: int, body: str, key: str = "", report: str = "") -> None:
    """Закрыть просьбу и ответить в исходной теме. После отмены поздний итог не приходит."""
    wanted(db, job)
    finish(db, job, "done")
    origin = db.execute(
        """SELECT o.source,r.* FROM inbox i JOIN inbox o ON o.id=json_extract(i.payload,'$.reply_to')
           JOIN routes r ON r.route=o.route WHERE i.id=?""",
        (job,),
    ).fetchone()
    note, _ = insert(
        db,
        origin["source"],
        Input(
            actor="control",
            route=origin["route"],
            external_id=f"update:{job}:result",
            text=SHOW + key if key else "",
        ),
    )
    db.execute(
        "UPDATE inbox SET session=?,generation=? WHERE id=?",
        (origin["session"], origin["generation"], note),
    )
    if key:
        display(db, note, body, report)
    else:
        finish(db, note, "done", body)


def display(db: sqlite3.Connection, job: int, title: str, report: str) -> None:
    """Карточка с точными командами и файл. По касанию Telegram копирует команду целиком."""
    finish(db, job, "done", title)
    codes = [
        MessageEntity(type="code", offset=units(title[: found.start()]), length=len(found[0]))
        for found in RELEASE.finditer(title)
    ]
    style = markup.dump_json((title, codes), exclude_none=True).decode()
    db.execute("UPDATE outbox SET kind='coding',markup=? WHERE job=?", (style, job))
    db.execute(
        """INSERT INTO outbox(job,part,route,kind,body)
           SELECT job,1,route,'answer',? FROM outbox WHERE job=?""",
        (report, job),
    )


def cancel(db: sqlite3.Connection, route: str) -> bool:
    """/stop и /new в теме запроса. Запущенную проверку снимает serve."""
    row = db.execute(
        """SELECT i.id FROM inbox i JOIN inbox o ON o.id=json_extract(i.payload,'$.reply_to')
           WHERE i.status='queued' AND i.route=? AND o.route=?""",
        (QUEUE, route),
    ).fetchone()
    if row:
        answer(
            db,
            row["id"],
            "Останавливаю проверку обновления. Начатый запрос к GitHub может ещё завершаться, "
            "новая проверка начнётся после него. " + RETRY,
        )
    return bool(row)


def recover(db: sqlite3.Connection) -> None:
    """После перезапуска не повторяем тяжёлую работу сами."""
    for row in db.execute(
        "SELECT id FROM inbox WHERE status='queued' AND route=?", (QUEUE,)
    ).fetchall():
        answer(
            db, row["id"], "Проверка обновления прервана перезапуском службы. Повторить · /update"
        )


def status(home: Path, service: rollout.Systemd) -> str:
    """Версию называет запущенный процесс, а не указатель на диске."""
    key = launcher.receipt(home, service).get("build")
    running = "Запущенная версия не подтвердила готовность."
    if key:
        running = f"Работает сборка {key}\nGit {releases.load(home / 'releases', key).revision}"
    state = rollout.read(home)
    latest = state.outcome(state.latest) if state.latest else "Обновлений ещё не было."
    return f"{running}\n\nПоследнее обновление\n{latest}"


def clip(text: str) -> str:
    """Карточка с командами должна поместиться в одно сообщение."""
    first, *rest = split_text(text, 1500)
    return first.rstrip() + "\n  … список сокращён" if rest else text


async def attempt(home: Path, *, whole: bool) -> tuple[str, str, str]:
    lines: list[str] = []
    try:
        offer = await update.threaded(
            lambda cancelled: update.review(
                home, lambda text: lines.append(clip(text)), cancelled, status
            )
        )
        if offer and whole:
            root = home / "releases"
            build = await update.prepare(root, offer)
            report = await asyncio.to_thread(releases.show, root, build.key)
            return (
                "Обновление проверено и ждёт решения. Служба работает на прежней версии.\n\n"
                + update.summary(build, clip("\n  ".join(offer.changes)))
                + "\n\nПолный отчёт и diff в файле ниже. После просмотра отправьте одну из команд, "
                "касание копирует её целиком.\n\n"
                f"Обновить\n/release approve {build.key}\n\n"
                f"Отказаться\n/release reject {build.key}\n\n"
                f"Показать отчёт ещё раз\n{SHOW}{build.key}",
                build.key,
                report,
            )
        if offer:
            lines.append("Проверить сборку и получить отчёт · /update")
    except Exception as exc:  # noqa: BLE001 — сбой подготовки не останавливает беседу
        lines.append(f"\n{rollout.reason(exc)}\n\n{RETRY}")
    return "\n".join(lines), "", ""


async def serve(store: Database, settings: Settings) -> None:
    """Одна просьба за раз. Когда её закрывают в базе, watched снимает работу."""
    while True:
        event = store.changed
        rows = await store.rows(
            "SELECT id,payload FROM inbox WHERE status='queued' AND route=? ORDER BY id LIMIT 1",
            QUEUE,
        )
        if not rows:
            await event.wait()
            continue
        job = rows[0]["id"]
        whole = Input.model_validate_json(rows[0]["payload"]).text == "/update"
        with suppress(Closed):
            body, key, report = await store.watched(
                partial(wanted, job=job), partial(attempt, settings.releases.parent, whole=whole)
            )
            await store.run(partial(answer, job=job, body=body, key=key, report=report))


CARD = """SELECT a.body,b.body FROM inbox i JOIN inbox card USING(source,route)
          JOIN outbox a ON a.job=card.id AND a.part=0 AND a.kind='coding'
          JOIN outbox b ON b.job=card.id AND b.part=1 AND b.kind='answer'
          WHERE i.id=? AND card.id<i.id AND card.actor='control'
            AND json_extract(card.payload,'$.text')=?"""


def redisplay(db: sqlite3.Connection, job: int, key: str, title: str) -> None:
    """Повторить сохранённый отчёт. После решения вместо приглашения стоит его исход."""
    card = db.execute(CARD + " ORDER BY card.id LIMIT 1", (job, SHOW + key)).fetchone()
    if card:
        display(db, job, title or card[0], card[1])


def ordered(db: sqlite3.Connection, job: int, item: Input) -> bool:
    """Показ доступен в исходной теме. Решение ещё требует доставки обеих частей в ту же беседу."""
    match = RELEASE.fullmatch(item.text)
    if not match or not item.unquoted or not item.external_id.isdigit():
        return False
    card = (job, SHOW + match[2])
    if match[1] == "show":
        return bool(db.execute(CARD, card).fetchone())
    return bool(
        db.execute(
            CARD
            + """ AND EXISTS (SELECT 1 FROM routes r WHERE r.route=i.route
                   AND (r.session,r.generation)=(i.session,i.generation)
                   AND (r.session,r.generation)=(card.session,card.generation))
                 AND a.state IN ('sent','verified') AND b.state='sent'
                 AND CAST(b.message_id AS INTEGER)>0 AND CAST(b.message_id AS INTEGER)<?
                 AND (a.state='verified' OR CAST(a.message_id AS INTEGER)<CAST(b.message_id AS INTEGER))
                 AND (? IS NULL OR ?=card.id)""",
            (*card, int(item.external_id), item.reply_to, item.reply_to),
        ).fetchone()
    )


def outcome(state: rollout.Journal, key: str, build: str) -> str:
    """Запись журнала могла устареть, поэтому рядом называем версию этого процесса."""
    text = state.outcome(key)
    if key == build:
        return text
    if state.entries[key]["stage"] == "live":
        text = "Эта сборка уже была выпущена, позже её сменила другая.\n" + text.split("\n", 1)[1]
    return text + NEXT.format(build)


async def release(store: Database, settings: Settings, job: int, item: Input) -> str:
    """Во время переключения команда лежит в очереди. Новая служба доставляет итог."""
    match = RELEASE.fullmatch(item.text)
    assert match
    action, key = match.groups()
    home, build = settings.releases.parent, settings._build
    service = rollout.Systemd(home)
    try:
        if not await asyncio.to_thread((home / "manager/gate.pyz").is_file):
            return "Для выпуска установите службу через ganesha service install."
        state = await asyncio.to_thread(rollout.read, home)
        decided, note = key in state.entries, ""
        if decided:
            note = outcome(state, key, build)
        elif not await store.run(lambda db: ordered(db, job, item)):
            return "Показ или разрешение уже не действуют."
        elif (await asyncio.to_thread(releases.load, settings.releases, key)).parent != build:
            note = "Отчёт устарел, после проверки сменилась рабочая версия." + NEXT.format(build)
        if action == "show":
            await store.run(partial(redisplay, job=job, key=key, title=note))
            return note
        if not decided:
            if note:
                return note
            approved = action == "approve"
            if approved and await store.rows(
                """SELECT 1 FROM inbox WHERE id>? AND route=? AND status='queued'
                   AND actor='control' AND json_extract(payload,'$.text')=?""",
                job,
                item.route,
                "/release reject " + key,
            ):
                return "Получен последующий отказ."
            await asyncio.to_thread(rollout.decide, home, build, key, job, approved)
            state = await asyncio.to_thread(rollout.read, home)
        if state.entries[key]["stage"] == "queued":
            # Запрос обрабатывает другой unit. Остановленный poller ему не нужен.
            try:
                await asyncio.to_thread(service.run, "start", "--no-block", service.gate)
                while state.entries[key]["stage"] in rollout.PENDING:
                    await asyncio.sleep(0.5)
                    state = await asyncio.to_thread(rollout.read, home)
                    if state.entries[key]["stage"] in rollout.PENDING:
                        running = await asyncio.to_thread(
                            service.run, "is-active", service.gate, check=False
                        )
                        if running not in ("active", "activating"):
                            state = await asyncio.to_thread(rollout.abandon, home, key)
                            break
            except Invalid:
                state = await asyncio.to_thread(rollout.abandon, home, key)
        return outcome(state, key, build)
    except Invalid as exc:
        return str(exc)
    except (OSError, ValueError):
        return "Не удалось подтвердить выпуск. Проверьте ganesha service status."

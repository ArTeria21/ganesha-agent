"""Один явный getUpdates. Владелец и команды проверяются до запуска модели."""

import asyncio
import json
import logging
import re
import secrets
import sqlite3
import time
from collections.abc import Buffer as BytesLike
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from io import BytesIO
from zoneinfo import ZoneInfo

import aiohttp
from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import (
    AiogramError,
    ClientDecodeError,
    TelegramConflictError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
    TelegramUnauthorizedError,
)
from aiogram.methods import GetFile, GetMe, GetUpdates, Response, TelegramMethod
from aiogram.types import (
    BotCommand,
    BotCommandScopeChat,
    BotFullInfo,
    MenuButtonCommands,
    Message,
    TextQuote,
    Update,
)

from . import tracing
from .config import Settings
from .consent import click, visible
from .costs import Unavailable
from .db import Database
from .inbox import Input
from .media import Upload
from .media_codec import MAX_INPUT
from .progress import save_click
from .telegram_sessions import COMMANDS, receive
from .telegram_status import PollState

log = logging.getLogger(__name__)


class TelegramSession(AiohttpSession):
    """Сохранить класс HTTP-ошибки чтения при нестандартном теле ответа."""

    def check_response[T](
        self, bot: Bot, method: TelegramMethod[T], status_code: int, content: str
    ) -> Response[T]:
        try:
            return super().check_response(bot, method, status_code, content)
        except (ClientDecodeError, TypeError):
            # aiogram разбирает JSON до статуса, а при 5xx ищет строку в
            # description, которое может отсутствовать. Запись не переоцениваем.
            reading = isinstance(method, GetUpdates | GetMe | GetFile)
            if reading:
                if 500 <= status_code < 600:
                    raise TelegramServerError(method, f"HTTP {status_code}") from None
                if status_code == 401:
                    raise TelegramUnauthorizedError(method, "HTTP 401") from None
                if status_code == 409:
                    raise TelegramConflictError(method, "HTTP 409") from None
            raise


@dataclass(frozen=True)
class Address:
    bot: int
    owner: int

    @property
    def source(self) -> str:
        return f"telegram:{self.bot}"

    def route(self, topic: int | None) -> str:
        return f"{self.source}:{self.owner}:{topic or 0}"

    def topic(self, route: str) -> int | None:
        number = int(route.rsplit(":", 1)[1])
        if number < 0 or self.route(number) != route:
            raise ValueError("Чужой адрес доставки")
        return number or None


def personal(message: Message, *, bot: int | None = None) -> bool:
    actor = message.from_user
    return bool(
        message.chat.type == "private"
        and actor
        and actor.is_bot == (bot is not None)
        and actor.id == (bot or message.chat.id)
        and message.chat.id > 0
        and message.message_id > 0
        and not message.sender_chat
        and not message.sender_business_bot
        and not message.business_connection_id
        and not message.via_bot
        and not message.guest_query_id
        and not message.guest_bot_caller_user
        and not message.guest_bot_caller_chat
        and not message.forward_origin
        and not message.forward_date
        and not message.forward_from
        and not message.forward_from_chat
        and not message.forward_sender_name
        and not message.is_automatic_forward
        and not message.direct_messages_topic
        and (not message.is_topic_message or message.message_thread_id)
        and (message.message_thread_id is None or message.message_thread_id > 0)
    )


@dataclass(frozen=True)
class Text:
    update: int
    owner: int
    message: int
    topic: int | None
    text: str
    reply: int | None
    query: str | None = None
    upload: Upload | None = None
    owner_reply: int | None = None
    sent_at: int | None = None
    unquoted: bool = True
    quote: TextQuote | None = None


def attachment(message: Message) -> Upload | None:
    if message.photo:
        pic = max(message.photo, key=lambda p: p.width * p.height)
        return Upload("photo", pic.file_id, pic.file_size, message.media_group_id)
    if voice := message.voice:
        return Upload("voice", voice.file_id, voice.file_size, message.media_group_id)
    if audio := message.audio:
        return Upload(
            "audio", audio.file_id, audio.file_size, message.media_group_id, audio.file_name
        )
    if doc := message.document:
        return Upload("document", doc.file_id, doc.file_size, message.media_group_id, doc.file_name)
    return None


def _download_delay(error: Exception, attempt: int) -> int | None:
    if isinstance(error, TelegramRetryAfter):
        return max(1, error.retry_after)
    if isinstance(error, aiohttp.ClientResponseError):
        if error.status not in (408, 429) and not 500 <= error.status < 600:
            return None
        if error.headers and (value := error.headers.get("Retry-After")):
            return max(1, int(value)) if value.isdecimal() and len(value) <= 3 else None
    elif not isinstance(
        error,
        (
            TelegramNetworkError,
            TelegramServerError,
            ClientDecodeError,
            UnicodeDecodeError,
            TimeoutError,
            ConnectionError,
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
        ),
    ):
        return None
    return attempt


async def download(bot: Bot, file_id: str, expected: int | None = None) -> bytes:
    """Повторяем только чтение. Каждая попытка получает свежий путь и пустой буфер."""

    class Buffer(BytesIO):
        def write(self, data: BytesLike, /) -> int:
            if self.tell() + memoryview(data).nbytes > MAX_INPUT:
                raise Unavailable("Вложение превышает 20 МБ.")
            return super().write(data)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 90
    for attempt in range(1, 4):
        stage = "getFile"
        try:
            async with asyncio.timeout_at(deadline):
                info = await bot.get_file(file_id, request_timeout=15)
                if info.file_size and info.file_size > MAX_INPUT:
                    raise Unavailable("Вложение превышает 20 МБ.")
                if not info.file_path:
                    raise Unavailable("Файл Telegram недоступен.")
                stage = "download"
                with Buffer() as buf:
                    await bot.download_file(info.file_path, destination=buf, timeout=60)
                    data = buf.getvalue()
                size = expected if expected is not None else info.file_size
                if not data or (size is not None and len(data) != size):
                    raise aiohttp.ClientPayloadError("Неполный файл")
                return data
        except Unavailable:
            raise
        except Exception as error:  # noqa: BLE001 — текст исключения может содержать токен
            delay = _download_delay(error, attempt)
            log.warning(
                "Telegram %s attempt=%d error=%s status=%s",
                stage,
                attempt,
                type(error).__name__,
                error.status if isinstance(error, aiohttp.ClientResponseError) else "-",
            )
        if delay is None or attempt == 3 or delay >= deadline - loop.time():
            break
        await asyncio.sleep(delay)
    raise Unavailable("Не удалось загрузить вложение из Telegram.")


def extract(update: Update, bot: int, username: str) -> Text | None:
    if query := update.callback_query:
        origin = query.message
        if (
            not isinstance(origin, Message)
            or not personal(origin, bot=bot)
            or query.from_user.is_bot
            or query.from_user.id != origin.chat.id
            or query.inline_message_id
            or not query.id
            or not query.data
        ):
            return None
        return Text(
            update.update_id,
            origin.chat.id,
            origin.message_id,
            origin.message_thread_id,
            query.data,
            None,
            query.id,
        )
    message = update.message
    if not message or not personal(message):
        return None
    if (
        message.forum_topic_created
        or message.forum_topic_edited
        or message.forum_topic_closed
        or message.forum_topic_reopened
        or message.general_forum_topic_hidden
        or message.general_forum_topic_unhidden
    ):
        return None
    reply = message.reply_to_message
    # В теме Telegram может привязать обычное сообщение к событию её создания.
    if (
        reply
        and reply.forum_topic_created
        and reply.chat.id == message.chat.id
        and message.message_thread_id is not None
        and (reply.message_thread_id or reply.message_id) == message.message_thread_id
        and not message.quote
    ):
        reply = None
    previous = 0 if reply or message.external_reply else None
    if (
        reply
        and not message.external_reply
        and personal(reply, bot=bot)
        and reply.chat.id == message.chat.id
        and reply.message_thread_id in (None, message.message_thread_id)
    ):
        previous = reply.message_id
    upload = attachment(message)
    body = (message.caption if upload else message.text) or ""
    if not upload and (name := re.match(r"^(/[a-zA-Z0-9_]{1,32})@(\w+)(?=\s|$)", body)):
        if name[2].casefold() != username.casefold():
            return None
        body = name[1] + body[name.end() :]
    return Text(
        update.update_id,
        message.chat.id,
        message.message_id,
        message.message_thread_id,
        body,
        previous,
        upload=upload,
        sent_at=int(message.date.timestamp()),
        quote=message.quote,
        unquoted=not any(
            e.type in ("blockquote", "expandable_blockquote", "code", "pre")
            for e in message.entities or ()
        ),
        owner_reply=reply.message_id
        if reply and personal(reply) and reply.chat.id == message.chat.id
        else None,
    )


def selection(quote: TextQuote | None, ref: sqlite3.Row | None) -> str | None:
    """Проверяем выделение по доставленной части. Смещение Telegram приблизительное."""
    if (
        not quote
        or not quote.text
        or not ref
        or ref["actor"] == "control"
        or ref["kind"] not in ("text", "plain")
    ):
        return None
    body = visible(ref)
    start = body.find(quote.text)
    if start < 0:
        return None
    if body.find(quote.text, start + 1) >= 0:
        # У повторяющегося фрагмента нужна точная позиция после снятия разметки.
        encoded = body.encode("utf-16-le")
        offset = 2 * quote.position
        if offset < 0 or not encoded.startswith(quote.text.encode("utf-16-le"), offset):
            return None
        start = len(encoded[:offset].decode("utf-16-le"))
    # Не оставляем второй копии сообщения даже для старой версии research_python.
    return json.dumps(
        {
            "start": start,
            "length": len(quote.text),
            "digest": sha256(body.encode()).hexdigest(),
            "position": quote.position,
            "is_manual": bool(quote.is_manual),
        }
    )


def save_packet(
    db: sqlite3.Connection,
    bot: int,
    owner: int | None,
    code: str | None,
    events: tuple[Text, ...],
    offset: int,
    zone: ZoneInfo,
    settings: Settings | None = None,
    closed: list[int] | None = None,
) -> Address | None:
    source = f"telegram:{bot}"
    row = db.execute("SELECT bot,owner,paired_message FROM telegram").fetchone()
    address = None
    paired_message = None
    if row:
        if row["bot"] != bot or (owner and owner != row["owner"]) or code:
            raise RuntimeError("Привязка не соответствует настройкам Telegram")
        address = Address(bot, row["owner"])
        paired_message = row["paired_message"]
    elif not code:
        raise RuntimeError("Выполните ganesha pair для привязки владельца")
    for event in events:
        if event.query:
            if address and address.owner == event.owner:
                if click(
                    db,
                    source,
                    address.route(event.topic),
                    event.update,
                    event.query,
                    event.message,
                    event.text,
                ):
                    continue
                save_click(
                    db,
                    source,
                    address.route(event.topic),
                    event.update,
                    event.query,
                    event.message,
                    event.text,
                )
            continue
        if address is None:
            if owner and event.owner != owner:
                continue
            if (
                event.upload
                or not code
                or not secrets.compare_digest(event.text.encode(), f"/start {code}".encode())
            ):
                continue
            address = Address(bot, event.owner)
            paired_message = event.message
            db.execute(
                "INSERT INTO telegram(singleton,bot,owner,paired_message,received) VALUES (1,?,?,?,unixepoch())",
                (bot, event.owner, paired_message),
            )
            continue
        if address.owner != event.owner or event.message == paired_message:
            continue
        route = address.route(event.topic)
        ref = (
            db.execute(
                """SELECT o.job,o.part,o.kind,o.body,o.markup,i.actor FROM outbox o
                   JOIN inbox i ON i.id=o.job
                   WHERE o.route=? AND o.message_id=? AND o.state='sent' AND i.status!='forgotten'""",
                (route, str(event.reply)),
            ).fetchone()
            if event.reply
            else None
        )
        parent = (
            db.execute(
                """SELECT i.id FROM inbox i JOIN routes r ON r.route=i.route
            JOIN media m ON m.job=i.id WHERE i.source=? AND i.external_id=? AND i.route=?
                AND i.actor='owner' AND i.session=r.session""",
                (source, str(event.owner_reply), route),
            ).fetchone()
            if event.owner_reply
            else None
        )
        item = Input(
            reply_media=parent[0] if parent else None,
            external_id=str(event.message),
            route=route,
            actor="owner",
            text="/start" if re.match(r"^/start\s", event.text.strip()) else event.text,
            update_id=event.update,
            sent_at=event.sent_at,
            reply_to=ref["job"] if ref else None,
            reply_part=ref["part"] if ref else None,
        )
        receive(
            db,
            source,
            item,
            zone,
            settings=settings,
            upload=event.upload,
            unquoted=event.unquoted,
            has_quote=event.quote is not None,
            verified_quote=selection(event.quote, ref),
            is_reply=event.reply is not None or event.quote is not None,
            to_menu=bool(ref and ref["kind"] == "menu"),
            closed=closed,
        )
    db.execute("UPDATE telegram SET received=unixepoch()")
    db.execute(
        """INSERT INTO offsets VALUES (?,?) ON CONFLICT(source)
                  DO UPDATE SET position=excluded.position""",
        (source, offset),
    )
    return address


def commit_packet(
    db: sqlite3.Connection, save: Callable[..., Address | None]
) -> tuple[Address | None, list[int]]:
    closed: list[int] = []  # Заново для каждой попытки после отката.
    return save(db, closed=closed), closed


async def poll(
    bot: Bot, username: str, store: Database, settings: Settings, *, code: str | None = None
) -> Address:
    store.retry_transient = True
    zone = await asyncio.to_thread(ZoneInfo, settings.timezone)
    # После недели тишины Telegram может начать с произвольного номера.
    rows = await store.rows(
        """SELECT position,received FROM offsets,telegram
        WHERE source=? AND bot=?""",
        f"telegram:{bot.id}",
        bot.id,
    )
    offset = int(rows[0][0]) if rows else None
    received = int(rows[0]["received"]) if rows else 0
    path = store.path.with_name("telegram-poll.json")
    health = PollState()
    await asyncio.to_thread(health.save, path)
    while True:
        if not 0 <= time.time() - received < 6 * 86400:
            offset = None
        try:
            updates = await bot.get_updates(
                offset=offset,
                timeout=25,
                request_timeout=35,
                allowed_updates=["message", "callback_query"],
            )
        except (
            TelegramRetryAfter,
            TelegramNetworkError,
            TelegramServerError,
            ClientDecodeError,
            UnicodeDecodeError,
            TimeoutError,
        ) as exc:
            # При обрыве декодирования в клиенте статус может быть потерян.
            delay = max(1, exc.retry_after) if isinstance(exc, TelegramRetryAfter) else 3
            await health.observe(path, exc, delay)
            await asyncio.sleep(delay)
            continue
        except (TelegramUnauthorizedError, TelegramConflictError):
            raise RuntimeError("Проверьте токен и отсутствие второго получателя Telegram") from None
        await health.observe(path)
        if not updates:
            continue
        fresh = [u for u in updates if offset is None or u.update_id >= offset]
        if not fresh:
            continue
        packet = tuple(m for u in fresh if (m := extract(u, bot.id, username)) is not None)
        next_offset = max(u.update_id for u in fresh) + 1
        commit = partial(
            save_packet,
            bot=bot.id,
            owner=settings.telegram_owner_id,
            code=code,
            events=packet,
            offset=next_offset,
            zone=zone,
            settings=settings,
        )
        address, _ = await store.run(
            partial(commit_packet, save=commit),
            committed=lambda result: tracing.closed(store, result[1]),
        )
        offset = next_offset
        received = int(time.time())
        if address:
            queries = {e.query: e.update for e in packet if e.query and e.owner == address.owner}
            async with asyncio.TaskGroup() as answers:
                for query, position in queries.items():
                    answers.create_task(answer_click(bot, store, address, query, position))
        if code and address:
            return address


async def answer_click(
    bot: Bot, store: Database, address: Address, query: str, position: int
) -> None:
    rows = await store.rows(
        "SELECT CASE actor WHEN 'owner' THEN 'Выбор принят.' ELSE answer END FROM inbox WHERE source=? AND external_id=? AND json_extract(payload,'$.update_id')=?",
        address.source,
        f"callback:{query}",
        position,
    )
    if not rows:
        return
    try:
        await bot.answer_callback_query(query, text=rows[0][0], show_alert=True, request_timeout=3)
    except (AiogramError, TimeoutError, UnicodeDecodeError):
        # Запрос мог устареть. Ответ доступен повторно с самой карточки.
        return


async def account(
    bot: Bot, store: Database, settings: Settings
) -> tuple[BotFullInfo, Address | None]:
    me = await bot.get_me()
    if not me.is_bot or me.id != bot.id or not me.username:
        raise RuntimeError("Не удалось проверить бота Telegram")
    rows = await store.rows("SELECT bot,owner FROM telegram")
    if not rows:
        return me, None
    address = Address(rows[0]["bot"], rows[0]["owner"])
    if address.bot != me.id or settings.telegram_owner_id not in (None, address.owner):
        raise RuntimeError("Бот или владелец не соответствует сохранённой привязке")
    return me, address


async def create_findings_topic(bot: Bot, store: Database, settings: Settings) -> int:
    """Мастер держит замок установки и уже сверил решение о создании темы."""
    me, address = await account(bot, store, settings)
    if not address:
        raise Unavailable("Сначала привяжите владельца Telegram.")
    enabled = me.has_topics_enabled and me.allows_users_to_create_topics
    if not enabled and not await bot.set_my_settings(
        has_topics_enabled=True, allows_users_to_create_topics=True
    ):
        raise Unavailable("Telegram не включил темы. Обычная личка по-прежнему доступна.")
    # При потере ответа тема могла появиться. Нужна ручная сверка до нового запроса.
    await store.execute("UPDATE telegram SET findings_topic=0")
    try:
        created = await bot.create_forum_topic(chat_id=address.owner, name="Находки")
    except (AiogramError, OSError):
        raise Unavailable(
            "Нет подтверждения создания «Находок». Проверьте темы в Telegram."
        ) from None
    if created.message_thread_id <= 0:
        raise Unavailable("Нет номера темы. Проверьте «Находки» в Telegram.")
    await store.execute("UPDATE telegram SET findings_topic=?", created.message_thread_id)
    return created.message_thread_id


async def command_menu(bot: Bot, owner: int) -> None:
    """Личное меню после проверки привязки. Сбой меню не должен лишать владельца связи."""
    try:
        await bot.set_my_commands(
            commands=[BotCommand(command=name, description=hint) for name, hint in COMMANDS],
            scope=BotCommandScopeChat(chat_id=owner),
            request_timeout=4,
        )
        await bot.set_chat_menu_button(
            chat_id=owner, menu_button=MenuButtonCommands(), request_timeout=4
        )
    except (AiogramError, OSError, UnicodeDecodeError):
        log.warning("Не удалось настроить меню Telegram. Повтор при следующем запуске.")


async def identify(
    bot: Bot, store: Database, settings: Settings, pair: bool
) -> tuple[Address, str]:
    me, address = await account(bot, store, settings)
    assert me.username
    if pair:
        print("Темы в личке включены." if me.has_topics_enabled else "Одна личка. Темы выключены.")
    if address:
        if pair:
            print("Владелец уже привязан.")
        await command_menu(bot, address.owner)
        return address, me.username
    if not pair:
        raise RuntimeError("Выполните ganesha pair для привязки владельца")
    code = secrets.token_urlsafe(24)
    print(f"Отправьте боту @{me.username} в личку в течение 5 минут\n/start {code}", flush=True)
    try:
        async with asyncio.timeout(300):
            address = await poll(bot, me.username, store, settings, code=code)
    except TimeoutError:
        raise RuntimeError("Время привязки истекло. Повторите ganesha pair.") from None
    await command_menu(bot, address.owner)
    print("Владелец привязан. Запустите ganesha serve.")
    return address, me.username

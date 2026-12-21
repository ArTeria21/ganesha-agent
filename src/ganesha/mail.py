"""Письмо собирается только после явного выбора из доставленного ответа."""

import asyncio
import base64
import json
import mimetypes
import re
import sqlite3
from email.errors import HeaderParseError
from email.headerregistry import Address
from email.message import EmailMessage
from email.policy import SMTP
from email.utils import getaddresses
from hashlib import sha256
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import google_auth as auth
from .artifacts import Artifact
from .consent import Display, verified
from .files import read_regular
from .google_actions import change, fingerprint, recorded, register
from .google_api import GMAIL, Data, Session, part, session
from .office import headers, message_text, reply_addresses
from .tools import Context, Rejected, Tool, ToolFailure, project_path
from .turns import arguments, decode

Line = Annotated[str, Field(min_length=1, max_length=998, pattern=r"^[^\x00-\x1f\x7f]+$")]


DRAFT = re.compile(r"(?i)\bчерновик(?: gmail)?[ \t]*(?:№|#|·?[ \t]*id[: \t]+)[ \t]*([\w-]+)")


class Letter(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    to: list[Line] = Field(min_length=1)
    cc: list[Line] = Field(default_factory=list)
    bcc: list[Line] = Field(default_factory=list)
    subject: Line
    body: str = Field(min_length=1)
    draft_id: str = ""
    thread_id: str = ""
    reply_to: str = ""
    attachments: list[str] = Field(default_factory=list)


def exact_body(text: str, requested: str, choice: int) -> tuple[str, str]:
    """Берём точные строки из истории, не реконструируем письмо из разметки."""
    lines = text.split("\n")
    wanted = [s.rstrip() for s in requested.rstrip("\n").split("\n")]
    matches = [
        i
        for i, line in enumerate(lines)
        if line.rstrip() == wanted[0] and [s.rstrip() for s in lines[i : i + len(wanted)]] == wanted
    ]
    if not requested.strip() or len(matches) != 1:
        raise Rejected("Текст не совпал с одной показанной версией. Проверь письмо целиком.")
    start = matches[0]
    end = start + len(wanted)
    if end < len(lines) and lines[end].strip():
        raise Rejected("Проверь конец письма и подпись. Отделяй пояснения пустой строкой.")
    # Сопоставляем номер и видимые реквизиты выбранного варианта, включая общие.
    markers = []
    for pattern in (
        r"(?i)^[\s#•*-]*(?:вариант|письмо)\s+№?\s*([1-9])\b",
        r"^[\s#•*-]*([1-9])[.)]\s",
    ):
        markers = [
            (n, int(m[1]))
            for n, line in enumerate(lines)
            if not start <= n < end and (m := re.match(pattern, line))
        ]
        if markers:
            break
    if not markers:
        # При сохранении тройки номера Gmail сами различают показанные письма.
        positions = [
            n for n, line in enumerate(lines) if not start <= n < end and DRAFT.search(line)
        ]
        markers = [(n, k) for k, n in enumerate(positions, 1)]
    before = [(n, v) for n, v in markers if n < start]
    if choice and (not before or before[-1][1] != choice):
        raise Rejected("Номер не совпадает с показанным вариантом.")
    head = lines[:start]
    if before:
        if len(markers) > 1 and not choice or len({v for _, v in before}) != len(before):
            raise Rejected("Не выбран однозначный номер варианта.")
        head = lines[: markers[0][0]] + lines[before[-1][0] : start]
    # Перевод после письма может иметь свою тему и нумерованные списки.
    if not any("@" in line for line in head):
        tail = lines[end:]
        if before and len(markers) > 1:
            tail = lines[max(end, markers[-1][0] + 1) :]
            tail = tail[
                next(
                    (
                        i
                        for i, line in enumerate(tail)
                        if re.search(r"(?i)общие реквизиты|для (?:обоих|всех)", line)
                    ),
                    len(tail),
                ) :
            ]
        head += tail
    return "\n".join(lines[start:end]), "\n".join(head)


def values(text: str, label: str) -> list[str]:
    return [
        s.strip(" *")
        for s in re.findall(r"(?im)^[ \t•*-]*(?:" + label + r")[ :：*\t]+([^\n]*)$", text)
    ]


def verify_addresses(text: str, label: str, expected: list[str]) -> None:
    shown = "\n".join(values(text, label))
    # Владелец может видеть «Team (team@example.org)», а не почтовый заголовок.
    names = re.findall(r"""[^\s,;()<>"@]+@[^\s,;()<>"@]+""", shown)
    if len(names) != shown.count("@") or sorted(map(str.casefold, names)) != sorted(
        map(str.casefold, expected)
    ):
        raise Rejected("Проверь отправителя, адресатов, копии и скрытые копии показанной версии.")


def shown_letter(item: Letter, sender: str, shown: Display, choice: int) -> tuple[Letter, bool]:
    body, rest = exact_body(shown.text, item.body, choice)
    recipients = item.to + item.cc + item.bcc
    if len(set(map(str.casefold, recipients))) != len(recipients):
        raise Rejected("Уточни повторяющийся адрес.")
    for name in [sender, *recipients]:
        try:
            address = Address(addr_spec=name)
            if (
                not address.domain
                or not address.username
                or address.addr_spec != name
                or not name.isascii()
            ):
                raise ValueError
        except (ValueError, HeaderParseError):
            raise Rejected("Нужны точные адреса без имён и управляющих символов.") from None
    verify_addresses(rest, "от|отправитель|адрес отправителя|from", [sender])
    verify_addresses(rest, "кому|получатель|to", item.to)
    verify_addresses(rest, "копия|копии|cc", item.cc)
    verify_addresses(rest, "скрытая копия|скрытые копии|bcc", item.bcc)
    subjects = values(rest, "тема|subject")
    if {s.removeprefix("«").removesuffix("»") for s in subjects} != {item.subject}:
        raise Rejected("Сверь точную тему показанного письма.")
    labels = values(rest, "вложения|вложение|attachments?")
    if shown.documents and not any(labels):
        raise Rejected(
            "Есть файлы. Покажи у выбранного письма названия вложений или явно укажи, что их нет."
        )
    files = [
        name.strip(" «»")
        for line in labels
        if line.casefold().rstrip(".") not in {"нет", "без вложений", "none", "—", "-"}
        for name in line.split(",")
    ]
    if sorted(files) != sorted(item.attachments):
        raise Rejected("Сверь названия вложений выбранного письма с показом.")
    ids = DRAFT.findall(rest)
    if ids != ([item.draft_id] if item.draft_id else []):
        raise Rejected("Покажи и сверь ID каждого существующего черновика Gmail.")
    fresh = bool(re.search(r"(?i)\b(?:новое (?:отдельное )?|отдельное )письмо\b", rest))
    if bool(item.thread_id) != bool(item.reply_to) or fresh and item.thread_id:
        raise Rejected(
            "Для ответа нужны и ID цепочки, и ID исходного письма. Для нового письма не передавай их."
        )
    return item.model_copy(update={"body": body}), fresh


def subject(value: str) -> str:
    return re.sub(r"(?i)^re:\s*", "", value).strip().casefold()


def evidence(db: sqlite3.Connection, shown: int, profile: str, item: Letter, fresh: bool) -> Data:
    valid: Data = {}
    threads = set()
    for origin, raw in db.execute(
        """SELECT i.id,c.result FROM inbox s JOIN inbox i ON
          (i.route,i.session,i.actor)=(s.route,s.session,s.actor)
          JOIN turns t ON t.job=i.id JOIN calls c ON t.id=c.turn
          WHERE s.id=? AND i.id<=s.id AND c.name='gmail' AND c.state='done'
          AND json_valid(c.result) AND json_extract(c.result,'$.profile')=? ORDER BY t.id DESC,c.ordinal DESC""",
        (shown, profile),
    ):
        ext = json.loads(raw)["external"]
        if "version" in ext:
            threads.add(ext["thread"])
        # Уточнение «сделай мягче» сохраняет связь с ранее открытой перепиской.
        opened = origin == shown and ("draft" in ext or "version" in ext)
        related = any(
            subject(m["headers"].get("subject", [""])[0]) == subject(item.subject)
            for m in ext.get("messages", [])
        )
        if (opened or related) and not (fresh or item.thread_id or item.draft_id):
            raise Rejected("Перед показом открывали переписку. Сверь ID или обозначь новое письмо.")
        if item.draft_id and ext.get("draft") == item.draft_id:
            valid.setdefault("draft", ext["message"])
            valid.setdefault("thread", ext["thread"])
        if item.thread_id and ext.get("thread") == item.thread_id and "version" in ext:
            valid.setdefault("version", ext["version"])
            if any(m["message"] == item.reply_to for m in ext["messages"]):
                valid["opened"] = True
    if (item.draft_id and not valid.get("draft")) or (item.thread_id and not valid.get("opened")):
        raise Rejected("До показа нужно открыть указанный черновик или цепочку в этом аккаунте.")
    if (
        item.draft_id
        and (valid["thread"] in threads or item.thread_id)
        and valid["thread"] != item.thread_id
    ):
        raise Rejected("Сверь цепочку, в которой находится черновик.")
    return valid


def attachment_paths(
    db: sqlite3.Connection, shown: int, documents: tuple[str, ...]
) -> dict[str, tuple[Artifact, str]]:
    found = {}
    for raw in documents:
        item = Artifact.model_validate_json(raw)
        row = db.execute(
            """SELECT t.*,c.ordinal FROM calls c JOIN turns t ON t.id=c.turn
                WHERE t.job=? AND c.name='attach_file' AND c.state='done' AND c.result=?
                ORDER BY c.turn DESC,c.ordinal DESC LIMIT 1""",
            (shown, raw),
        ).fetchone()
        path = arguments(decode(row).tool_calls[row["ordinal"]])["path"] if row else ""
        if item.name in found:
            raise Rejected("Покажи вложения с разными именами.")
        found[item.name] = (item, path)
    return found


def load_attachment(ctx: Context, file: Artifact, path: str) -> bytes:
    try:
        if path:
            actual = project_path(ctx.settings, path)
            if sha256(read_regular(actual, file.size)).hexdigest() != file.digest:
                raise ValueError
        return file.load(ctx.store.path.parent)
    except (OSError, ValueError, RuntimeError):
        raise Rejected("Версия вложения изменилась или недоступна. Покажи её снова.") from None


async def current(client: Session, item: Letter, prior: Data) -> dict[str, str]:
    if item.draft_id:
        draft = await client.get(GMAIL + "drafts/" + part(item.draft_id), format="full")
        if draft.get("id") != item.draft_id or draft["message"]["id"] != prior["draft"]:
            raise Rejected(
                "Внешний черновик изменился. Открой его, покажи разницу и запроси решение."
            )
        original_draft = draft["message"]["payload"]
        files: list[Data] = []
        message_text(original_draft, files)
        if any(f["name"] not in item.attachments for f in files):
            raise Rejected(
                "В черновике есть другие вложения. Покажи их перед заменой или отправкой."
            )
        info = headers(original_draft)
        if ("in-reply-to" in info or "references" in info) and not item.thread_id:
            raise Rejected("Уточни цепочку исходного ответа.")
    if not item.thread_id:
        return {}
    group = await client.get(GMAIL + "threads/" + part(item.thread_id), format="full")
    messages = group["messages"]
    if group["id"] != item.thread_id or [m["id"] for m in messages] != prior["version"]:
        raise Rejected("Цепочка изменилась. Проверь новые ответы и актуальность задачи.")
    message = next((m for m in messages if m["id"] == item.reply_to), None)
    if not message or message["threadId"] != item.thread_id:
        raise Rejected("Не найдено исходное сообщение.")
    info = headers(message["payload"])
    original = info.get("message-id", [])
    targets = reply_addresses(info)
    original_subject = info.get("subject", [""])[0]
    if (
        len(original) != 1
        or not re.fullmatch(r"<[^<>\s]+@[^<>\s]+>", original[0])
        or not targets
        or not set(map(str.casefold, targets)) <= set(map(str.casefold, item.to))
        or subject(original_subject) != subject(item.subject)
    ):
        raise Rejected(
            "Проверь Message-ID, тему и адрес ответа. Для другого адресата покажи новое письмо."
        )
    refs = re.findall(r"<[^<>\s]+@[^<>\s]+>", " ".join(info.get("references", [])))
    return {"In-Reply-To": original[0], "References": " ".join([*refs, original[0]])}


def build(
    ctx: Context,
    sender: str,
    item: Letter,
    ref: dict[str, str],
    marker: str,
    files: dict[str, tuple[Artifact, str]],
) -> Data:
    message = EmailMessage(policy=SMTP)
    message["From"] = sender
    for header, addresses in (("To", item.to), ("Cc", item.cc), ("Bcc", item.bcc)):
        if addresses:
            message[header] = ", ".join(addresses)
    message["Subject"] = item.subject
    message["Message-ID"] = f"<{marker}@ganesha.invalid>"
    for key, value in ref.items():
        message[key] = value
    message.set_content(item.body, charset="utf-8")
    for name in item.attachments:
        file, path = files[name]
        data = load_attachment(ctx, file, path)
        major, minor = (mimetypes.guess_type(name)[0] or "application/octet-stream").split("/", 1)
        message.add_attachment(data, maintype=major, subtype=minor, filename=file.name)
    result = {"raw": base64.urlsafe_b64encode(message.as_bytes()).decode()}
    if item.thread_id:
        result["threadId"] = item.thread_id
    return result


def same_letter(payload: Data, sender: str, item: Letter) -> bool:
    info = headers(payload)
    for name, expected in (("from", [sender]), ("to", item.to), ("cc", item.cc), ("bcc", item.bcc)):
        values = [addr.casefold() for _, addr in getaddresses(info.get(name, []))]
        if sorted(values) != sorted(addr.casefold() for addr in expected):
            return False
    files: list[Data] = []
    body = message_text(payload, files).replace("\r\n", "\n").removesuffix("\n")
    return (
        info.get("subject") == [item.subject]
        and body == item.body
        and [f["name"] for f in files] == item.attachments
    )


async def reconcile(client: Session, item: Letter, marker: str, draft: bool) -> Data:
    key = f"{marker}@ganesha.invalid"
    base = GMAIL + ("drafts" if draft else "messages")
    if item.draft_id and draft:
        ids = [item.draft_id]
    else:
        query = ("" if draft else "in:sent ") + "rfc822msgid:" + key
        rows = await client.get(base, q=query, maxResults=2)
        ids = [r["id"] for r in rows.get("drafts" if draft else "messages", [])]
    if len(ids) == 1:
        saved = await client.get(base + "/" + part(ids[0]), format="full")
        message = saved["message"] if draft else saved
        info = headers(message["payload"])
        if (
            saved["id"] == ids[0]
            and info.get("message-id") == [f"<{key}>"]
            and (draft or "SENT" in message["labelIds"])
            and same_letter(message["payload"], client.account.email, item)
            and (not item.thread_id or message.get("threadId") == item.thread_id)
        ):
            return saved
    raise RuntimeError("Невозможно подтвердить результат в Gmail")


async def submit(
    ctx: Context,
    client: Session,
    ticket: sqlite3.Row,
    item: Letter,
    prior: Data,
    files: dict[str, tuple[Artifact, str]],
    draft: bool,
) -> Data:
    if ticket["state"] == "done":
        return dict(json.loads(ticket["receipt"]))
    if ticket["state"] == "rejected":
        raise Rejected("Gmail уже отклонил изменение. Покажи актуальную редакцию.")
    marker = ticket["marker"]
    saved = None
    if ticket["state"] == "ready":
        ref = await current(client, item, prior)
        raw = await asyncio.to_thread(build, ctx, client.account.email, item, ref, marker, files)
        if draft:
            url = GMAIL + "drafts" + ("/" + part(item.draft_id) if item.draft_id else "")
            saved = await change(
                client, ticket, "PUT" if item.draft_id else "POST", url, {"message": raw}
            )
        elif item.draft_id:
            saved = await change(
                client, ticket, "POST", GMAIL + "drafts/send", {"id": item.draft_id, "message": raw}
            )
        else:
            saved = await change(client, ticket, "POST", GMAIL + "messages/send", raw)
    if not saved or not saved.get("id") or draft and item.draft_id and saved["id"] != item.draft_id:
        try:
            saved = await reconcile(client, item, marker, draft)
        except ToolFailure:
            raise RuntimeError("Нужна сверка Gmail") from None
    data = {"draft" if draft else "accepted": saved["id"]}
    if draft:
        data["message"] = saved["message"]["id"]
    await recorded(client, ticket, data)
    return data


class ApplyMail(Tool):
    """После отдельного согласия. account — показанный email отправителя. Одна партия, одно письмо на элемент. body целиком дословно с подписью, без заголовков и перевода. Для ответа thread_id и reply_to (ID исходного сообщения Gmail), для существующего черновика draft_id. В attachments имена показанных файлов."""

    name = "apply_mail"
    serialize = False
    action: Literal["send", "draft"]
    account: Line
    letters: list[Letter] = Field(min_length=1, max_length=9)

    async def execute(self, ctx: Context) -> str:
        row, seen = await ctx.store.run(lambda db: verified(db, ctx.job))
        if (
            ctx.message.actor != "owner"
            or row["kind"] != self.action
            or row["amount"] != len(self.letters)
        ):
            raise Rejected("Нет решения на это действие и состав писем.")
        draft = self.action == "draft"
        checked = [
            shown_letter(item, self.account, seen, row["choice"] if len(self.letters) == 1 else n)
            for n, item in enumerate(self.letters, 1)
        ]
        items = [item for item, _ in checked]
        files = await ctx.store.run(lambda db: attachment_paths(db, row["shown"], seen.documents))
        selected = [name for item in items for name in item.attachments]
        if not set(selected).issubset(files) or any(
            len(set(m.attachments)) != len(m.attachments) for m in items
        ):
            raise Rejected("Список вложений не совпал с показанным.")
        existing = [m.draft_id for m in items if m.draft_id]
        if len(set(existing)) != len(existing):
            raise Rejected("Один черновик выбран дважды.")
        done = []
        async with session(
            ctx.settings,
            ctx.store,
            self.account,
            {auth.GMAIL, auth.COMPOSE if draft or existing else auth.SEND},
        ) as client:
            if client.account.email.casefold() != self.account.casefold():
                raise Rejected("Проверь адрес отправителя.")
            prior = await ctx.store.run(
                lambda db: [
                    evidence(db, row["shown"], client.profile, x, fresh) for x, fresh in checked
                ]
            )
            keys = [
                fingerprint(
                    (
                        client.account.sub,
                        self.action,
                        m.draft_id if draft else "",
                        [sorted(map(str.casefold, v)) for v in (m.to, m.cc, m.bcc)],
                        m.subject,
                        [line.rstrip() for line in m.body.splitlines()],
                        sorted(files[name][0].digest for name in m.attachments),
                    )
                )
                for m in items
            ]
            tickets = await ctx.store.run(
                lambda db: register(db, ctx, self.action, keys, client.account.access_since)
            )
            # Не начинаем заведомо негодную партию. Перед каждой записью версия сверяется снова.
            if len(items) > 1 and all(t["state"] == "ready" for t in tickets):
                for item, proof in zip(items[1:], prior[1:], strict=True):
                    await current(client, item, proof)
                for name in selected:
                    await asyncio.to_thread(load_attachment, ctx, *files[name])
            for ticket, item, ref in zip(tickets, items, prior, strict=True):
                try:
                    done.append(await submit(ctx, client, ticket, item, ref, files, draft))
                except ToolFailure as error:
                    raise Rejected(f"Подтверждённые операции {json.dumps(done)}. {error}") from None
        return json.dumps(done, ensure_ascii=False)

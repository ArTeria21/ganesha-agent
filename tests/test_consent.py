"""Решение владельца на уровне Telegram → Engine → HTTP → журнал → восстановление."""

import base64
import json
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import SMTP
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from aiogram.types import InlineKeyboardMarkup
from pydantic_ai.messages import ModelResponse, ToolCallPart
from test_engine import Script, final
from test_office import EMAIL, example, mock_google, profile
from test_progress import click
from test_telegram import ADDRESS, BOT, Wire, bind, message, packet, update

from ganesha import google_auth as auth
from ganesha import office
from ganesha.artifacts import AttachFile
from ganesha.config import Settings
from ganesha.consent import Choice, explicit
from ganesha.db import Database
from ganesha.delivery import deliver
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.google_api import GMAIL
from ganesha.tools import Tool
from ganesha.work import recover

TOPIC = 17
ROUTE = ADDRESS.route(TOPIC)
RECIPIENT = "team@example.com"
HEAD = f"От: {EMAIL}\nКому: {RECIPIENT}\nТема: Besuch\nБез копий и вложений."
ONE = "Sehr geehrte Frau Reich,\n\nnur am Freitag nach 15 Uhr.\n\nMit freundlichen Grüßen\nAlex"
TWO = "Liebe Frau Reich,\n\nam Freitag nach 15 Uhr. Passt das?\n\nViele Grüße  \nAlex"
QUESTION = "Отправить письмо?"
SINGLE = HEAD + "\n\n" + TWO + "\n\n" + QUESTION
MULTI = f"{HEAD}\n\n**1. Официальный**\n\n{ONE}\n\n**2. Мягче**\n\n{TWO}\n\nПеревод для тебя. Только после 15."


def calls(*items: tuple[str, dict[str, Any]]) -> ModelResponse:
    return ModelResponse(
        [ToolCallPart(k, v, uuid4().hex) for k, v in items],
        finish_reason="tool_call",
    )


def mail(*letters: dict[str, Any], action: str = "send") -> ModelResponse:
    return calls(("apply_mail", {"action": action, "account": EMAIL, "letters": list(letters)}))


def letter(**kw: Any) -> dict[str, Any]:
    return {"to": [RECIPIENT], "subject": "Besuch", "body": TWO.replace("  \n", "\n"), **kw}


def engine(settings: Settings, store: Database, script: Script) -> Engine:
    tools: tuple[type[Tool], ...] = (*office.owner_tools(), AttachFile)
    return Engine(settings, store, script.direct, tools)


def raw_mail(value: dict[str, Any]) -> EmailMessage:
    return BytesParser(policy=SMTP).parsebytes(base64.urlsafe_b64decode(value["raw"]))


class ProcessCrash(BaseException):
    pass


class Inbox:
    def __init__(self) -> None:
        self.sent: list[EmailMessage] = []
        self.drafts = {str(i): example(f"Текст {i}", f"old-{i}") for i in range(1, 4)}
        for draft in self.drafts.values():
            draft["payload"]["parts"].pop()
        self.saves: list[str] = []
        self.thread = [example()]
        self.cut = 0
        self.timeout = False
        self.traced: list[str] = []
        self.reconcile = True

    def __call__(self, req: httpx2.Request) -> httpx2.Response:
        url = str(req.url).split("?")[0]
        assert url.startswith(GMAIL) and req.headers["authorization"] == "Bearer private-access"
        path = url.removeprefix(GMAIL)
        self.traced.append(req.method + " " + path)
        if req.method == "GET":
            if path == "threads/th1":
                return httpx2.Response(200, json={"id": "th1", "messages": self.thread})
            if path == "messages":
                assert req.url.params["q"].startswith("in:sent rfc822msgid:")
                return httpx2.Response(
                    200, json={"messages": [{"id": "sent"}] if self.reconcile else []}
                )
            if path == "messages/sent":
                saved = example(self.sent[-1].get_content())
                saved.update(id="sent", labelIds=["SENT"])
                saved["payload"]["parts"].pop()
                saved["payload"]["headers"] = [
                    {"name": k, "value": str(v)} for k, v in self.sent[-1].items()
                ]
                return httpx2.Response(200, json=saved)
            assert path.startswith("drafts/")
            name = path.split("/")[-1]
            return httpx2.Response(200, json={"id": name, "message": self.drafts[name]})
        data = json.loads(req.content)
        if path in ("messages/send", "drafts/send"):
            assert req.method == "POST"
            if path == "drafts/send":
                assert data["id"] in self.drafts
                data = data["message"]
            body = raw_mail(data)
            self.sent.append(body)
            if body.get("In-Reply-To"):
                assert data["threadId"] == "th1"
            if self.timeout:
                raise httpx2.ReadTimeout("fake")
            return httpx2.Response(200, json={"id": "sent", "threadId": "th1"})
        assert (req.method == "PUT" and path.startswith("drafts/")) or (
            req.method == "POST" and path == "drafts"
        )
        item = raw_mail(data["message"])
        name = "new" if path == "drafts" else path.split("/")[-1]
        stored = example(item.get_body().get_content(), "updated-" + name)  # type: ignore[union-attr]
        stored["payload"]["parts"].pop()
        stored["payload"]["headers"] = [{"name": k, "value": str(v)} for k, v in item.items()]
        self.drafts[name] = stored
        self.saves.append(name)
        if self.cut == len(self.saves):
            raise ProcessCrash
        return httpx2.Response(200, json={"id": name, "message": {"id": stored["id"]}})


@pytest.fixture
def inbox(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Inbox:
    profile(settings, scope=auth.READ | {auth.COMPOSE})
    box = Inbox()
    mock_google(monkeypatch, box)
    return box


async def show(app: Engine, wire: Wire) -> None:
    await bind(app.store, update(2, "Предложи ответ", TOPIC))
    await app.run(1)
    assert (await app.store.rows("SELECT status FROM inbox WHERE id=1"))[0][0] == "done"
    wire.ident = 20
    await deliver(wire.bot, app.store, ADDRESS, ROUTE)


def test_positive_decisions() -> None:
    assert explicit("Всё устраивает, отправляй!") == Choice("send")
    assert explicit("Отправляй второй") == Choice("send", 2)
    assert explicit("Сохрани этот вариант в черновики Gmail") == Choice("draft")
    assert explicit("сохрани все три") == Choice("draft", 0, 3)
    assert explicit("Отправь вариант 2") == Choice("send", 2)
    assert explicit("Отправь второе письмо") == Choice("send", 2)
    assert explicit("Отмени встречу") == Choice("delete")
    assert explicit("Да, переноси") == Choice("move")


@pytest.mark.parametrize(
    "response",
    [
        "Второй лучше",
        "ок",
        "ответь",
        "отправь, но измени дату",
        "напиши черновик",
        "«Отправляй»",
        "да",
        "сохрани в черновик после правки",
        "лучше на 20",
        "Отмени",
        "Измени",
        "Отправить письмо?",
    ],
)
async def test_no_consent(settings: Settings, store: Database, inbox: Inbox, response: str) -> None:
    script = Script(final(MULTI), mail(letter()), final("Не отправил"))
    app = engine(settings, store, script)
    await show(app, Wire())
    assert not await store.rows("SELECT * FROM calls")
    assert not ({"apply_mail", "apply_event"} & set(script.schemas))
    await packet(store, update(3, response, TOPIC))
    await app.run(2)
    assert not await store.rows("SELECT * FROM decisions") and not inbox.traced
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "denied"


@pytest.mark.parametrize(
    "fault",
    ["none", "first", "address", "body", "subject", "draft", "duplicate", "timeout", "unknown"],
)
async def test_exact_choice(settings: Settings, store: Database, inbox: Inbox, fault: str) -> None:
    cases: dict[str, dict[str, Any]] = {
        "first": {"body": ONE},
        "address": {"to": ["am@example.com"]},
        "body": {"body": TWO.replace("15", "12")},
        "subject": {"subject": "Andere"},
    }
    changes = cases.get(fault, {})
    inbox.timeout = fault in ("timeout", "unknown")
    inbox.reconcile = fault != "unknown"
    extra = [mail(letter())] if fault == "duplicate" else []
    script = Script(
        final(MULTI),
        final("Рад, что тебе понравился второй."),
        mail(letter(**changes), action="draft" if fault == "draft" else "send"),
        *extra,
        final(),
    )
    app = engine(settings, store, script)
    wire = Wire()
    await show(app, wire)
    await packet(store, update(3, "Второй лучше", TOPIC))
    await app.run(2)
    assert not inbox.traced
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(4, "Отправляй второй", TOPIC))
    await app.run(3)
    assert "apply_mail" in script.schemas and "apply_event" not in script.schemas
    if changes or fault == "draft":
        assert not inbox.traced
        return
    assert len(inbox.sent) == 1 and not inbox.saves
    message = inbox.sent[0]
    assert (
        message["To"] == RECIPIENT and message["From"] == EMAIL and message["Subject"] == "Besuch"
    )
    assert message.get_content().replace("\r\n", "\n").removesuffix("\n") == TWO
    assert message["Bcc"] is None
    status = (await store.rows("SELECT status FROM inbox WHERE id=3"))[0][0]
    assert status == ("uncertain" if fault == "unknown" else "done")
    if fault == "none":
        preview = await store.run(lambda db: forget(db, store.path, "event:1", None))
        assert "event:3" in preview
        await store.run(lambda db: forget(db, store.path, "event:1", preview.split()[-1]))
        assert not (await store.rows("SELECT receipt FROM actions"))[0][0]


@pytest.mark.parametrize(
    "what",
    [
        "send",
        "new",
        "stop",
        "expired",
        "other",
        "wrong",
        "later",
        "voice",
        "quote",
        "early",
        "file",
    ],
)
async def test_button_and_invalidation(
    settings: Settings, store: Database, inbox: Inbox, what: str
) -> None:
    app = engine(settings, store, Script(final(SINGLE), mail(letter()), final()))
    wire = Wire()
    if what == "early":
        await bind(store, update(2, "Напиши письмо", TOPIC))
        await app.run(1)
        await packet(store, update(3, "отправляй", TOPIC))
        await deliver(wire.bot, store, ADDRESS, ROUTE)
        await app.run(2)
        assert not inbox.sent
        return
    await show(app, wire)
    sent = wire.sent.get_nowait()
    assert isinstance(sent.reply_markup, InlineKeyboardMarkup)
    data = sent.reply_markup.inline_keyboard[0][0].callback_data
    assert data == "confirm:1:send"
    if what in ("new", "stop"):
        await packet(store, update(3, "/" + what, TOPIC))
    if what == "expired":
        await store.execute("UPDATE outbox SET delivered=delivered-86401")
    if what == "later":
        await packet(store, update(3, "Поменяй адресата", TOPIC))
    if what == "voice":
        await packet(
            store,
            update(3, "", TOPIC, voice={"file_id": "x", "file_unique_id": "y", "duration": 5}),
        )
        await store.run(recover)
    if what == "quote":
        await packet(
            store,
            update(
                4, "Отправляй", TOPIC, entities=[{"type": "blockquote", "offset": 0, "length": 9}]
            ),
        )
        await app.run(2)
    elif what == "file":
        await packet(
            store,
            update(
                4,
                "",
                TOPIC,
                caption="Отправляй",
                document={"file_id": "x", "file_unique_id": "y", "file_name": "abc"},
            ),
        )
    else:
        origin = message(
            444 if what == "wrong" else wire.ident,
            "x",
            18 if what == "other" else TOPIC,
            **{"from": BOT},
        )
        await packet(
            store, click(4, data=data, message=origin), click(5, data=data, message=origin)
        )
    if what == "send":
        await app.run(2)
        assert len(inbox.sent) == 1
        assert len(await store.rows("SELECT * FROM decisions")) == 1
    else:
        assert not inbox.traced and not await store.rows("SELECT * FROM decisions")


@pytest.mark.parametrize(
    "fault", ["reply", "new_mail", "changed_draft", "new_draft", "saved", "wrong_recipient"]
)
async def test_mail_version(settings: Settings, store: Database, inbox: Inbox, fault: str) -> None:
    draft = fault in ("changed_draft", "saved", "new_draft")
    item = (
        letter(draft_id="1" if fault != "new_draft" else "")
        if draft
        else letter(thread_id="th1", reply_to="mid")
    )
    script = Script(
        calls(
            (
                "gmail",
                {"operation": "draft", "id": "1"}
                if draft
                else {"operation": "thread", "id": "th1"},
            )
        ),
        final(
            ("Новое письмо\n" if fault == "new_draft" else "Черновик №1\n" if draft else "")
            + SINGLE
        ),
        mail(item, action="draft" if fault in ("changed_draft", "new_draft") else "send"),
        final(),
    )
    app = engine(settings, store, script)
    await show(app, Wire())
    if fault == "new_mail":
        inbox.thread.append(example(key="additional"))
    if fault == "wrong_recipient":
        inbox.thread[0]["payload"]["headers"][1]["value"] = "third@example.com"
    if fault == "changed_draft":
        inbox.drafts["1"]["id"] = "other"
    await packet(
        store,
        update(
            3,
            "Сохрани в черновики" if fault in ("changed_draft", "new_draft") else "отправляй",
            TOPIC,
        ),
    )
    await app.run(2)
    if fault == "reply":
        assert inbox.sent[0]["In-Reply-To"] == "<original@example.com>"
        assert inbox.sent[0]["References"] == "<original@example.com>"
    elif fault == "saved":
        assert "POST drafts/send" in inbox.traced and len(inbox.sent) == 1
    elif fault == "new_draft":
        assert inbox.saves == ["new"] and not inbox.sent
    else:
        assert not inbox.sent and not inbox.saves


@pytest.mark.parametrize(
    "heading", ["Письмо {n} · Черновик №{n}", "### Черновик № {n}", "### {n}. Черновик №{n}"]
)
async def test_three_drafts_after_restart(settings: Settings, inbox: Inbox, heading: str) -> None:
    letters = [
        letter(draft_id=str(i), body=f"Hallo {i}!\n\nViele Grüße\nAlex") for i in range(1, 4)
    ]
    shown = "\n\n".join(
        [HEAD] + [heading.format(n=item["draft_id"]) + "\n" + item["body"] for item in letters]
    )
    script = Script(
        calls(*[("gmail", {"operation": "draft", "id": str(n)}) for n in range(1, 4)]),
        final(shown),
        mail(*letters, action="draft"),
        final(),
    )
    async with Database(settings.database, create=True) as db:
        app = engine(settings, db, script)
        await show(app, Wire())
        assert not inbox.saves
        inbox.cut = 2
        await packet(db, update(3, "Сохрани все три", TOPIC))
        with pytest.raises(BaseExceptionGroup) as crashed:
            await app.run(2)
        assert isinstance(crashed.value.exceptions[0], ProcessCrash)
        assert inbox.saves == ["1", "2"]
        assert [r[0] for r in await db.rows("SELECT state FROM actions ORDER BY position")] == [
            "done",
            "started",
            "ready",
        ]
    async with Database(settings.database) as db:
        await db.run(recover)
        await engine(settings, db, script).run(2)
        assert inbox.saves == ["1", "2", "3"] and not inbox.sent
        assert [r[0] for r in await db.rows("SELECT state FROM actions ORDER BY position")] == [
            "done"
        ] * 3
        assert (await db.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == "done"


@pytest.mark.parametrize("fault", ["omitted", "changed", "undelivered", "early", "unclear", "none"])
async def test_exact_attachment(
    settings: Settings, store: Database, inbox: Inbox, fault: str
) -> None:
    from test_delivery import Documents

    path = settings.workspace / "plan.txt"
    path.write_text("Version one")
    plan = letter(attachments=[] if fault in ("omitted", "unclear") else [path.name])
    answer = SINGLE.replace(
        "Без копий и вложений.", "" if fault == "unclear" else "Вложения: plan.txt"
    )
    app = engine(
        settings,
        store,
        Script(calls(("attach_file", {"path": path.name})), final(answer), mail(plan), final()),
    )
    wire = Documents()
    await show(app, wire)
    if fault == "early":
        wire.ident = 30  # Подтверждение №30 пришло до файла №31, но polling запоздал.
    if fault != "undelivered":
        await deliver(wire.bot, store, ADDRESS, ROUTE)
        assert len(wire.documents) == 1
    if fault == "changed":
        path.write_text("Version two")
    await packet(store, update(3, "Отправляй", TOPIC))
    await app.run(2)
    if fault == "none":
        (file,) = inbox.sent[0].iter_attachments()
        assert file.get_filename() == path.name and file.get_payload(decode=True) == b"Version one"
    else:
        assert not inbox.sent


@pytest.mark.parametrize(
    "change",
    [
        "no_choice",
        "different_recipient",
        "role",
        "extra",
        "partial",
        "address_in_explanation",
        "missing_thread",
    ],
)
async def test_guard_presentation(
    settings: Settings, store: Database, inbox: Inbox, change: str
) -> None:
    version = MULTI
    target = letter()
    actions = []
    if change == "missing_thread":
        actions.append(calls(("gmail", {"operation": "thread", "id": "th1"})))
    if change == "different_recipient":
        version = (
            MULTI.replace(HEAD, "")
            .replace(ONE, HEAD + "\n\n" + ONE)
            .replace(TWO, HEAD.replace(RECIPIENT, "other@example.com") + "\n\n" + TWO)
        )
    if change == "role":
        target["to"] = [EMAIL]
        target["bcc"] = [RECIPIENT]
    if change == "extra":
        version = "Скрытая копия: нет\n" + MULTI + "\nСправка: extra@example.com"
        target["bcc"] = ["extra@example.com"]
    if change == "address_in_explanation":
        version += "\nМожно также написать заметку help@example.net"
        target["to"] = ["help@example.net"]
    if change == "partial":
        target["body"] = TWO.split("  \nAlex")[0]
    app = engine(settings, store, Script(*actions, final(version), mail(target), final()))
    await show(app, Wire())
    await packet(
        store, update(3, "Отправляй" if change == "no_choice" else "Отправляй второй", TOPIC)
    )
    await app.run(2)
    assert not inbox.sent


async def test_newest_version_only(settings: Settings, store: Database, inbox: Inbox) -> None:
    app = engine(
        settings,
        store,
        Script(
            final(SINGLE.replace(TWO, ONE)),
            final(SINGLE),
            mail(letter(body=ONE)),
            mail(letter()),
            final(),
        ),
    )
    wire = Wire()
    await show(app, wire)
    await packet(store, update(3, "Чуть мягче, добавь вопрос", TOPIC))
    await app.run(2)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert not inbox.traced
    await packet(store, click(4, data="confirm:1:send"), update(5, "Отправляй!", TOPIC))
    assert [(r["shown"]) for r in await store.rows("SELECT * FROM decisions")] == [2]
    selected = (await store.rows("SELECT job FROM decisions"))[0][0]
    await app.run(selected)
    assert len(inbox.sent) == 1 and "Liebe" in inbox.sent[0].get_content()


@pytest.mark.parametrize("include", [False, True])
async def test_files_belong_to_one_variant(
    settings: Settings, store: Database, inbox: Inbox, include: bool
) -> None:
    from test_delivery import Documents

    path = settings.workspace / "plan.txt"
    path.write_text("Version one")
    head = HEAD.replace("Без копий и вложений.", "Вложения: plan.txt")
    second = HEAD.replace(RECIPIENT, "other@example.net").replace(
        "Без копий и вложений.", "Вложения: нет"
    )
    options = f"Вариант 1\n{head}\n\n{ONE}\n\nВариант 2\n{second}\n\n{TWO}"
    script = Script(
        calls(("attach_file", {"path": path.name})),
        final(options),
        mail(letter(to=["other@example.net"], attachments=[path.name] if include else [])),
        final(),
    )
    app = engine(settings, store, script)
    wire = Documents()
    await show(app, wire)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(3, "Отправляй второй", TOPIC))
    await app.run(2)
    assert len(inbox.sent) == int(not include)
    assert not any(list(item.iter_attachments()) for item in inbox.sent)


@pytest.mark.parametrize(
    "case",
    ["missing_id", "swapped", "attachment", "reply", "missing_thread", "omitted_file", "number"],
)
async def test_draft_binding(settings: Settings, store: Database, inbox: Inbox, case: str) -> None:
    first = letter(draft_id="1")
    version = "Черновик №1\n" + SINGLE
    reads = [("gmail", {"operation": "draft", "id": str(n)}) for n in (1, 2)]
    if case == "swapped":
        first["draft_id"] = "2"
    if case == "missing_id":
        first["draft_id"] = ""
    if case == "attachment":
        inbox.drafts["1"] = example("Текст 1", "old-1")
    if case == "reply":
        inbox.drafts["1"]["payload"]["headers"].append(
            {"name": "In-Reply-To", "value": "<original@example.com>"}
        )
    if case == "missing_thread":
        reads.append(("gmail", {"operation": "thread", "id": "th1"}))
    if case in ("omitted_file", "number"):
        first = letter()
        version = (
            "Вариант 1\n" + SINGLE
            if case == "number"
            else SINGLE.replace("Без копий и вложений.", "Вложения: plan.pdf")
        )
        reads = []
    script = Script(*([calls(*reads)] if reads else []), final(version), mail(first), final())
    app = engine(settings, store, script)
    await show(app, Wire())
    inbox.thread.append(example(key="additional"))
    await packet(store, update(3, "Отправляй второй" if case == "number" else "Отправляй", TOPIC))
    await app.run(2)
    assert not inbox.sent and not inbox.saves


@pytest.mark.parametrize("fault", ["missing", "other", "stale"])
async def test_check_whole_batch(
    settings: Settings, store: Database, inbox: Inbox, fault: str
) -> None:
    items = [letter(draft_id=str(i), body=f"Hallo {i}!\n\nViele Grüße\nAlex") for i in range(1, 4)]
    version = "\n\n".join(
        [HEAD]
        + [
            f"Письмо {item['draft_id']} · Черновик №{item['draft_id']}\n{item['body']}"
            for item in items
        ]
    )
    if fault == "missing":
        items[1].pop("draft_id")
    if fault == "other":
        items[1]["draft_id"], items[2]["draft_id"] = "3", "2"
    script = Script(
        calls(*[("gmail", {"operation": "draft", "id": str(n)}) for n in range(1, 4)]),
        final(version),
        mail(*items, action="draft"),
        final(),
    )
    app = engine(settings, store, script)
    await show(app, Wire())
    if fault == "stale":
        inbox.drafts["3"]["id"] = "other"
    await packet(store, update(3, "Сохрани все три", TOPIC))
    await app.run(2)
    assert not inbox.saves and not inbox.sent


@pytest.mark.parametrize(
    "variant",
    ["subject", "translation", "new", "from", "to", "tail", "draft", "bilingual", "ordered"],
)
async def test_ordinary_choice(
    settings: Settings, store: Database, inbox: Inbox, variant: str
) -> None:
    views = {
        "draft": "Вот черновик:\n" + SINGLE,
        "bilingual": MULTI + "\nПеревод\n1. Строго\n2. Мягкое",
        "ordered": f"{HEAD}\nВариант 1\n\n{ONE}\n\nВариант 2\n\n{TWO}\n\nПеревод\nВариант 1\nСтрого\nВариант 2\nМягче",
        "subject": SINGLE + "\nПеревод:\nТема: Визит\nВ пятницу после 15",
        "translation": SINGLE + "\nПеревод\n1. Один\n2. Два",
        "new": "Новое отдельное письмо, вне цепочки\n"
        + SINGLE.replace(RECIPIENT, "another@example.net"),
        "from": SINGLE.replace("От:", "Адрес отправителя:"),
        "to": SINGLE.replace(RECIPIENT, f"Team ({RECIPIENT})"),
        "tail": f"Вариант 1\n\n{ONE}\n\nВариант 2\n\n{TWO}\n\nОбщие реквизиты\n{HEAD}",
    }
    target = letter()
    extra = []
    if variant == "new":
        target["to"] = ["another@example.net"]
        extra = [calls(("gmail", {"operation": "thread", "id": "th1"}))]
    app = engine(settings, store, Script(*extra, final(views[variant]), mail(target), final()))
    await show(app, Wire())
    await packet(
        store,
        update(
            3,
            "Отправляй второй" if variant in ("tail", "bilingual", "ordered") else "Отправляй",
            TOPIC,
        ),
    )
    await app.run(2)
    assert len(inbox.sent) == 1 and inbox.sent[0]["To"] == target["to"][0]
    assert not inbox.sent[0]["In-Reply-To"]


async def test_unresolved_mail_after_redisplay(
    settings: Settings, store: Database, inbox: Inbox
) -> None:
    inbox.timeout = True
    inbox.reconcile = False
    wire = Wire()
    app = engine(
        settings,
        store,
        Script(final(SINGLE), mail(letter()), final(SINGLE), mail(letter(body=TWO)), final()),
    )
    await show(app, wire)
    await packet(store, update(3, "Отправляй", TOPIC))
    await app.run(2)
    assert (await store.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == "uncertain"
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await store.run(recover)
    await packet(store, update(4, "Покажи ещё раз", TOPIC))
    await app.run(3)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(5, "Отправь письмо", TOPIC))
    await app.run(4)
    assert len(inbox.sent) == 1
    assert len(await store.rows("SELECT * FROM actions")) == 1


@pytest.mark.parametrize("upgrade", [False, True])
async def test_mail_permissions_at_display(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, upgrade: bool
) -> None:
    profile(settings, scope=auth.READ if upgrade else auth.READ | {auth.SEND})
    box = Inbox()
    mock_google(monkeypatch, box)
    script = Script(
        calls(("gmail", {"operation": "draft", "id": "1"})),
        final("Черновик №1\n" + SINGLE),
        mail(letter(draft_id="1")),
        final(),
    )
    app = engine(settings, store, script)
    await show(app, Wire())
    await packet(store, update(3, "Отправляй", TOPIC))
    if upgrade:
        profile(settings, scope=auth.READ | {auth.COMPOSE})
    await app.run(2)
    assert not box.sent and not await store.rows("SELECT * FROM actions")


@pytest.mark.parametrize("new", [False, True])
async def test_thread_survives_rewording(
    settings: Settings, store: Database, inbox: Inbox, new: bool
) -> None:
    wire = Wire()
    second = ("Новое письмо\n" if new else "Ответ в цепочке\n") + SINGLE
    script = Script(
        calls(("gmail", {"operation": "thread", "id": "th1"})),
        final(SINGLE.replace(TWO, ONE)),
        final(second),
        mail(letter()),
        final(),
    )
    app = engine(settings, store, script)
    await show(app, wire)
    await packet(store, update(3, "Сделай мягче", TOPIC))
    await app.run(2)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    inbox.thread.append(example(key="additional"))
    await packet(store, update(4, "Отправляй", TOPIC))
    await app.run(3)
    assert len(inbox.sent) == int(new)

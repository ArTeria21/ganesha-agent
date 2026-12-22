"""От показа сводки в Telegram до проверки сохранённой записи."""

import asyncio
import json
from typing import Any

import httpx2
import pytest
from aiogram.types import InlineKeyboardMarkup
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from test_consent import ROUTE, TOPIC, calls, engine, show
from test_engine import Script, final
from test_office import EMAIL, mock_google, profile
from test_progress import click
from test_telegram import ADDRESS, BOT, Wire, message, packet, update

from ganesha import google_auth as auth
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver
from ganesha.google_api import CALENDAR, Data
from ganesha.office import event
from ganesha.work import recover

ZONE = "Europe/Vienna"
WHEN = "2027-02-14T"
GUEST = "anna@example.org"
SELF = {"email": EMAIL, "self": True, "responseStatus": "needsAction"}


def hour(start: str) -> str:
    return WHEN + start + ":00+01:00"


def request(operation: str) -> Data:
    plan: Data = {"operation": operation, "zone": ZONE}
    if operation == "create":
        return plan | {
            "summary": "Встреча",
            "start": hour("10:05"),
            "end": hour("10:35"),
            "guests": [GUEST],
            "send_updates": "all",
        }
    plan["id"] = "run12"
    if operation == "move":
        plan.update(start=hour("19:00"), end=hour("20:00"))
    if operation == "edit":
        plan.update(summary="Пробежка", location="Парк", guests=[GUEST], send_updates="all")
    return plan


class Agenda:
    def __init__(self) -> None:
        self.user: Data = {
            "id": EMAIL,
            "primary": True,
            "accessRole": "owner",
            "timeZone": ZONE,
            "summary": "Личный",
        }
        self.value: Data = {
            "id": "run12",
            "etag": '"v1"',
            "status": "confirmed",
            "summary": "Тренировка",
            "start": {"dateTime": hour("18:00"), "timeZone": ZONE},
            "end": {"dateTime": hour("19:00"), "timeZone": ZONE},
        }
        self.extra: list[Data] = []
        self.failure = ""
        self.updates: list[tuple[str, Data, str]] = []
        self.reads = 0

    def __call__(self, req: httpx2.Request) -> httpx2.Response:
        url = str(req.url).split("?")[0]
        assert url.startswith(CALENDAR) and req.headers["authorization"] == "Bearer private-access"
        if url.endswith("/calendarList/primary"):
            assert req.method == "GET"
            return httpx2.Response(200, json=self.user)
        if req.method == "GET":
            if url.endswith("/events"):
                assert req.url.params["timeZone"] == ZONE
                return httpx2.Response(200, json={"items": self.extra})
            self.reads += 1
            if not self.value or not url.endswith("/events/" + self.value["id"]):
                return httpx2.Response(404)
            return httpx2.Response(200, json=self.value)
        data = json.loads(req.content) if req.content else {}
        self.updates.append((req.method, data, req.url.params["sendUpdates"]))
        if req.method == "POST":
            assert "if-match" not in req.headers and url.endswith("/events")
            self.value = {}
        else:
            assert req.headers["if-match"] == self.value["etag"] and url.endswith("/events/run12")
            if self.failure == "412":
                self.value.update(etag='"v2"', summary="Другая встреча")
                return httpx2.Response(412)
            if req.method == "DELETE":
                assert not req.content
                self.value = {}
                return httpx2.Response(204)
            assert req.method == "PATCH"
        if self.failure == "lost":
            raise httpx2.ReadTimeout("fake")
        self.value.update(data, etag='"v3"', htmlLink="https://calendar.example/checked")
        if self.failure == "different":
            self.value["start"]["dateTime"] = hour("21:00")
        if self.failure == "timeout":
            raise httpx2.ReadTimeout("fake")
        return httpx2.Response(200, json=self.value)


@pytest.fixture
def agenda(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Agenda:
    profile(settings, scope=auth.READ | {auth.EDIT})
    service = Agenda()
    mock_google(monkeypatch, service)
    return service


class CalendarScript(Script):
    def __init__(self, plan: dict[str, Any], *, change: bool = False):
        super().__init__(calls(("preview_event", plan)), calls(("apply_event", {})), final())
        self.change = change

    async def ask(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1], ModelRequest):
            for part in messages[-1].parts:
                if isinstance(part, ToolReturnPart) and part.tool_name == "preview_event":
                    summary = json.loads(str(part.content))["summary"]
                    return final(summary.replace("19:00", "21:00") if self.change else summary)
        return await super().ask(messages, info)


@pytest.mark.parametrize("op", ["move", "edit", "delete", "accept", "decline", "create"])
async def test_checked_event(settings: Settings, store: Database, agenda: Agenda, op: str) -> None:
    if op in ("accept", "decline"):
        agenda.value["attendees"] = [SELF, {"email": GUEST}]
    script = CalendarScript(request(op))
    app = engine(settings, store, script)
    wire = Wire()
    await show(app, wire)
    sent = wire.sent.get_nowait()
    assert not agenda.updates and "apply_event" not in script.schemas
    assert "Личный" in sent.text and ZONE in sent.text and "14.02.2027" in sent.text
    if op == "move":
        assert (
            "18:00–19:00" in sent.text and "19:00–20:00" in sent.text and "без гостей" in sent.text
        )
        await packet(store, update(3, "Да, переноси", TOPIC))
    else:
        if op == "create":
            assert (
                "10:05–10:35" in sent.text and GUEST in sent.text and "уведомить всех" in sent.text
            )
            agenda.failure = "timeout"
        if op == "edit":
            assert "Тренировка → Пробежка" in sent.text and "Парк" in sent.text
        assert isinstance(sent.reply_markup, InlineKeyboardMarkup)
        data = sent.reply_markup.inline_keyboard[0][0].callback_data
        assert data == "confirm:1:event"
        origin = message(wire.ident, sent.text, TOPIC, **{"from": BOT})
        await packet(
            store, click(3, data=data, message=origin), click(4, data=data, message=origin)
        )
    await store.run(recover)
    await app.run(2)
    assert len(agenda.updates) == 1
    method, saved, notify = agenda.updates[0]
    assert method == {"create": "POST", "delete": "DELETE"}.get(op, "PATCH")
    assert notify == ("all" if op in ("create", "edit") else "none")
    decision = await store.rows("SELECT * FROM actions")
    assert len(decision) == 1 and decision[0]["state"] == "done"
    receipt = json.loads(decision[0]["receipt"])
    assert receipt["id"] == (decision[0]["marker"] if op == "create" else "run12")
    assert receipt["id"] in (await store.rows("SELECT answer FROM inbox WHERE id=2"))[0][0]
    if op == "delete":
        assert receipt["deleted"] and not agenda.value
    else:
        assert receipt["link"] == "https://calendar.example/checked"
        if op == "move":
            assert saved["start"]["dateTime"] == hour("19:00") and saved["end"]["dateTime"] == hour(
                "20:00"
            )
        if op in ("accept", "decline"):
            assert saved["attendeesOmitted"] and saved["attendees"] == [
                {"email": EMAIL, "responseStatus": ("accepted" if op == "accept" else "declined")}
            ]


@pytest.mark.parametrize(
    "fault",
    [
        "later",
        "changed",
        "wrong",
        "denied",
        "412",
        "conflict",
        "declined",
        "lost",
        "different",
        "stop",
        "series",
    ],
)
async def test_event_correction(
    settings: Settings, store: Database, agenda: Agenda, fault: str
) -> None:
    plan = request("move")
    if fault == "series":
        plan["series"] = True
        agenda.value["recurrence"] = ["RRULE:FREQ=WEEKLY"]
    script = CalendarScript(plan, change=fault == "wrong")
    app = engine(settings, store, script)
    wire = Wire()
    await show(app, wire)
    if fault == "series":
        assert "вся серия" in wire.sent.get_nowait().text
        agenda.value.pop("recurrence")
        agenda.value["etag"] = '"next"'
    if fault == "changed":
        agenda.value["etag"] = '"new"'
    if fault in ("conflict", "declined"):
        extra = agenda.value | {"id": "other", "summary": "К врачу"}
        if fault == "declined":
            extra["attendees"] = [SELF | {"responseStatus": "declined"}]
            assert event(extra, compact=True)["my_response"] == "declined"
        agenda.extra.append(extra)
    agenda.failure = fault
    await packet(
        store,
        update(3, {"later": "Лучше на 20", "denied": "Нет"}.get(fault, "Да, переноси"), TOPIC),
    )
    if fault == "stop":
        await packet(store, update(4, "/stop", TOPIC))
    await app.run(2)
    if fault in ("412", "lost", "declined", "different"):
        assert len(agenda.updates) == 1
        status, result = (
            await store.rows("SELECT state,result FROM calls WHERE name='apply_event'")
        )[0]
        if fault == "412":
            assert status == "rejected" and "Другая встреча" in result and agenda.reads == 3
        if fault in ("lost", "different"):
            assert status == "unknown"
        if fault == "declined":
            assert status == "done"
    else:
        assert not agenda.updates
        if fault in ("later", "denied"):
            assert not await store.rows("SELECT * FROM decisions")


@pytest.mark.parametrize("stage", ["before", "lost", "stop"])
async def test_calendar_preflight(
    settings: Settings, store: Database, agenda: Agenda, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:

    app = engine(settings, store, CalendarScript(request("move")))
    wire = Wire()
    await show(app, wire)
    wait = asyncio.Event()

    async def transport(req: httpx2.Request) -> httpx2.Response:
        if stage == "before":
            raise httpx2.ReadTimeout("fake")
        if stage == "stop":
            wait.set()
            await asyncio.Future[None]()
        return agenda(req)

    mock_google(monkeypatch, transport)
    agenda.failure = stage
    await packet(store, update(3, "Да, переноси", TOPIC))
    if stage == "stop":
        async with asyncio.timeout(5):
            work = asyncio.create_task(app.run(2))
            await wait.wait()
            await packet(store, update(4, "/stop", TOPIC))
            await work
        assert not agenda.updates
        assert (await store.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == "cancelled"
        return
    await app.run(2)
    action = (await store.rows("SELECT state FROM actions WHERE job=2"))[0][0]
    assert action == ("ready" if stage == "before" else "started")
    assert (await store.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == (
        "done" if stage == "before" else "uncertain"
    )
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await store.run(recover)
    agenda.failure = ""
    mock_google(monkeypatch, agenda)
    other = engine(settings, store, CalendarScript(request("create")))
    await packet(store, update(5, "Запланируй встречу", TOPIC))
    await other.run(3)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(6, "Создай", TOPIC))
    await other.run(4)
    assert agenda.updates[-1][0] == "POST"


async def test_event_details(settings: Settings, store: Database, agenda: Agenda) -> None:
    agenda.value["attendees"] = [SELF]
    description = "[Афиша](https://example.org/program)"
    app = engine(settings, store, CalendarScript(request("edit") | {"description": description}))
    wire = Wire()
    await show(app, wire)
    assert description in wire.sent.get_nowait().text
    await packet(store, update(3, "Подтверждаю", TOPIC))
    await app.run(2)
    assert SELF in agenda.updates[0][1]["attendees"]


async def test_all_day_requires_dates(settings: Settings, store: Database, agenda: Agenda) -> None:
    agenda.value.update(start={"date": "2027-02-14"}, end={"date": "2027-02-15"})
    app = engine(
        settings, store, Script(calls(("preview_event", request("move"))), final("Уточните даты."))
    )
    await show(app, Wire())
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "rejected"


async def test_lost_personal_event(
    settings: Settings, store: Database, agenda: Agenda, monkeypatch: pytest.MonkeyPatch
) -> None:

    plan = request("create")
    plan.pop("guests")
    plan["send_updates"] = "none"

    def lost(req: httpx2.Request) -> httpx2.Response:
        result = agenda(req)
        if agenda.updates:
            raise httpx2.ReadTimeout("fake")
        return result

    mock_google(monkeypatch, lost)
    app = engine(settings, store, CalendarScript(plan))
    wire = Wire()
    await show(app, wire)
    await packet(store, update(3, "Создай", TOPIC))
    await app.run(2)
    assert (await store.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == "uncertain"
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await store.run(recover)
    mock_google(monkeypatch, agenda)
    agenda.extra.append(agenda.value)
    app = engine(settings, store, CalendarScript(plan | {"guests": []}))
    await packet(store, update(4, "Подготовь опять", TOPIC))
    await app.run(3)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(5, "Создай", TOPIC))
    await app.run(4)
    assert len(agenda.updates) == 1
    assert (
        "сверьте задание 2"
        in (
            await store.rows(
                "SELECT result FROM calls WHERE name='apply_event' ORDER BY turn DESC LIMIT 1"
            )
        )[0][0]
    )


@pytest.mark.parametrize("interrupt", ["menu", "timer", "other", "reply"])
async def test_reminder_between_calendar_proposal_and_decision(
    settings: Settings, store: Database, agenda: Agenda, interrupt: str
) -> None:
    from test_telegram import running

    from ganesha import schedule, scheduler

    script = CalendarScript(request("delete"))
    app = engine(settings, store, script)
    wire = Wire()
    await show(app, wire)
    sent = wire.sent.get_nowait()
    origin = message(wire.ident, sent.text, TOPIC, **{"from": BOT})
    route = ADDRESS.route(12) if interrupt == "other" else ROUTE
    plan = schedule.ScheduleJob(action="create", kind="reminder", body="Пробежка", rule="every 1h")
    await store.run(lambda c: plan.change(c, settings, route, None, 200))
    if interrupt == "menu":
        async with running(app, wire):
            await wire.input.put([update(3, "/jobs 1", TOPIC)])
            assert "Пробежка" in (await wire.sent.get()).text
    else:
        await store.run(lambda c: scheduler.tick(c, 4000))
        assert await deliver(wire.bot, store, ADDRESS, route) == 0
        assert "Пробежка" in wire.sent.get_nowait().text
    await packet(
        store, update(4, "Удали", TOPIC, reply_to_message=origin if interrupt == "reply" else None)
    )
    job = (await store.rows("SELECT id FROM inbox WHERE external_id='40'"))[0][0]
    await app.run(job)
    assert len(agenda.updates) == int(interrupt in ("other", "reply"))


async def test_progress_update_after_event_does_not_change_choice(
    settings: Settings, store: Database, agenda: Agenda, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_progress import ProgressWire
    from test_telegram import bind

    wire = ProgressWire()
    wire.ident = 20
    monkeypatch.setattr("ganesha.progress.SHOW_AFTER", 0)
    monkeypatch.setattr("ganesha.delivery.EDIT_INTERVAL", 0)

    class WithProgress(CalendarScript):
        async def ask(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not self.requests:
                await deliver(wire.bot, store, ADDRESS, ROUTE)
            return await super().ask(messages, info)

    app = engine(settings, store, WithProgress(request("move")))
    await bind(store, update(2, "Предложи перенос", TOPIC))
    await app.run(1)
    assert wire.sent.get_nowait().disable_notification
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert "Тренировка" in wire.sent.get_nowait().text
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert "Ответ готов" in (wire.edits.get_nowait().text or "")
    await packet(store, update(3, "Да, переноси", TOPIC))
    await app.run(3)
    assert len(agenda.updates) == 1

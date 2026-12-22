"""Часы и учётные записи теста независимы от машины и от внешнего Google."""

import asyncio
import time
from datetime import datetime
from functools import partial
from typing import Any
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import httpx2
import pytest
from test_engine import Script, final
from test_office import mock_google, profile, setup
from test_skills import call
from test_telegram import ADDRESS, Wire, bind, packet, running, update, wait_db

from ganesha import google_api, google_auth, schedule, scheduler
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver, retry_delivery
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.recall import EVENTS
from ganesha.timetable import local, next_due
from ganesha.tools import Rejected
from ganesha.work import recover

CITY = "Europe/Vienna"
VIENNA = ZoneInfo(CITY)
TOPIC = 8
ROUTE = ADDRESS.route(TOPIC)


def instant(value: str) -> int:
    return int(datetime.fromisoformat(value).timestamp())


START = instant("2027-01-03T08:30:00+01:00")


@pytest.mark.parametrize(
    ("rule", "origin", "expected"),
    [
        ("30 2 * * *", "2027-03-28 01:59:50+01:00", "2027-03-28 03:00:00+02:00"),
        ("30 2 * * *", "2027-10-30 20:00:00+02:00", "2027-10-31 02:30:00+02:00"),
        ("30 2 * * *", "2027-10-31 02:30:00+02:00", "2027-11-01 02:30:00+01:00"),
        ("*/15 * * * *", "2027-10-31 02:45:00+02:00", "2027-10-31 03:00:00+01:00"),
        ("2027-10-31 02:30+01:00", "2027-10-31 02:45:00+02:00", "2027-10-31 02:30:00+01:00"),
        ("every 1h", "2027-03-28 01:30:00+01:00", "2027-03-28 03:30:00+02:00"),
    ],
)
def test_local_clock(rule: str, origin: str, expected: str) -> None:
    assert local(next_due(rule, VIENNA, instant(origin)), CITY) == expected


@pytest.mark.parametrize(
    "rule",
    [
        "2027-03-28 02:30",
        "2027-10-31 02:30",
        "2023-02-01 20:00",
        "0 0 31 2 *",
        "60 9 * * *",
        "R 9 * * *",
        "0 */5 * * * *",
        "every 0h",
        "every -1h",
        "every hour",
    ],
)
def test_invalid_time(rule: str) -> None:
    with pytest.raises(Rejected):
        next_due(rule, VIENNA, START)


async def issue(db: Database, s: Settings, **args: Any) -> dict[str, Any]:
    action = args.pop("action", "create")
    job = args.pop("job", 1)
    now = args.pop("now", START)
    change = schedule.ScheduleJob.model_validate({"action": action, **args})
    return await db.run(lambda c: change.change(c, s, ROUTE, job, now))


async def advance(db: Database, now: int) -> list[tuple[int, str]]:
    checks, _ = await db.run(lambda c: scheduler.tick(c, now))
    return checks


async def test_reminder_service_menu_and_manual_run(settings: Settings, store: Database) -> None:
    await bind(store)
    wire = Wire()
    async with running(Engine(settings, store, Script().direct), wire):
        await wire.input.put([update(2, "/jobs remind every 1d | Полить цветы", TOPIC)])
        assert "Полить цветы" in (await wire.sent.get()).text
        before = (await store.rows("SELECT next_at FROM plans"))[0][0]
        await wire.input.put([update(3, "/jobs run 1", TOPIC)])
        assert "в очереди" in (await wire.sent.get()).text
        notice = await wire.sent.get()
        assert notice.message_thread_id == TOPIC and "Полить цветы" in notice.text
        await wire.input.put([update(4, "/jobs 1", TOPIC)])
        assert "вручную" in (await wire.sent.get()).text
        assert (await store.rows("SELECT next_at FROM plans"))[0][0] == before
        await wire.input.put(
            [update(5, "/jobs pause 1", TOPIC), update(6, "/jobs delete 1", TOPIC)]
        )
        assert "пауза" in (await wire.sent.get()).text
        assert "удалено" in (await wire.sent.get()).text
        await wait_db(store, "SELECT 1 FROM plans WHERE state='deleted'")
    assert not await store.rows("SELECT * FROM turns")
    assert not await store.rows("SELECT * FROM costs")
    assert not await store.rows(EVENTS)


async def test_coalesce_and_once_survive_recovery(settings: Settings) -> None:
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "заказ", TOPIC))
        await issue(
            db, settings, kind="reminder", body="Разово", rule="2027-01-03 09:00", zone=CITY
        )
        await issue(db, settings, kind="reminder", body="Обычно", rule="0 9 * * *", zone=CITY)
    late = instant("2027-02-07T10:00+01:00")
    async with Database(settings.database) as db:
        await db.run(recover)
        await asyncio.gather(advance(db, late), advance(db, late))
        assert [tuple(x) for x in await db.rows("SELECT state,next_at FROM plans ORDER BY id")] == [
            ("done", None),
            ("on", instant("2027-02-08T09:00+01:00")),
        ]
        await packet(db, update(3, "/new", TOPIC))
    async with Database(settings.database) as db:
        await db.run(recover)
        await advance(db, late + 7)
        assert len(await db.rows("SELECT * FROM runs")) == 2
        wire = Wire()
        for content in ("Разово", "Обычно"):
            assert await deliver(wire.bot, db, ADDRESS, ROUTE) == 0
            msg = await wire.sent.get()
            assert (
                msg.message_thread_id == TOPIC
                and "2027-01-03 09:00" in msg.text
                and content in msg.text
            )


async def test_delay_manual_cancel_and_no_resurrection(settings: Settings) -> None:
    setup(settings)
    account = profile(settings)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "начало", TOPIC))
        await issue(db, settings, kind="google_access", body=account, rule="every 30m")
        await issue(db, settings, action="run", number=1, revision=1)
        with pytest.raises(Rejected, match="выполняется"):
            await issue(db, settings, action="run", number=1, revision=1)
        [(job, _)] = await advance(db, START)
        await db.run(lambda c: scheduler.complete(c, job, START + 700, "ok", "вручную"))
        assert not await advance(db, START + 1799)
        [(timer, _)] = await advance(db, START + 1800)
        await db.run(lambda c: scheduler.complete(c, timer, START + 1900, "ok", "поздно"))
        assert (await db.rows("SELECT next_at FROM plans"))[0][0] == START + 3700
        await issue(db, settings, action="pause", number=1, revision=1)
        assert not await advance(db, START + 3701)
        await issue(db, settings, action="resume", number=1, revision=2, now=START + 3701)
        assert not await advance(db, START + 3701)
        assert len(await advance(db, START + 5501)) == 1
        await issue(db, settings, action="delete", number=1, revision=3)
    async with Database(settings.database) as db:
        await db.run(recover)
        assert not await advance(db, START + 86400)
        assert not await db.rows("SELECT * FROM runs WHERE ended IS NULL")
        assert not await db.rows("SELECT * FROM outbox")


async def test_history_and_access_through_model(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(settings)
    account = profile(settings)
    google = []

    def renew(request: httpx2.Request) -> httpx2.Response:
        google.append((request.method, str(request.url)))
        return httpx2.Response(
            200,
            json={"access_token": "rotated-private", "token_type": "Bearer", "expires_in": 3600},
        )

    mock_google(monkeypatch, renew)
    async with Database(settings.database, create=True) as db:
        await bind(db)
        responses = Script(
            call("google_accounts", "p"),
            call(
                "schedule_job",
                "c",
                action="create",
                kind="google_access",
                body=account,
                rule="0 9 * * *",
            ),
            final(),
            call("schedule_job", "e", action="edit", rule="0 11 * * 1", number=1, revision=1),
            call("schedule_job", "r", action="run", number=1, revision=2),
            final(),
            call("scheduled_jobs", "h", number=1),
            call("schedule_job", "p2", action="pause", number=1, revision=2),
            final(),
            call("schedule_job", "d", action="delete", number=1, revision=3),
            final(),
        )
        engine = Engine(settings, db, responses.direct, (*schedule.TOOLS, google_api.Accounts))
        for n, words in enumerate(
            (
                "Раз в сутки проверяй доступ Google",
                "Измени на еженедельное и запусти сейчас",
                "Покажи историю и поставь на паузу",
                "Удали задание",
            ),
            2,
        ):
            await packet(db, update(n, words, TOPIC))
            job = (await db.rows("SELECT id FROM inbox WHERE external_id=?", str(n * 10)))[0][0]
            await engine.run(job)
            if n == 3:
                [(attempt, ref)] = await advance(db, int(time.time()))
                await scheduler.check(db, settings, attempt, ref)
        assert [row[0] for row in await db.rows("SELECT state FROM calls")] == ["done"] * 7
        assert "Проверка доступа Google прошла" in str(responses.requests)
        assert "private" not in str(responses.requests)
        assert (await db.rows("SELECT count(*) FROM plans WHERE state='deleted'"))[0][0] == 1
    async with Database(settings.database) as db:
        await db.run(recover)
        for delta in (90, 180):
            assert not await advance(db, int(time.time()) + 86400 * delta)
    assert google == [("POST", google_auth.TOKEN)]


async def test_one_incident_until_success(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(settings)
    account = profile(settings)
    await bind(store, update(2, "проверяй доступ", TOPIC))
    await issue(store, settings, kind="google_access", body=account, rule="every 1h")
    seen = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen.append((req.method, str(req.url)))
        if len(seen) == 7:
            return httpx2.Response(
                200, json={"access_token": "new", "token_type": "Bearer", "expires_in": 3600}
            )
        return httpx2.Response(400, json={"error": "invalid_grant", "error_description": "SECRET"})

    mock_google(monkeypatch, handler)
    wire = Wire()
    for attempt in range(1, 9):
        [(job, ref)] = await advance(store, START + attempt * 3600)
        await scheduler.check(store, settings, job, ref)
        assert await deliver(wire.bot, store, ADDRESS, ROUTE) == (0 if attempt in (1, 8) else None)
        incident = (
            await store.rows("SELECT (SELECT outcome FROM runs WHERE alert_profile=?)", account)
        )[0][0]
        assert incident == ("access" if attempt != 7 else None)
    assert seen == [("POST", google_auth.TOKEN)] * 8
    for _ in range(2):
        notification = wire.sent.get_nowait().text
        assert "повторный вход" in notification and "SECRET" not in notification
    assert wire.sent.empty()
    assert not await store.rows("SELECT * FROM costs")


async def test_backoff_is_bounded_and_persistent(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(settings)
    account = profile(settings)
    urls = []

    def limited(req: httpx2.Request) -> httpx2.Response:
        urls.append(str(req.url))
        return httpx2.Response(503)

    mock_google(monkeypatch, limited)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "проверка", TOPIC))
        await issue(db, settings, kind="google_access", body=account, rule="every 1d")
        now = START + 86400
        [(job, ref)] = await advance(db, now)
        await scheduler.check(db, settings, job, ref)
    async with Database(settings.database) as db:
        await db.run(recover)
        for expected in [60, 300]:
            retry = (await db.rows("SELECT retry_at FROM runs"))[0][0]
            assert abs(retry - time.time() - expected) < 3
            assert not await advance(db, retry - 1)
            assert await advance(db, retry) == [(job, ref)]
            await scheduler.check(db, settings, job, ref)
        assert urls == [google_auth.TOKEN] * 3
        assert tuple((await db.rows("SELECT outcome,attempts FROM runs"))[0]) == ("temporary", 3)
        assert (await db.rows("SELECT count(*) FROM outbox"))[0][0] == 1
        assert not await advance(db, now + 1)


async def test_revoke_during_check(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(settings)
    account = profile(settings)
    await bind(store, update(2, "заказ", TOPIC))
    await issue(store, settings, kind="google_access", body=account, rule="every 1h")
    [(job, ref)] = await advance(store, START + 3600)
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def stalled(req: httpx2.Request) -> httpx2.Response:
        started.set()
        try:
            await asyncio.Event().wait()
            raise AssertionError
        finally:
            stopped.set()

    mock_google(monkeypatch, stalled)
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        group.create_task(scheduler.check(store, settings, job, ref))
        await started.wait()
        await issue(store, settings, action="pause", number=1, revision=1)
    assert stopped.is_set()
    assert (await store.rows("SELECT outcome FROM runs"))[0][0] == "interrupted"
    assert not await store.rows("SELECT * FROM outbox")


async def test_recover_started_check(settings: Settings) -> None:
    setup(settings)
    account = profile(settings)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "напоминание", TOPIC))
        await issue(db, settings, kind="google_access", body=account, rule="every 1d")
        [(job, _)] = await advance(db, START + 86400)
    async with Database(settings.database) as db:
        for _ in range(2):
            await db.run(recover)
            assert not await advance(db, START + 86400)
        assert tuple((await db.rows("SELECT job,outcome FROM runs"))[0]) == (job, "interrupted")
        assert len(await db.rows("SELECT * FROM outbox")) == 1


async def test_no_retry_after_edit_or_ambiguous_delivery(
    settings: Settings, store: Database
) -> None:
    await bind(store, update(2, "напоминание", TOPIC))
    await issue(store, settings, kind="reminder", body="старое", rule="every 1h")
    await advance(store, START + 3600)
    wire = Wire()
    wire.errors = [429, 0]
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) == wire.retry_after
    await issue(store, settings, number=1, revision=1, action="edit", body="новое")
    with pytest.raises(Rejected, match="изменилась"):
        await issue(store, settings, number=1, revision=1, action="delete")
    await advance(store, START + 7200)
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) == 0
    assert "старое" in wire.sent.get_nowait().text
    assert "новое" in wire.sent.get_nowait().text
    await store.run(recover)
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) is None
    assert wire.sent.empty()
    job = (await store.rows("SELECT job FROM outbox WHERE state='unknown'"))[0][0]
    with pytest.raises(RuntimeError, match="Сверьте"):
        await store.run(lambda c: retry_delivery(c, job))
    await store.run(lambda c: retry_delivery(c, job, received=1))
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) is None


async def test_forget_plan_and_derived_outputs(settings: Settings, store: Database) -> None:
    await bind(store, update(2, "Напомни, что код R44", TOPIC))
    create = Script(
        call(
            "schedule_job", "c", action="create", kind="reminder", body="Код R44", rule="every 1h"
        ),
        final(),
    )
    await Engine(settings, store, create.direct, schedule.TOOLS).run(1)
    await advance(store, int(time.time()) + 3600)
    await packet(store, update(3, "Какие есть задания?", TOPIC))
    script = Script(call("scheduled_jobs", "list"), final("Код R44"))
    await Engine(settings, store, script.direct, schedule.TOOLS).run(3)
    preview = await store.run(lambda c: forget(c, store.path, "event:1", None))
    assert "Расписание" in preview and "event:2" in preview and "event:3" in preview
    await store.run(lambda c: forget(c, store.path, "event:1", preview.split()[-1]))
    assert not await store.rows(
        "SELECT * FROM plans WHERE state!='deleted' OR body!='' OR title!=''"
    )
    assert not await store.rows(
        "SELECT * FROM inbox WHERE payload LIKE '%R44%' OR answer LIKE '%R44%'"
    )
    assert not await store.rows("SELECT * FROM outbox WHERE body LIKE '%R44%'")
    assert not await advance(store, START + 86400)


async def test_disabled_template_not_recreated(settings: Settings) -> None:
    from ganesha.installation import Installation, preview
    from ganesha.setup import Wizard

    setup(settings)
    profile(settings)
    async with Database(settings.database, create=True) as db:
        await bind(db)
    screen = Mock()
    screen.menu.return_value = 0
    screen.field.return_value = "08:05"
    screen.confirm.return_value = True
    wizard = Wizard(screen, Installation.load(settings.home))
    wizard.settings = settings
    wizard.choices = preview(settings)
    await asyncio.to_thread(wizard.daily_access)
    async with Database(settings.database) as db:
        assert (await db.rows("SELECT rule FROM plans"))[0][0] == "5 8 * * *"
        await issue(db, settings, action="delete", number=1, revision=1)
    await asyncio.to_thread(wizard.daily_access)
    assert "уже применялся" in screen.pause.call_args.args[0]
    async with Database(settings.database) as db:
        assert not await db.rows("SELECT id FROM plans WHERE state!='deleted'")


async def test_uncertain_refresh_then_expired(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha.cli import status

    setup(settings)
    account = profile(settings)
    await bind(store, update(2, "проверка", TOPIC))
    await issue(store, settings, kind="google_access", body=account, rule="every 1h")
    seen = []

    def interrupted(req: httpx2.Request) -> httpx2.Response:
        seen.append(str(req.url))
        if len(seen) == 1:
            raise httpx2.ReadTimeout("PRIVATE")
        return httpx2.Response(400, json={"error": "invalid_grant"})

    mock_google(monkeypatch, interrupted)
    wire = Wire()
    for attempt in (1, 2):
        [(job, ref)] = await advance(store, START + attempt * 3600)
        await scheduler.check(store, settings, job, ref)
        assert await deliver(wire.bot, store, ADDRESS, ROUTE) == 0
        body = wire.sent.get_nowait().text
        assert ("повторный вход" in body) == (attempt == 2)
        assert "PRIVATE" not in body
    assert seen == [google_auth.TOKEN] * 2
    assert [r[0] for r in await store.rows("SELECT outcome FROM runs ORDER BY job")] == [
        "unknown",
        "access",
    ]
    brief = await store.run(status)
    assert (
        f"ближайшее №1 · {local(START + 3 * 3600, settings.timezone)} {settings.timezone}" in brief
    )
    assert account not in brief


def test_hourly_spring_forward() -> None:
    assert next_due("15 * * * *", VIENNA, instant("2027-03-28T01:45:00+01:00")) == instant(
        "2027-03-28T03:00:00+02:00"
    )


async def test_rejected_reminder_is_not_saved(settings: Settings, store: Database) -> None:
    settings.timezone = CITY
    await bind(store)
    wire = Wire()
    async with running(Engine(settings, store, Script().direct), wire):
        await wire.input.put([update(2, "/jobs remind 2027-10-31 02:15 | Код R44", TOPIC)])
        assert "Уточните" in (await wire.sent.get()).text
        await wire.input.put([update(3, "/jobs remind every 1d | Код R44", TOPIC)])
        assert "Код R44" in (await wire.sent.get()).text
    preview = await store.run(lambda c: forget(c, store.path, "event:2", None))
    await store.run(lambda c: forget(c, store.path, "event:2", preview.split()[-1]))
    assert not await store.rows("SELECT id FROM inbox WHERE payload LIKE '%R44%'")


async def test_one_incident_per_profile_recovery(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup(settings)
    account = profile(settings)
    await bind(store, update(2, "проверка", TOPIC))
    seen = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen.append(str(req.url))
        if len(seen) == 3:
            return httpx2.Response(
                200, json={"access_token": "new", "token_type": "Bearer", "expires_in": 3600}
            )
        return httpx2.Response(400, json={"error": "invalid_grant"})

    mock_google(monkeypatch, handler)
    plan = schedule.ScheduleJob(
        action="create", kind="google_access", body=account, rule="every 1h"
    )
    for route in ("local", ROUTE):
        await store.run(partial(plan.change, settings=settings, route=route, job=None, now=START))
    for n in (1, 2):
        checks = await advance(store, START + n * 3600)
        assert len(checks) == 2
        await asyncio.gather(*(scheduler.check(store, settings, job, ref) for job, ref in checks))
        assert len(await store.rows("SELECT * FROM outbox WHERE state='pending'")) == 1
        if n == 1:
            await google_api.check_access(settings, store, account)
            assert not await store.rows("SELECT * FROM outbox WHERE state='pending'")
    assert seen == [google_auth.TOKEN] * 5


async def test_started_slot_withdrawn_before_restart(settings: Settings) -> None:
    setup(settings)
    account = profile(settings)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "проверка", TOPIC))
        await issue(db, settings, kind="google_access", body=account, rule="every 1h")
        [(job, _)] = await advance(db, START + 3600)
        await issue(db, settings, action="pause", number=1, revision=1, now=START + 3610)
    async with Database(settings.database) as db:
        await db.run(recover)
        await issue(db, settings, action="resume", number=1, revision=2, now=START + 3800)
        assert not await advance(db, START + 3801)
        assert (await db.rows("SELECT outcome FROM runs WHERE job=?", job))[0][0] == "interrupted"
        assert len(await advance(db, START + 7400)) == 1


async def test_menu_edit_refreshes_automatic_title(settings: Settings, store: Database) -> None:
    await bind(store)
    wire = Wire()
    async with running(Engine(settings, store, Script().direct), wire):
        for i, (command, expected) in enumerate(
            (
                ("remind every 1d | Позвонить Анне", "Анне"),
                ("edit 1 | Позвонить Борису", "Борису"),
                ("", "Борису"),
                ("edit 1 every 3h | Купить чай", "Купить чай"),
                ("1", "every 3h"),
            ),
            2,
        ):
            await wire.input.put([update(i, "/jobs " + command, TOPIC)])
            assert expected in (await wire.sent.get()).text
    await issue(store, settings, action="edit", number=1, revision=3, title="Покупки")
    result = await issue(store, settings, action="edit", number=1, revision=4, body="Свежий кофе")
    assert result["title"] == "Покупки"


async def test_forgotten_slot_after_older_backup(settings: Settings) -> None:
    import shutil

    backup = settings.database.with_suffix(".backup")
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "напомни", TOPIC))
        await issue(db, settings, kind="reminder", body="Прогулка", rule="every 1h")
    shutil.copyfile(settings.database, backup)
    async with Database(settings.database) as db:
        await advance(db, START + 3600)
        preview = await db.run(lambda c: forget(c, db.path, "event:2", None))
        await db.run(lambda c: forget(c, db.path, "event:2", preview.split()[-1]))
    shutil.copyfile(backup, settings.database)
    async with Database(settings.database) as db:
        await db.run(recover)
        await advance(db, START + 3600)
        assert not await db.rows("SELECT * FROM outbox")
        await advance(db, START + 7200)
        assert len(await db.rows("SELECT * FROM outbox")) == 1


async def test_confirm_pause_even_if_model_lost(settings: Settings, store: Database) -> None:
    from pydantic_ai.messages import ModelResponse, TextPart

    await bind(store, update(2, "Пауза", TOPIC))
    await issue(store, settings, kind="reminder", body="Прогулка", rule="every 1h")
    responses = Script(
        call("schedule_job", "p", action="pause", number=1, revision=1),
        ModelResponse([TextPart("Лишний текст")], finish_reason="length"),
    )
    await Engine(settings, store, responses.direct, schedule.TOOLS).run(1)
    status, answer = (await store.rows("SELECT status,answer FROM inbox WHERE id=1"))[0]
    assert status == "failed" and "Уже применено" in answer and "пауза" in answer
    assert (await store.rows("SELECT state FROM plans"))[0][0] == "paused"


async def test_edit_before_first_alert_delivery(settings: Settings, store: Database) -> None:
    setup(settings)
    account = profile(settings)
    await bind(store, update(2, "доступ", TOPIC))
    await issue(store, settings, kind="google_access", body=account, rule="every 1h")
    wire = Wire()
    wire.errors.append(429)
    for n in (1, 2, 3):
        now = START + n * 3600
        [(job, _)] = await advance(store, now)
        await store.run(
            partial(scheduler.complete, job=job, now=now, outcome="access", result="Войдите снова")
        )
        await deliver(wire.bot, store, ADDRESS, ROUTE)
        if n < 3:
            await issue(
                store, settings, action="edit", number=1, revision=n, title=f"Доступ {n}", now=now
            )
    assert [row[0] for row in await store.rows("SELECT state FROM outbox ORDER BY job")] == [
        "cancelled",
        "sent",
    ]


async def test_backup_before_forgotten_retry(settings: Settings) -> None:
    import shutil

    setup(settings)
    account = profile(settings)
    backup = settings.database.with_suffix(".backup")
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "проверка", TOPIC))
        await issue(db, settings, kind="google_access", body=account, rule="every 1h")
        [(job, _)] = await advance(db, START + 3600)
        await db.run(lambda c: scheduler.complete(c, job, START + 3600, "temporary", "503"))
    shutil.copyfile(settings.database, backup)
    async with Database(settings.database) as db:
        await advance(db, START + 3660)
        await db.run(lambda c: scheduler.complete(c, job, START + 3660, "ok", "готово"))
        address = f"event:{job}"
        preview = await db.run(lambda c: forget(c, db.path, address, None))
        await db.run(lambda c: forget(c, db.path, address, preview.split()[-1]))
    shutil.copyfile(backup, settings.database)
    async with Database(settings.database) as db:
        await db.run(recover)
        todo, alarm = await db.run(lambda c: scheduler.tick(c, START + 3660))
        assert not todo and alarm and alarm > START + 3660
        assert not await db.rows("SELECT * FROM runs WHERE ended IS NULL")
        assert len(await advance(db, alarm)) == 1


@pytest.mark.parametrize(
    ("code", "states"), [(200, ["sent"]), (0, ["unknown"]), (403, ["failed", "pending"])]
)
async def test_one_delivered_alert_survives_plan_delete(
    settings: Settings, store: Database, code: int, states: list[str]
) -> None:
    setup(settings)
    account = profile(settings)
    await bind(store, update(2, "проверка", TOPIC))
    await issue(store, settings, kind="google_access", body=account, rule="every 1h")
    await issue(store, settings, kind="google_access", body=account, rule="every 2h")
    [(job, _)] = await advance(store, START + 3600)
    await store.run(lambda c: scheduler.complete(c, job, START + 3600, "access", "Войдите снова"))
    wire = Wire()
    wire.errors = [code]
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await issue(store, settings, action="delete", number=1, revision=1)
    [(other, _)] = await advance(store, START + 7200)
    await store.run(lambda c: scheduler.complete(c, other, START + 7200, "access", "Войдите снова"))
    assert [r[0] for r in await store.rows("SELECT state FROM outbox ORDER BY job")] == states
    await issue(store, settings, action="delete", number=2, revision=1)
    assert not await store.rows("SELECT * FROM runs WHERE alert_profile IS NOT NULL")


async def test_long_reminder_file_after_new(settings: Settings, store: Database) -> None:
    from test_delivery import Documents

    await bind(store, update(2, "заказ", TOPIC))
    body = "```\n" + "🌼" * 3900 + "\n```"
    await issue(store, settings, kind="reminder", body=body, rule="2027-01-03 09:00", zone=CITY)
    await advance(store, instant("2027-01-03T10:00+01:00"))
    await packet(store, update(3, "/new", TOPIC))
    wire = Documents()
    for _ in range(6):
        if await deliver(wire.bot, store, ADDRESS, ROUTE) is None:
            break
    assert len(wire.documents) == 1

"""Календарь. Сначала сводка, затем отдельное решение на проверенную версию."""

import json
import sqlite3
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field

from . import google_auth as auth
from .consent import BUTTONS, verified
from .google_actions import change, fingerprint, recorded, register
from .google_api import CALENDAR, AccountRead, ApiError, Data, Session, part, session
from .office import event, interval
from .tools import Context, Rejected, Tool, ToolFailure

VERBS = {
    "create": "Создать",
    "move": "Перенести",
    "edit": "Изменить",
    "delete": "Удалить",
    "accept": "Принять приглашение",
    "decline": "Отклонить приглашение",
}
NOTIFY = {
    "none": "без уведомлений",
    "all": "уведомить всех",
    "externalOnly": "уведомить внешних гостей",
}
RSVP = {"accept": "accepted", "decline": "declined"}


def period(value: Data, zone: str) -> tuple[str, str, str]:
    start, end = value["start"], value["end"]
    if "date" in start:
        return (
            f"{start['date']} — до {end['date']} (не включая), весь день",
            datetime.fromisoformat(start["date"]).replace(tzinfo=ZoneInfo(zone)).isoformat(),
            datetime.fromisoformat(end["date"]).replace(tzinfo=ZoneInfo(zone)).isoformat(),
        )
    a, b = start["dateTime"], end["dateTime"]
    dates = [datetime.fromisoformat(x).astimezone(ZoneInfo(zone)) for x in (a, b)]
    left = dates[0].strftime("%d.%m.%Y %H:%M")
    right = dates[1].strftime("%H:%M" if dates[0].date() == dates[1].date() else "%d.%m.%Y %H:%M")
    return f"{left}–{right}", a, b


def guests(values: list[Data]) -> str:
    return ", ".join(member["email"] for member in values if not member.get("self")) or "без гостей"


def title(value: str) -> str:
    return " ".join(value.split())


async def conflicts(client: Session, base: str, own: str, proposed: Data, zone: str) -> list[str]:
    _, a, b = period(proposed, zone)
    rows = await client.get(base, **interval(a, b, zone), singleEvents="true", maxResults=100)
    if rows.get("nextPageToken"):
        raise Rejected("Слишком много пересечений. Уточни интервал.")
    result = []
    for item in rows.get("items", []):
        if (
            item.get("id") == own
            or item.get("recurringEventId") == own
            or item.get("status") == "cancelled"
            or item.get("transparency") == "transparent"
            or event(item, compact=True).get("my_response") == "declined"
        ):
            continue
        result.append(f"{title(item.get('summary', 'занято'))} · {period(item, zone)[0]}")
    return sorted(result)


class PreviewEvent(AccountRead):
    """Только подготовка сводки календаря. Для create нужны summary, start, end. Для move нужны id, start и end. ISO 8601 с явным смещением и zone IANA. edit меняет заданные поля. Для всей серии укажи series=true и ID серии. После чтения покажи summary дословно отдельным ответом."""

    name = "preview_event"
    operation: Literal["create", "move", "edit", "delete", "accept", "decline"]
    calendar: str = "primary"
    id: str = ""
    summary: str = Field(default="", max_length=300)
    start: str = ""
    end: str = ""
    zone: str = ""
    guests: list[str] | None = None
    location: str | None = None
    description: str | None = None
    send_updates: Literal["none", "all", "externalOnly"] = "none"
    series: bool = False

    async def execute(self, ctx: Context) -> str:
        if ctx.message.actor != "owner":
            raise ToolFailure("Операции с календарём готовит только владелец.")
        async with session(
            ctx.settings, ctx.store, self.account, {auth.CALENDARS, auth.EVENTS}
        ) as client:
            info = await self.plan(client, ctx.settings.timezone)
            return json.dumps(info, ensure_ascii=False)

    async def plan(self, client: Session, default_zone: str) -> Data:
        op = self.operation
        create = op == "create"
        if create == bool(self.id) or create and not self.summary.strip():
            raise Rejected("Для создания укажи название без ID. Для изменения нужен ID.")
        calendar = await client.get(CALENDAR + "users/me/calendarList/" + part(self.calendar))
        if (
            self.calendar == "primary"
            and not calendar.get("primary")
            or self.calendar != "primary"
            and calendar["id"] != self.calendar
        ):
            raise Rejected("Уточни календарь.")
        if op not in RSVP and calendar.get("accessRole") not in {"owner", "writer"}:
            raise Rejected("Не хватает прав на изменение этого календаря.")
        zone = self.zone or calendar.get("timeZone", default_zone)
        try:
            ZoneInfo(zone)
        except (ValueError, KeyError):
            raise Rejected("Укажи часовой пояс IANA.") from None
        base = CALENDAR + "calendars/" + part(calendar["id"]) + "/events"
        before: Data = {}
        if not create:
            before = await client.get(base + "/" + part(self.id))
            if (
                before["id"] != self.id
                or not before.get("etag")
                or before.get("status") == "cancelled"
                or before.get("attendeesOmitted")
            ):
                raise Rejected("Нужна актуальная версия события со всеми участниками.")
        if self.series != bool(before.get("recurrence")):
            raise Rejected("Уточни, меняется вся серия или конкретный повтор, и его ID.")
        fields: Data = {}
        if self.start or self.end or op in {"create", "move"}:
            if "date" in before.get("start", {}):
                raise Rejected("Перенос события на весь день по часам не поддерживается.")
            bounds = interval(self.start, self.end, zone)
            for k, bound in (("start", "timeMin"), ("end", "timeMax")):
                local = datetime.fromisoformat(bounds[bound]).astimezone(ZoneInfo(zone))
                fields[k] = {"dateTime": local.isoformat(), "timeZone": zone}
        if self.summary:
            fields["summary"] = title(self.summary)
        if self.location is not None:
            fields["location"] = self.location
        if self.description is not None:
            fields["description"] = self.description
        if self.guests is not None:
            if len(set(map(str.casefold, self.guests))) != len(self.guests) or any(
                email.count("@") != 1 or any(c.isspace() for c in email) for email in self.guests
            ):
                raise Rejected("Проверь список гостей.")
            original = {a["email"].casefold(): a for a in before.get("attendees", [])}
            fields["attendees"] = [
                original.get(address.casefold(), {"email": address}) for address in self.guests
            ]
            for address, member in original.items():
                if member.get("self") and address not in map(str.casefold, self.guests):
                    fields["attendees"].append(member)
        if (
            op == "edit"
            and not fields
            or op == "move"
            and set(fields) != {"start", "end"}
            or op in ("delete", *RSVP)
            and fields
        ):
            raise Rejected("Поля не соответствуют операции календаря.")
        owner = next((a for a in before.get("attendees", []) if a.get("self")), None)
        if op in RSVP and not owner:
            raise Rejected("Не найдено приглашение этому владельцу.")
        after = before | fields
        calendar_name = title(
            calendar.get("summaryOverride") or calendar.get("summary") or calendar["id"]
        )
        lines = [
            f"{VERBS[op]} · {title(after.get('summary', 'Без названия'))}",
            f"{calendar_name} ({calendar['id']}) · {client.account.email} · {zone}",
        ]
        new = period(after, zone)[0]
        if before and "start" in fields:
            new = period(before, zone)[0] + " → " + new
        lines.append(new)
        for key, label in (
            ("summary", "Название"),
            ("location", "Место"),
            ("description", "Описание"),
        ):
            if key in fields and (before or key != "summary"):
                old = (before.get(key, "—") + " → ") if before else ""
                lines.append(f"{label} · {old}{fields[key] or '—'}")
        attendees = guests(after.get("attendees", []))
        if before and "attendees" in fields:
            attendees = guests(before.get("attendees", [])) + " → " + attendees
        if op in RSVP and owner:
            lines.append(f"Мой ответ · {owner.get('responseStatus', 'needsAction')} → {RSVP[op]}")
            fields.update(
                attendees=[{"email": owner["email"], "responseStatus": RSVP[op]}],
                attendeesOmitted=True,
            )
        scope = "вся серия" if self.series else "только это событие"
        lines.append(f"{attendees} · {NOTIFY[self.send_updates]} · {scope}")
        if op not in ("delete", "decline"):
            overlap = await conflicts(client, base, self.id, after, zone)
            lines.append(
                "Пересечения · " + ("; ".join(overlap) if overlap else "нет в этом интервале")
            )
        lines.append(BUTTONS["event"][0])
        return {
            "summary": "\n".join(lines),
            "calendar": calendar["id"],
            "etag": before.get("etag"),
            "profile": client.profile,
            "change": fields,
            "request": self.model_dump(),
        }


def approved(db: sqlite3.Connection, job: int) -> tuple[Data, str]:
    decision, seen = verified(db, job)
    choices = []
    for (raw,) in db.execute(
        """SELECT c.result FROM calls c JOIN turns t ON t.id=c.turn
              WHERE t.job=? AND c.name='preview_event' AND c.state='done' ORDER BY t.id DESC,c.ordinal DESC""",
        (decision["shown"],),
    ):
        plan = json.loads(raw)
        if seen.text.strip() == plan["summary"] and plan not in choices:
            choices.append(plan)
    if len(choices) != 1 or decision["kind"] not in ("event", choices[0]["request"]["operation"]):
        raise Rejected("Нет однозначной подтверждённой сводки. Подготовь и покажи актуальную.")
    return choices[0], decision["kind"]


def matches(actual: Data, fields: Data) -> bool:
    """Сверяем изменённые значения. Google может вернуть другой формат времени и порядок гостей."""
    for k in ("summary", "location", "description"):
        if k in fields and fields[k] != actual.get(k, ""):
            return False
    for k in ("start", "end"):
        if k in fields and datetime.fromisoformat(fields[k]["dateTime"]) != datetime.fromisoformat(
            actual[k]["dateTime"]
        ):
            return False
    if "attendees" in fields:
        found = {
            a["email"].casefold(): a.get("responseStatus") for a in actual.get("attendees", [])
        }
        if fields.get("attendeesOmitted"):
            own = fields["attendees"][0]
            return bool(found.get(own["email"].casefold()) == own["responseStatus"])
        return found.keys() == {a["email"].casefold() for a in fields["attendees"]}
    return True


async def saved_event(
    client: Session, url: str, identifier: str, marker: str, deleted: bool, fields: Data
) -> Data:
    try:
        actual = await client.get(url)
    except ApiError as error:
        if deleted and error.status in (404, 410):
            return {"id": identifier, "deleted": True}
        raise RuntimeError("Не удалось проверить сохранение") from None
    if actual["id"] != identifier:
        raise RuntimeError("Не подтверждён ID записи")
    if deleted and actual.get("status") == "cancelled":
        return {"id": identifier, "deleted": True}
    if (
        deleted
        or actual.get("status") == "cancelled"
        or not matches(actual, fields)
        or actual.get("extendedProperties", {}).get("private", {}).get("ganeshaAction") != marker
    ):
        raise RuntimeError("Не найдена отметка изменения")
    return {"id": identifier, "link": actual.get("htmlLink"), "etag": actual.get("etag")}


class ApplyEvent(Tool):
    """Применить только что подтверждённую сводку из preview_event. Новые поля здесь недопустимы."""

    name = "apply_event"
    serialize = False

    async def execute(self, ctx: Context) -> str:
        if ctx.message.actor != "owner":
            raise Rejected("Нужен выбор владельца.")
        plan, kind = await ctx.store.run(lambda db: approved(db, ctx.job))
        req = PreviewEvent.model_validate(plan["request"])
        async with session(
            ctx.settings, ctx.store, plan["profile"], {auth.CALENDARS, auth.EVENTS, auth.EDIT}
        ) as client:
            # Неопределённое изменение требует сверки этого объекта. У создания
            # ещё нет общего ID, а список гостей и описание могут уточнять.
            identity = req.id or [
                title(req.summary),
                datetime.fromisoformat(req.start).timestamp(),
                datetime.fromisoformat(req.end).timestamp(),
            ]
            key = fingerprint(("event", client.account.sub, plan["calendar"], identity))
            (ticket,) = await ctx.store.run(
                lambda db: register(db, ctx, kind, [key], client.account.access_since)
            )
            if ticket["state"] == "done":
                return str(ticket["receipt"])
            if ticket["state"] == "rejected":
                raise Rejected("Изменение не принято. Подготовь новый показ.")
            marker = ticket["marker"]
            identifier = req.id or marker
            base = CALENDAR + "calendars/" + part(plan["calendar"]) + "/events"
            url = base + "/" + part(identifier)
            deleted = req.operation == "delete"
            if ticket["state"] == "ready":
                if await req.plan(client, ctx.settings.timezone) != plan:
                    raise Rejected(
                        "Изменилось событие или появились пересечения. Покажи новую сводку."
                    )
                data = plan["change"] | {
                    "extendedProperties": {"private": {"ganeshaAction": marker}}
                }
                if not req.id:
                    data["id"] = identifier
                try:
                    await change(
                        client,
                        ticket,
                        "DELETE" if deleted else "PATCH" if req.id else "POST",
                        url if req.id else base,
                        None if deleted else data,
                        etag=plan["etag"],
                        params={"sendUpdates": req.send_updates},
                    )
                except ApiError as error:
                    if error.status == 412:
                        actual = await client.get(url)
                        raise Rejected(
                            "Событие уже изменилось. Нужна новая сводка. Актуальные данные Google\n"
                            + json.dumps(event(actual), ensure_ascii=False)
                        ) from None
                    raise
            try:
                result = await saved_event(client, url, identifier, marker, deleted, plan["change"])
            except ToolFailure:
                raise RuntimeError("Нужна сверка события") from None
            await recorded(client, ticket, result)
            return json.dumps(result, ensure_ascii=False)

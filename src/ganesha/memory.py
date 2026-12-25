"""Новые редакции, проверка источников и решения о показе хроники."""

import json
import sqlite3
from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from .compact import CompactContext, EnableTools
from .recall import (
    ADDRESS,
    Data,
    ReadMemory,
    SearchMemory,
    access,
    beginning,
    entry,
    prompt,
    read,
    room,
    text,
)
from .tools import Context, Rejected, TransactionTool

BOOK = r"^(identity|world|scratchpad|(?:knowledge|project|rule)/[a-z0-9][a-z0-9_-]{0,63})$"
START = ("identity", "world", "scratchpad")
STORIES = ("page", "part", "account")
Ref = Annotated[str, Field(pattern=ADDRESS)]


def seed(db: sqlite3.Connection) -> None:
    db.executemany(
        """INSERT INTO memories(name,kind,author,body,cue,refs) VALUES (?,?,'initial',?,'','[]')""",
        [(key, key, prompt("identity") if key == "identity" else "") for key in START],
    )


def current(db: sqlite3.Connection, name: str, expected: int) -> sqlite3.Row | None:
    prior: sqlite3.Row | None = db.execute(
        "SELECT * FROM current_memory WHERE name=?", (name,)
    ).fetchone()
    if (prior["id"] if prior else 0) != expected:
        raise Rejected(f"Редакция изменилась. Сейчас {prior['id'] if prior else 0}.")
    return prior


def append(
    db: sqlite3.Connection,
    *,
    key: str,
    kind: str,
    job: int | None,
    body: str,
    refs: list[str],
    previous: int = 0,
    happened: str | None = None,
    cue: str = "",
    local: str | None = None,
    archive: bool = False,
) -> str:
    if not archive and not body.strip() and key not in ("world", "scratchpad"):
        raise Rejected("Нужен содержательный текст.")
    if len(set(refs)) != len(refs):
        raise Rejected("Повтор источника.")
    revision = db.execute(
        """INSERT INTO memories(name,kind,previous,author,job,happened,body,cue,refs,archived,room)
           VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (
            key,
            kind,
            previous or None,
            "Ganesha" if job else "owner",
            job,
            happened,
            body,
            cue,
            text(refs),
            archive,
            local,
        ),
    ).lastrowid
    return text(
        {"address": f"memo:{revision}", "name": key, "previous": previous, "archived": archive}
    )


class WriteMemory(TransactionTool):
    """Сохрани полную редакцию identity, world, scratchpad, knowledge/имя, rule/имя или project/имя (латиница). previous — текущая редакция, 0 для новой. refs — точные адреса, для rule дословная реплика владельца. source:N в refs общей записи открывает текст и в других беседах. Гипотезы помечай. cue — когда читать, local — только эта беседа. archive скрывает запись, сохраняя историю. Временное желание пиши со сроком и ссылкой event:N, не как постоянный факт."""

    name = "write_memory"
    key: str = Field(pattern=BOOK)
    previous: int = Field(ge=0)
    body: str = Field(max_length=100000)
    refs: list[Ref] = Field(max_length=80)
    cue: str = Field(default="", max_length=400)
    happened: Annotated[date, Field(strict=False)] | None = None
    local: bool = False
    archive: bool = False

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        focus = access(db, ctx.job)
        prior = current(db, self.key, self.previous)
        kind = self.key.split("/")[0]
        if self.local and kind not in ("project", "knowledge"):
            raise Rejected("Только заметка или материал проекта может быть локальным.")
        local = room(focus) if self.local else None
        if prior and prior["room"] != local:
            raise Rejected("Нельзя менять область видимости при правке.")
        if self.archive and not prior:
            raise Rejected("Архивировать можно только существующую запись.")
        if not self.refs and kind in ("knowledge", "project", "rule") and not self.archive:
            raise Rejected("Укажи основание записи в refs.")
        sources = [read(db, ref, ctx.job) for ref in self.refs]
        if (
            kind == "rule"
            and not self.archive
            and not any(
                item.get("from") == "owner" and self.body.strip() == item["text"].strip()
                for item in sources
            )
        ):
            raise Rejected(
                "Правилу нужна дословная реплика владельца, гипотезу сохрани как знание."
            )
        return append(
            db,
            key=self.key,
            kind=kind,
            job=ctx.job,
            previous=self.previous,
            body=self.body,
            refs=self.refs,
            happened=str(self.happened) if self.happened else None,
            cue=self.cue,
            local=local,
            archive=self.archive,
        )


def chronicles(db: sqlite3.Connection) -> dict[str, Data]:
    """Доступные пересказы. Отзыв основы убирает и зависимое представление."""
    live: dict[str, Data] = {}
    for kind in STORIES:
        for row in db.execute(
            "SELECT * FROM current_memory WHERE kind=? AND verdict='accept' ORDER BY id", (kind,)
        ):
            memo = entry(row)
            if kind == "page" or all(ref in live for ref in memo["refs"]):
                live[memo["address"]] = memo
    return live


def opened(db: sqlite3.Connection, job: int, turn: int | None) -> set[str]:
    """События, которые read_memory показал целиком в прошлых ходах задания.

    Результаты текущего хода модель ещё не видела, когда писала страницу.
    """
    result: set[str] = set()
    parts: dict[str, list[tuple[int, int, int]]] = {}
    for (data,) in db.execute(
        """SELECT c.result FROM calls c JOIN turns t ON t.id=c.turn JOIN inbox i ON i.id=t.job
           WHERE i.task=(SELECT task FROM inbox WHERE id=?) AND c.name='read_memory'
           AND c.state='done' AND json_valid(c.result) AND t.id IS NOT ?""",
        (job, turn),
    ):
        found = json.loads(data)
        if "fragment" in found:
            end = found["offset"] + len(found["fragment"])
            parts.setdefault(found["address"], []).append((found["offset"], end, found["length"]))
        else:
            # Окно around называет пропущенные в omitted, их здесь нет.
            result.update(x["address"] for x in found.get("events", [found]) if "address" in x)
    for address, pieces in parts.items():
        reached = 0
        for start, end, _ in sorted(pieces):
            if start <= reached:
                reached = max(reached, end)
        if reached >= pieces[0][2]:
            result.add(address)
    return result


def check_read(db: sqlite3.Connection, job: int, turn: int | None, refs: list[str]) -> None:
    """Страницу о другой беседе нельзя писать по началам ответов."""
    focus = access(db, job)
    items = [read(db, r, job) for r in refs]
    if items[0]["room"] == room(focus):
        return
    unread = [
        item["address"]
        for item in items
        if "answer" in item and beginning(item["answer"], item["address"])
    ]
    if unread := [a for a in unread if a not in opened(db, job, turn)]:
        raise Rejected(
            "Сначала прочитай ответы целиком через read_memory, соседние можно с around: "
            + ", ".join(unread)
        )


def check_page(db: sqlite3.Connection, job: int, refs: list[str]) -> str:
    if not refs or not all(r.startswith("event:") for r in refs):
        raise Rejected("Страница закрывает события event:N одного разговора.")
    items = [read(db, r, job) for r in refs]
    if len({r["room"] for r in items}) != 1:
        raise Rejected("Страница относится к одному разговору.")
    if any(item["status"] in ("running", "queued") for item in items):
        raise Rejected("Нельзя закрывать текущую реплику до ответа.")
    return str(items[0]["room"])


def check_group(kind: str, refs: list[str], live: dict[str, Data]) -> str | None:
    if len(refs) < 2 or any(ref not in live or live[ref]["kind"] == "account" for ref in refs):
        raise Rejected("Нужны минимум две принятые страницы или раздела.")
    rooms = {live[r]["room"] for r in refs}
    if kind == "account":
        if len(rooms) < 2:
            raise Rejected("Общий рассказ связывает разные разговоры.")
        return None
    if len(rooms) != 1 or any(live[r]["kind"] != "page" for r in refs):
        raise Rejected("Раздел объединяет соседние страницы одной беседы.")
    focus = rooms.pop()
    pages = [p for p in live.values() if p["kind"] == "page" and p["room"] == focus]
    pages.sort(key=lambda p: min(int(r.split(":")[1]) for r in p["refs"]))
    order = [p["address"] for p in pages]
    start = order.index(refs[0])
    if order[start : start + len(refs)] != refs:
        raise Rejected("Укажи соседние страницы по порядку.")
    return str(focus)


class Chronicle(TransactionTool):
    """Запиши page по завершённым event:N одной беседы, part из соседних принятых страниц или account по разным беседам. Получишь memo:N. Отдельно реши accept/withdraw по revision=N. Для account дополнительно show/hide, он не закрывает эпизоды. amend создаёт новую редакцию того же рассказа, её нужно принять отдельно. В page: поправки владельца дословно, открытые обещания, предмет коротких ответов. Временное желание — со сроком и ссылкой event:N, не как постоянный факт. accept страниц вызывай пачкой."""

    name = "chronicle"
    action: Literal["page", "part", "account", "amend", "accept", "withdraw", "show", "hide"]
    revision: int = Field(default=0, ge=0)
    body: str = Field(default="", max_length=50000)
    refs: list[Ref] = Field(default_factory=list, max_length=200)
    happened: Annotated[date, Field(strict=False)] | None = None

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        access(db, ctx.job)
        live = chronicles(db)
        if self.action in STORIES:
            if self.revision:
                raise Rejected("Не указывай revision у новой записи.")
            local = (
                check_page(db, ctx.job, self.refs)
                if self.action == "page"
                else check_group(self.action, self.refs, live)
            )
            if self.action == "page" and ctx.settings.shorten_answers:
                check_read(db, ctx.job, ctx.turn, self.refs)
            key = db.execute("SELECT coalesce(max(id),0)+1 FROM memories").fetchone()[0]
            return append(
                db,
                key=f"{self.action}/{key}",
                kind=self.action,
                job=ctx.job,
                refs=self.refs,
                body=self.body,
                local=local,
                happened=str(self.happened) if self.happened else None,
            )
        row = db.execute("SELECT * FROM current_memory WHERE id=?", (self.revision,)).fetchone()
        if not row or row["kind"] not in STORIES:
            raise Rejected("Нужна текущая редакция хроники.")
        prior = entry(row)
        kind = row["kind"]
        refs = prior["refs"]
        if self.action == "amend" and self.refs and self.refs != refs:
            raise Rejected("Для другого набора источников создай новую запись.")
        if self.action in ("amend", "withdraw"):
            # Порядок chronicles — страницы, разделы, общие рассказы.
            decisions = []
            withdrawn = {prior["address"]}
            for address, story in live.items():
                if withdrawn.intersection(story["refs"]):
                    withdrawn.add(address)
                    decisions.append((story["id"], ctx.job, "withdraw"))
            db.executemany(
                "INSERT INTO judgements(revision,job,decision) VALUES (?,?,?)", decisions
            )
        if self.action == "amend":
            if kind == "page" and ctx.settings.shorten_answers:
                check_read(db, ctx.job, ctx.turn, refs)
            return append(
                db,
                key=row["name"],
                kind=kind,
                job=ctx.job,
                previous=self.revision,
                refs=refs,
                body=self.body,
                local=row["room"],
                happened=str(self.happened) if self.happened else row["happened"],
            )
        if self.action == "accept":
            if kind == "page":
                check_page(db, ctx.job, refs)
            else:
                check_group(kind, refs, live)
            if kind != "account" and any(
                other["kind"] == kind
                and other["id"] != self.revision
                and set(refs).intersection(other["refs"])
                for other in live.values()
            ):
                raise Rejected("Эти источники уже закрыты на этом уровне.")
        if self.action in ("show", "hide") and kind != "account":
            raise Rejected("Отдельный выбор показа есть только у общего рассказа.")
        db.execute(
            "INSERT INTO judgements(revision,job,decision) VALUES (?,?,?)",
            (self.revision, ctx.job, self.action),
        )
        return text({"address": prior["address"], "decision": self.action})


MEMORY_TOOLS = (ReadMemory, SearchMemory, WriteMemory, Chronicle, CompactContext, EnableTools)

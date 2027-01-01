"""Первичные записи и перестраиваемый полнотекстовый индекс. Все адреса локальны установке."""

import json
import re
import sqlite3
from datetime import UTC, date, datetime, time
from functools import cache
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from typing import Any, ClassVar, Literal
from zoneinfo import ZoneInfo

from pydantic import Field

from .consent import visible
from .formatting import links
from .public_web import public_url
from .tools import Context, Tool, ToolFailure

type Data = dict[str, Any]
type Scope = Literal["all", "history", "knowledge", "artifacts"]
type Order = Literal["rank", "newest", "oldest"]
PROMPTS = Path(__file__).with_name("prompts")
ADDRESS = r"^(event|memo|media|source|artifacts):[1-9][0-9]{0,17}$"
# Части записи в порядке индекса; две из них написала Ganesha.
PARTS = ("text", "answer", "note_by_agent", "transcript", "published")
ANSWERS = ("answer", "published")
ORDERS = {"rank": "rank,m.id DESC", "newest": "time DESC,m.id DESC", "oldest": "time,m.id"}
TIME = "coalesce(json_extract(m.payload,'$.sent_at'),m.received)"
DATED = f"(:after IS NULL OR {TIME}>=:after) AND (:before IS NULL OR {TIME}<:before)"
BOUNDARY = re.compile(r"(?<=[.!?…])\s|\n")


def text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@cache
def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text().strip()


def beginning(body: str, address: str) -> tuple[str, str] | None:
    """Начало ответа из целых фраз и пометка. None, если так не короче оригинала."""
    end = BOUNDARY.search(body, 120)
    lead = body[: end.start()] if end else body
    note = f"начало ответа, полностью {address}"
    return (lead, note) if len(lead) + len(note) + 10 < len(body) else None


def room(row: sqlite3.Row) -> str:
    return f"{row['route']}/{row['session']}"


def event(row: sqlite3.Row) -> Data:
    packet = json.loads(row["payload"])
    result: Data = {
        "address": f"event:{row['id']}",
        "room": room(row),
        "time": packet["sent_at"] if packet.get("sent_at") is not None else row["received"],
        "received": row["received"],
        "from": row["actor"],
        "via": row["source"],
        "text": packet["text"],
        "status": row["status"],
    }
    if row["answer"]:
        result["answer" if row["status"] == "done" else "service"] = row["answer"]
    if row["published"]:
        result["published"] = row["published"]
    if row["kind"]:
        result["media"] = f"media:{row['id']}"
        result["format"] = row["kind"]
        if row["note"]:
            result["note_by_agent"] = row["note"]
        if row["transcript"]:
            result["transcript"] = row["transcript"]
    return result


EVENTS = """SELECT i.*,m.kind,m.note,m.transcript,
            (SELECT group_concat(o.body, char(10)) FROM outbox o WHERE o.job=i.id
               AND o.finding IS NOT NULL AND o.kind IN ('text','plain')
               AND o.state IN ('sent','verified')) AS published
            FROM inbox i LEFT JOIN media m ON m.job=i.id
            WHERE i.actor IN ('owner','background','schedule') AND i.status!='forgotten'
            AND i.source!='timer'"""


def source_summary(row: sqlite3.Row, data: Data) -> Data:
    return {
        "address": f"source:{row['id']}",
        "via": row["operation"],
        "read": row["started"],
        **{k: data[k] for k in ("title", "url", "excerpt", "error") if k in data},
    }


def artifacts(db: sqlite3.Connection, job: int) -> list[Data]:
    result: list[Data] = []
    for row in db.execute(
        "SELECT kind,artifact FROM media WHERE job=? AND artifact IS NOT NULL", (job,)
    ):
        result.append(
            {"address": f"media:{job}", "kind": row["kind"], **json.loads(row["artifact"])}
        )
    for row in db.execute(
        """SELECT s.id,s.data,w.operation,w.started FROM sources s JOIN web w ON w.id=s.request
           WHERE w.job=? ORDER BY s.id""",
        (job,),
    ):
        result.append(source_summary(row, json.loads(row["data"])))
    for row in db.execute(
        """SELECT o.part,o.body,o.state FROM outbox o WHERE job=? AND kind='document' AND body!=''""",
        (job,),
    ):
        result.append({"delivery": row["state"], "part": row["part"], **json.loads(row["body"])})
    return result


def entry(row: sqlite3.Row) -> Data:
    record = dict(row)
    record["address"] = f"memo:{row['id']}"
    record["refs"] = json.loads(row["refs"])
    return record


def access(db: sqlite3.Connection, job: int) -> sqlite3.Row:
    focus: sqlite3.Row | None = db.execute(
        "SELECT * FROM inbox WHERE id=? AND status!='forgotten'", (job,)
    ).fetchone()
    if not focus or focus["actor"] not in ("owner", "background", "schedule"):
        raise ToolFailure("У этой роли нет доступа к памяти.")
    return focus


def linked_source(db: sqlite3.Connection, job: int, number: int) -> bool:
    """Источники той находки, на которую ответили в этой беседе."""
    return bool(
        db.execute(
            """SELECT 1 FROM inbox i JOIN inbox r ON r.route=i.route
        AND r.session=i.session AND r.actor=i.actor AND r.id<=i.id
        JOIN outbox o ON json_extract(r.payload,'$.reply_to')=o.job
          AND json_extract(r.payload,'$.reply_part')=o.part AND o.route=r.route AND o.state='sent'
        JOIN findings f ON f.id=o.finding, json_each(f.sources) s
        WHERE i.id=? AND i.actor='owner' AND r.status!='forgotten' AND s.value=? LIMIT 1""",
            (job, number),
        ).fetchone()
    )


def source_version(row: sqlite3.Row, page: Data) -> Data:
    return {
        "source": row["id"],
        "url": page["url"],
        "final_url": page.get("final_url"),
        "operation": row["operation"],
        "format": page["format"],
        "read_at": datetime.fromtimestamp(row["started"], UTC).isoformat(),
        "sha256": page["version"]["digest"],
    }


def selected_quote(db: sqlite3.Connection, job: int) -> Data | None:
    part = db.execute(
        """SELECT o.job,o.body,o.kind,o.markup,q.data FROM research q
           JOIN inbox i ON i.id=q.task
           JOIN outbox o ON json_extract(i.payload,'$.reply_to')=o.job
             AND json_extract(i.payload,'$.reply_part')=o.part AND o.route=i.route
           WHERE q.task=? AND q.name='' AND i.actor='owner' AND i.status!='forgotten'
             AND o.state='sent' AND o.kind IN ('text','plain') AND o.job<i.id""",
        (job,),
    ).fetchone()
    if not part:
        return None
    selection = json.loads(part["data"])
    body = visible(part)
    if selection.pop("digest") != sha256(body.encode()).hexdigest():
        return None
    start = selection.pop("start")
    length = selection.pop("length")
    return {**selection, "event": f"event:{part['job']}", "text": body[start : start + length]}


def openings(db: sqlite3.Connection, job: int, urls: set[str]) -> list[Data]:
    records = []
    for (result,) in db.execute(
        """SELECT json_remove(c.result,'$.text') FROM turns t JOIN calls c ON c.turn=t.id
           WHERE t.job=? AND t.problem IS NULL AND c.name='open_source'
             AND c.state='done' AND json_valid(c.result)
           ORDER BY t.id,c.ordinal""",
        (job,),
    ):
        opened = json.loads(result)
        if opened.get("url") in urls or opened.get("final_url") in urls:
            records.append(opened)
    return records


def has_claim(proof: Data, answer: str) -> bool:
    # Цена «8 €» не должна совпадать с окончанием «18 €».
    claim = proof.get("claim")
    return bool(claim and re.search(rf"(?<!\w){re.escape(claim)}(?!\w)", answer))


def linked_claim(db: sqlite3.Connection, focus: sqlite3.Row, row: sqlite3.Row, page: Data) -> bool:
    """Право даёт reply на доставленный тезис с одним основанием по этому URL."""
    if (
        focus["actor"] != "owner"
        or row["actor"] != "owner"
        or focus["route"] != row["route"]
        or focus["source"] != row["origin"]
        or not focus["source"].startswith("telegram:")
    ):
        return False
    for part in db.execute(
        """SELECT o.job,o.body,o.markup,o.kind FROM inbox i JOIN outbox o
             ON json_extract(i.payload,'$.reply_to')=o.job
            AND json_extract(i.payload,'$.reply_part')=o.part AND o.route=i.route
           JOIN inbox original ON original.id=o.job AND original.source=i.source
            AND original.route=i.route AND original.actor='owner'
           WHERE i.source=? AND i.route=? AND i.session=? AND i.actor='owner' AND i.id<=?
             AND i.status IN ('queued','running','done') AND i.id>o.job
             AND o.job>=? AND original.status='done' AND o.kind IN ('text','plain')
             AND o.state='sent' AND o.message_id IS NOT NULL""",
        (focus["source"], focus["route"], focus["session"], focus["id"], row["job"]),
    ):
        urls = {
            url for url, _ in links(part["body"]) if url in (page["url"], page.get("final_url"))
        }
        if not urls:
            continue
        shown = visible(part)
        # Страницу могли получить раньше. Привязка нужна в журнале самого ответа.
        proofs = [p for p in openings(db, part["job"], urls) if has_claim(p, shown)]
        stamp = source_version(row, page)
        if proofs and all(stamp.items() <= p.items() for p in proofs):
            return True
    return False


def source_record(
    db: sqlite3.Connection, number: int, focus: sqlite3.Row | None
) -> tuple[sqlite3.Row, Data]:
    """Один и тот же доступ к выдержке, сохранённой версии и ссылке при правке заметки."""
    row: sqlite3.Row | None = db.execute(
        """SELECT s.id,s.data,w.job,w.started,w.operation,i.route,i.session,i.actor,i.source AS origin
           FROM sources s JOIN web w ON w.id=s.request JOIN inbox i ON i.id=w.job
           WHERE s.id=? AND w.state='done' AND i.status!='forgotten'
             AND i.actor IN ('owner','background','schedule') AND i.source!='timer'""",
        (number,),
    ).fetchone()
    if not row or (focus and row["job"] > focus["id"]):
        raise ToolFailure("Источник недоступен.")
    data = json.loads(row["data"])
    if (
        not focus
        or (room(focus) == room(row) and focus["actor"] == row["actor"])
        or linked_source(db, focus["id"], number)
    ):
        return row, data
    # Как и memo:N, старые редакции остаются доступны после правки и архивирования.
    shared = db.execute(
        """SELECT 1 FROM memories m, json_each(m.refs) r
           WHERE m.room IS NULL AND m.kind!='deleted' AND r.value=? LIMIT 1""",
        (f"source:{number}",),
    ).fetchone()
    if not data.get("version"):
        raise ToolFailure("Материал недоступен в этой беседе.")
    try:
        public_url(data["url"])
        if data.get("final_url"):
            public_url(data["final_url"])
    except (KeyError, TypeError, ValueError):
        raise ToolFailure("Материал недоступен в этой беседе.") from None
    if not shared and not linked_claim(db, focus, row, data):
        raise ToolFailure("Материал недоступен в этой беседе.")
    data.pop("image", None)  # За пределы беседы по ссылке выходит только текст.
    return row, data


def readable(db: sqlite3.Connection, address: str, job: int | None) -> bool:
    try:
        read(db, address, job)
    except ToolFailure:
        return False
    return True


def traces(db: sqlite3.Connection, run: sqlite3.Row, job: int | None) -> Data:
    """Что на деле произошло в собственном ходе. Без аргументов и текстов результатов."""
    # Большие результаты чтений не извлекаем: нужен только адрес новой записи.
    rows = db.execute(
        """SELECT c.name,c.state,c.reused,c.resolution,
             CASE WHEN c.name IN ('write_memory','chronicle') AND c.state='done'
                  THEN CASE WHEN json_valid(c.result)
                       THEN json_extract(c.result,'$.address') END END AS address,
             count(*) OVER () AS total
           FROM calls c JOIN turns t ON t.id=c.turn WHERE t.job=?
           ORDER BY c.turn DESC,c.ordinal DESC LIMIT 40""",
        (run["job"],),
    ).fetchall()
    calls: list[Data] = []
    for row in reversed(rows):
        item: Data = {"tool": row["name"][:64], "state": row["state"]}
        if row["reused"]:
            item["repeat"] = "пропущен, взята прежняя квитанция"
        if row["resolution"]:
            item["resolution"] = row["resolution"]
        if row["address"] and readable(db, row["address"], job):
            # Не под ключом address: forget считает такой результат прочитанным.
            item["memo"] = row["address"]
        calls.append(item)
    result: Data = {"plan": run["plan"], "outcome": run["outcome"], "calls": calls}
    if rows and rows[0]["total"] > len(rows):
        result["omitted_calls"] = rows[0]["total"] - len(rows)
    found = [
        f"source:{number}"
        for (number,) in db.execute(
            """SELECT s.id FROM sources s JOIN web w ON w.id=s.request
               WHERE w.job=? AND w.state='done' AND json_extract(s.data,'$.error') IS NULL
               ORDER BY s.id""",
            (run["job"],),
        )
    ]
    if opened := [address for address in found if readable(db, address, job)]:
        result["sources"] = opened[-20:]
    if closed := len(found) - len(opened):
        result["closed_sources"] = closed
    for key, query in [
        ("findings", "SELECT id FROM findings WHERE job=? ORDER BY id"),
        ("delivery", "SELECT state FROM outbox WHERE job=? AND part>=0 ORDER BY part"),
    ]:
        if values := [value for (value,) in db.execute(query, (run["job"],))]:
            result[key] = values
    return result


def research(db: sqlite3.Connection, job: int, answer: str, focus: sqlite3.Row | None) -> Data:
    """Исторические основания ответа. Одна ссылка ещё не доказывает тезис."""
    urls = {url for url, _ in links(answer)}
    if not urls:
        return {}
    # Учитываем кэш и вложенные вызовы Python, включая ответ после одного Search.
    candidates: dict[int, list[Data]] = {
        number: []
        for (number,) in db.execute(
            """SELECT DISTINCT s.id FROM web w, json_each(w.refs) r
               JOIN sources s ON s.id=json_extract(r.value,'$.source')
               WHERE w.job=? AND w.state='done' AND (
                 json_extract(s.data,'$.url') IN (SELECT value FROM json_each(?2))
                 OR json_extract(s.data,'$.final_url') IN (SELECT value FROM json_each(?2)))
               ORDER BY s.id""",
            (job, text(sorted(urls))),
        )
    }
    for opened in openings(db, job, urls):
        candidates.setdefault(opened["source"], []).append(opened)
    if not candidates:
        return {}
    sources, evidence = [], []
    for number, proofs in candidates.items():
        try:
            row, page = source_record(db, number, focus)
        except ToolFailure:
            continue
        if not page.get("version") or not urls.intersection((page["url"], page.get("final_url"))):
            continue
        stamp = source_version(row, page)
        sources.append(stamp)
        for proof in proofs:
            if has_claim(proof, answer) and stamp.items() <= proof.items():
                fields = ["source", "claim", "kind", "conditions", "quote", "quote_offset"]
                if "quote_section" in proof:
                    fields.append("quote_section")
                evidence.append({key: proof[key] for key in fields})
    return {
        "sources": sources,
        "closed_sources": len(candidates) - len(sources),
        "evidence": evidence,
    }


def read(db: sqlite3.Connection, address: str, job: int | None) -> Data:
    focus = access(db, job) if job is not None else None
    if focus and focus["actor"] == "background" and address.startswith("wake:"):
        from .wake import continuation

        return continuation(db, focus["id"], address)
    if address in ("guide:development", "guide:map"):
        return {
            "address": address,
            "body": prompt("guide" if address == "guide:development" else "map"),
        }
    if not re.fullmatch(ADDRESS, address):
        raise ToolFailure("Ожидается адрес event:N, memo:N, media:N, source:N или artifacts:N.")
    kind, number = address.split(":")
    if kind == "memo":
        revision = db.execute(
            "SELECT * FROM memories WHERE id=? AND kind!='deleted'", (number,)
        ).fetchone()
        if revision and (
            not focus
            or revision["kind"] in ("page", "part")
            or not revision["room"]
            or revision["room"] == room(focus)
        ):
            record = entry(revision)
            record["decisions"] = [
                dict(r)
                for r in db.execute(
                    "SELECT job,written,decision FROM judgements WHERE revision=? ORDER BY id",
                    (number,),
                )
            ]
            record["current"] = db.execute(
                "SELECT max(id) FROM memories WHERE name=?", (revision["name"],)
            ).fetchone()[0]
            return record
        raise ToolFailure("Редакция недоступна.")
    if kind == "source":
        source, data = source_record(db, int(number), focus)
        return {**source_summary(source, data), "event": f"event:{source['job']}"}
    row = db.execute(EVENTS + " AND i.id=?", (number,)).fetchone()
    if not row or (focus and row["id"] > focus["id"]):
        raise ToolFailure("Нет такого события.")
    if kind == "event":
        from .receipts import incomplete

        record = event(row)
        if row["actor"] == "owner" and (partial := incomplete(db, row["id"])):
            record["delivery"] = partial.status()
        if row["source"] == "background":
            run = db.execute(
                "SELECT job,plan,outcome,note FROM runs WHERE job=?", (number,)
            ).fetchone()
            if run:
                if run["note"]:
                    record["reason"] = run["note"]
                record["run"] = traces(db, run, job)
        if row["actor"] == "owner" and (not focus or focus["actor"] == "owner"):
            if selection := selected_quote(db, row["id"]):
                record["quote"] = selection
            if materials := research(db, row["id"], record.get("answer", ""), focus):
                record["research"] = materials
        return record
    if focus and (room(focus) != room(row) or focus["actor"] != row["actor"]):
        raise ToolFailure("За материалами вернись в исходную беседу.")
    items = artifacts(db, row["id"])
    if kind == "artifacts":
        return {"address": address, "items": items}
    for item in items:
        if item.get("address") == address:
            return {**item, "event": f"event:{row['id']}"}
    raise ToolFailure("Материал недоступен.")


def window(db: sqlite3.Connection, address: str, around: int, job: int | None) -> Data:
    """Соседние события той же беседы целиком, ближние раньше дальних."""
    if not address.startswith("event:"):
        raise ToolFailure("around читает соседей только у event:N.")
    read(db, address, job)
    number = int(address.split(":")[1])
    row = db.execute("SELECT route,session,actor FROM inbox WHERE id=?", (number,)).fetchone()
    sides = [
        [
            n
            for (n,) in db.execute(
                f"""SELECT id FROM inbox WHERE route=? AND session=? AND actor=?
                    AND status!='forgotten' AND source!='timer' AND id{side}?
                    AND (? IS NULL OR id<=?) ORDER BY id {order} LIMIT ?""",
                (*row, number, job, job, around),
            )
        ]
        for side, order in [("<", "DESC"), (">", "ASC")]
    ]
    nearest = [number, *(n for pair in zip_longest(*sides) for n in pair if n)]
    shown: dict[int, Data] = {}

    def packed(events: dict[int, Data]) -> Data:
        # Пропущенный адрес не называется address: текста здесь нет, забывать нечего.
        return {
            "events": [events[n] for n in sorted(events)],
            "omitted": [f"event:{n}" for n in nearest if n not in events],
        }

    for n in nearest:
        more = {**shown, n: read(db, f"event:{n}", job)}
        if len(text(packed(more))) <= 16000:
            shown = more
    return packed(shown)


def fold(s: str) -> str:
    return s.replace("ё", "е").replace("Ё", "Е")


def index(db: sqlite3.Connection, *, rebuild: bool = False) -> None:
    if rebuild:
        for table in ("knowledge_fts", "history_fts", "artifacts_fts"):
            db.execute(f"DELETE FROM {table}")
        db.executemany(
            "INSERT INTO knowledge_fts(rowid,body) VALUES (?,?)",
            [
                (r["id"], fold("\n".join((r["name"], r["body"], r["cue"]))))
                for r in db.execute("SELECT * FROM memories WHERE kind!='deleted'")
            ],
        )
        db.execute("INSERT OR IGNORE INTO unindexed SELECT id FROM inbox WHERE actor!='control'")
    for (job,) in db.execute("SELECT job FROM unindexed"):
        db.execute("DELETE FROM history_fts WHERE rowid=?", (job,))
        db.execute("DELETE FROM artifacts_fts WHERE rowid=?", (job,))
        row = db.execute(EVENTS + " AND i.id=?", (job,)).fetchone()
        if row:
            data = event(row)
            body = "\n".join(data.get(k, "") for k in PARTS)
            db.execute("INSERT INTO history_fts(rowid,body) VALUES (?,?)", (job, fold(body)))
            if items := artifacts(db, job):
                db.execute(
                    "INSERT INTO artifacts_fts(rowid,body) VALUES (?,?)", (job, fold(text(items)))
                )
    db.execute("DELETE FROM unindexed")


def speakers(db: sqlite3.Connection, number: int, marked: str) -> list[str]:
    """Чьи слова совпали: позиции отметок FTS5 внутри проиндексированных частей."""
    row = db.execute(EVENTS + " AND i.id=?", (number,)).fetchone()
    data = event(row)
    chunks = marked.split("\x01")
    found: set[str] = set()
    at = len(chunks[0])
    for chunk in chunks[1:]:
        end = 0
        for part in PARTS:
            end += len(data.get(part, "")) + 1
            if at < end:
                found.add("Ganesha" if part in ANSWERS else row["actor"])
                break
        at += len(chunk.replace("\x02", ""))
    return sorted(found)


def recent(db: sqlite3.Connection, values: Data, order: Order) -> list[Data]:
    """Беседы владельца без запроса: когда, сколько и с чего начинались."""
    said = "coalesce(nullif(json_extract(m.payload,'$.text'),''),d.transcript,d.note,'')"
    direction = "ASC" if order == "oldest" else "DESC"
    rows = db.execute(
        f"""SELECT m.route||'/'||m.session AS room,max({TIME}) AS time,count(*) AS events,
              min(m.id) FILTER (WHERE {said}!='') AS first,max(m.id) AS last
            FROM inbox m LEFT JOIN media d ON d.job=m.id
            WHERE m.actor='owner' AND m.status!='forgotten' AND m.source!='timer'
              AND (:job IS NULL OR m.id<=:job) AND {DATED}
            GROUP BY m.route,m.session ORDER BY time {direction},last {direction}
            LIMIT :limit""",
        values,
    ).fetchall()
    result = []
    for row in rows:
        item = {"room": row["room"], "time": row["time"], "events": row["events"]}
        if row["first"]:
            (words,) = db.execute(
                f"SELECT {said} FROM inbox m LEFT JOIN media d ON d.job=m.id WHERE m.id=?",
                (row["first"],),
            ).fetchone()
            item["address"] = f"event:{row['first']}"
            item["excerpt"] = words if len(words) <= 120 else words[:120] + "…"
        # Текст последнего события не показан, поэтому ключ не address.
        item["last"] = f"event:{row['last']}"
        result.append(item)
    return result


def find(
    db: sqlite3.Connection,
    query: str,
    scope: Scope,
    exact: bool,
    limit: int,
    job: int | None,
    *,
    after: float | None = None,
    before: float | None = None,
    order: Order = "rank",
) -> Data:
    words = re.findall(r"[^\W_]+", fold(query))
    if len(words) > 40 or (not words and (query.strip() or scope not in ("all", "history"))):
        raise ToolFailure("Для поиска нужны от одного до сорока слов.")
    focus = access(db, job) if job is not None else None
    values = {
        "job": job,
        "limit": limit,
        "room": room(focus) if focus else None,
        "actor": focus["actor"] if focus else None,
        "after": after,
        "before": before,
    }
    if not words:
        return {"conversations": recent(db, values, order)}
    expression = '"' + " ".join(words) + '"' if exact else " AND ".join(f'"{w}"*' for w in words)
    # Мягкая попытка: любое из слов, у длинных отрезано окончание.
    softer = " OR ".join(
        f'"{w[: max(4, len(w) - 3)] if len(w) >= 6 else w}"*'
        for w in [w for w in words if len(w) > 2 or w.isdigit()] or words
    )
    index(db)
    results: Data = {}
    for area, prefix in [("history", "event"), ("knowledge", "memo"), ("artifacts", "artifacts")]:
        if scope not in ("all", area):
            continue
        table = area + "_fts"
        ranking = "rank,m.id DESC"
        extra = ""
        if area == "knowledge":
            origin = "current_memory m"
            columns = "m.name,m.written,m.room,m.kind,m.verdict"
            where = "m.archived=0 AND (m.kind IN ('page','part') OR m.room IS NULL OR :room IS NULL OR m.room=:room)"
        else:
            origin = "inbox m"
            columns = f"m.route,m.session,m.received,m.actor,{TIME} AS time"
            where = "m.status!='forgotten' AND (:job IS NULL OR m.id<=:job)"
            if area == "artifacts":
                where += (
                    " AND (:room IS NULL OR (m.route||'/'||m.session=:room AND m.actor=:actor))"
                )
            else:
                where += f" AND {DATED}"
                # Разговоры владельца выше фона и расписания.
                ranking = f"m.actor!='owner',{ORDERS[order]}"
                extra = f",highlight({table},0,char(1),char(2)) AS marked"
        sql = f"""SELECT m.id,{columns},snippet({table},0,'[',']','…',25) AS excerpt{extra}
            FROM {table} JOIN {origin} ON m.id={table}.rowid
            WHERE {table} MATCH :query AND {where} ORDER BY {ranking} LIMIT :limit"""
        hits = db.execute(sql, {**values, "query": expression}).fetchall()
        if not hits and area == "history" and not exact:
            hits = db.execute(sql, {**values, "query": softer}).fetchall()
            if hits:
                results["relaxed"] = True
        items = []
        for hit in hits:
            item = {"address": f"{prefix}:{hit['id']}", **dict(hit)}
            if area == "history":
                item["by"] = speakers(db, hit["id"], item.pop("marked"))
                item["neighbors"] = [
                    f"event:{n}"
                    for side, direction in [("<", "DESC"), (">", "ASC")]
                    for (n,) in db.execute(
                        f"""SELECT id FROM inbox WHERE route=? AND session=? AND actor=?
                            AND status!='forgotten' AND id{side}? AND (? IS NULL OR id<=?)
                            ORDER BY id {direction} LIMIT 1""",
                        (hit["route"], hit["session"], hit["actor"], hit["id"], job, job),
                    )
                ]
            items.append(item)
        results[area] = items
    return results


def day(value: str, zone: str) -> float | None:
    """Начало местных суток."""
    if not value:
        return None
    try:
        return datetime.combine(date.fromisoformat(value), time(), ZoneInfo(zone)).timestamp()
    except ValueError:
        raise ToolFailure("Дата пишется как ГГГГ-ММ-ДД.") from None


class SearchMemory(Tool):
    """Ищи слова или точную фразу в разговорах, знаниях, файлах и страницах; без query — недавние беседы. after, before (ГГГГ-ММ-ДД, before не входит), order — для разговоров. Не помнишь или видишь начало ответа — найди сам, прежде чем просить повторить или говорить, что этого не было."""

    name = "search_memory"
    effect: ClassVar[Literal["read", "write"]] = "read"
    query: str = Field(default="", max_length=500)
    scope: Scope = "all"
    exact: bool = False
    limit: int = Field(default=5, ge=1, le=15)
    after: str = ""
    before: str = ""
    order: Order = "rank"

    async def execute(self, ctx: Context) -> str:
        zone = ctx.settings.timezone
        after, before = day(self.after, zone), day(self.before, zone)
        return text(
            await ctx.store.run(
                lambda db: find(
                    db,
                    self.query,
                    self.scope,
                    self.exact,
                    self.limit,
                    ctx.job,
                    after=after,
                    before=before,
                    order=self.order,
                )
            )
        )


class ReadMemory(Tool):
    """Читай event:N, memo:N, media:N, artifacts:N, source:N, guide:development. В memo:N номер редакции, previous ведёт к прошлой. У event:N есть соседи (around), следы фонового хода (run), основания ответа (research). История — справка. offset в символах JSON."""

    name = "read_memory"
    effect: ClassVar[Literal["read", "write"]] = "read"
    address: str = Field(min_length=1, max_length=120)
    offset: int = Field(default=0, ge=0)
    around: int = Field(default=0, ge=0, le=10)

    async def execute(self, ctx: Context) -> str:
        if self.around:
            return text(
                await ctx.store.run(lambda db: window(db, self.address, self.around, ctx.job))
            )
        data = text(await ctx.store.run(lambda db: read(db, self.address, ctx.job)))
        if not self.offset and len(data) <= 16000:
            return data
        return text(
            {
                "address": self.address,
                "offset": self.offset,
                "length": len(data),
                "fragment": data[self.offset : self.offset + 16000],
            }
        )

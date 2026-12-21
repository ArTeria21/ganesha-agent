"""Одна запись журнала на изменение. После обрыва сверяем именно начатую попытку."""

import json
import sqlite3
from collections.abc import Sequence
from hashlib import sha256
from uuid import uuid4

import httpx2

from .consent import verified
from .google_api import CALENDAR, GMAIL, ApiError, Data, Session, check_connected
from .tools import Context, Rejected


def fingerprint(data: object) -> str:
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def register(
    db: sqlite3.Connection, ctx: Context, kind: str, items: Sequence[str], access_since: float
) -> list[sqlite3.Row]:
    choice, seen = verified(db, ctx.job)
    if access_since > seen.first:
        raise Rejected(
            "Права Google изменились после показа. Покажи версию ещё раз и дождись решения."
        )
    if (
        ctx.message.actor != "owner"
        or choice["kind"] != kind
        or choice["amount"] != len(items)
        or len(set(items)) != len(items)
        or ctx.turn is None
        or ctx.ordinal is None
    ):
        raise Rejected("Действие или состав партии расходится с решением владельца.")
    rows = db.execute("SELECT * FROM actions WHERE job=? ORDER BY position", (ctx.job,)).fetchall()
    if rows:
        if [(r["turn"], r["ordinal"], r["fingerprint"]) for r in rows] != [
            (ctx.turn, ctx.ordinal, key) for key in items
        ]:
            raise Rejected("Это решение уже использовано. Не повторяй действие.")
        return list(rows)
    unresolved = db.execute(
        """SELECT a.job FROM actions a JOIN calls c USING(turn,ordinal)
           WHERE a.state='started' AND c.resolution IS NULL
           AND a.fingerprint IN (SELECT value FROM json_each(?)) LIMIT 1""",
        (json.dumps(items),),
    ).fetchone()
    if unresolved:
        raise Rejected(f"Повтор остановлен. Сначала сверьте задание {unresolved[0]}.")
    db.executemany(
        """INSERT INTO actions(job,position,turn,ordinal,fingerprint,marker)
              VALUES(?,?,?,?,?,?)""",
        [(ctx.job, n, ctx.turn, ctx.ordinal, key, uuid4().hex) for n, key in enumerate(items)],
    )
    return list(db.execute("SELECT * FROM actions WHERE job=? ORDER BY position", (ctx.job,)))


async def change(
    client: Session,
    ticket: sqlite3.Row,
    method: str,
    url: str,
    data: Data | None,
    *,
    etag: str | None = None,
    params: dict[str, str] | None = None,
) -> Data | None:
    if not url.startswith((GMAIL, CALENDAR)):
        raise ValueError
    headers = {"Authorization": "Bearer " + client.account.access_token}
    if etag:
        headers["If-Match"] = etag
    request = client.http.build_request(method, url, json=data, headers=headers, params=params)

    def start(db: sqlite3.Connection) -> None:
        verified(db, ticket["job"])
        check_connected(db, client.profile)
        if not db.execute(
            """UPDATE actions SET state='started' WHERE marker=? AND state='ready'""",
            (ticket["marker"],),
        ).rowcount:
            raise Rejected("Попытка уже началась. Требуется сверка.")

    await client.store.run(start)
    try:
        response = await client.http.send(request)
    except httpx2.HTTPError:
        return None
    status = response.status_code
    if 400 <= status < 500 and status not in (408, 409):
        await client.store.execute(
            "UPDATE actions SET state='rejected' WHERE marker=?", ticket["marker"]
        )
        raise ApiError(status)
    if status == 204:
        return {}
    if status not in (200, 201):
        return None
    try:
        result = response.json()
    except ValueError:
        return None
    return result if isinstance(result, dict) and "error" not in result else None


async def recorded(client: Session, ticket: sqlite3.Row, receipt: Data) -> None:
    if not await client.store.execute(
        """UPDATE actions SET state='done',receipt=? WHERE marker=? AND state='started'""",
        json.dumps(receipt),
        ticket["marker"],
    ):
        raise RuntimeError("Нет начатого действия")

"""Предъявление и выбор. Источник полномочий — новый вход владельца после доставки."""

import json
import re
import sqlite3
from dataclasses import dataclass
from hashlib import sha256
from typing import NamedTuple

from .formatting import markup
from .inbox import Input, insert
from .tools import Rejected

LIFETIME = 86400
ORDINALS = ("первый", "второй", "третий", "четвертый", "пятый")
COUNTS = {"два": 2, "обе": 2, "оба": 2, "три": 3, "четыре": 4, "пять": 5}
BUTTONS = {
    "send": ("Отправить письмо?", "Отправить", "Отправь письмо"),
    "draft": ("Сохранить в черновики Gmail?", "Сохранить", "Сохрани в черновики Gmail"),
    "event": ("Подтвердить изменение календаря?", "Подтвердить", "Подтверждаю изменение календаря"),
}


class Choice(NamedTuple):
    kind: str
    number: int = 0
    amount: int = 1


def explicit(text: str) -> Choice | None:
    """Распознаём только самостоятельное решение. Уточнения и цитаты не подходят."""
    value = " ".join(text.lower().replace("ё", "е").split()).rstrip(".!")
    value = re.sub(r"^(?:да|все устраивает|все верно|хорошо|пожалуйста)[, ]+", "", value)
    value = re.sub(r"[, ]+пожалуйста$", "", value)
    if value in ("отмени", "измени", "меняй"):
        return None
    if verb := re.fullmatch(
        r"(создавай|создай|добавь|переноси|перенеси|меняй|измени|обнови|удали|удаляй|"
        r"отмени|прими|отклони)(?: (?:событие|встречу|приглашение|тренировку))?",
        value,
    ):
        kind = {
            "создавай": "create",
            "создай": "create",
            "добавь": "create",
            "переноси": "move",
            "перенеси": "move",
            "меняй": "edit",
            "измени": "edit",
            "обнови": "edit",
            "удали": "delete",
            "удаляй": "delete",
            "отмени": "delete",
            "прими": "accept",
            "отклони": "decline",
        }[verb[1]]
        return Choice(kind)
    if value in ("подтверждаю изменение календаря", "подтверждаю", "да, подтверждаю"):
        return Choice("event")
    reply = re.fullmatch(
        r"(отправь|отправляй|пошли|сохрани|сохраняй)"
        r"(?: (.+))?",
        value,
    )
    if not reply:
        return None
    kind = "draft" if reply[1].startswith("сохран") else "send"
    if kind == "send" and "черновик" in value:
        return None
    selection = reply[2] or ""
    if kind == "draft":
        selection = re.sub(r"(?:^| )в черновик(?:и|ах)?(?: gmail)?$", "", selection)
    if selection in ("", "это", "письмо", "его", "этот вариант", "этот текст", "это письмо"):
        return Choice(kind)
    selection = selection.removeprefix("вариант ").removesuffix(" вариант")
    if selection.endswith(" письмо"):
        words = (
            "первое письмо",
            "второе письмо",
            "третье письмо",
            "четвертое письмо",
            "пятое письмо",
        )
        if selection in words:
            return Choice(kind, words.index(selection) + 1)
    if selection in ORDINALS:
        return Choice(kind, ORDINALS.index(selection) + 1)
    if re.fullmatch(r"[1-9]", selection):
        return Choice(kind, int(selection))
    if kind == "draft":
        count = selection.removeprefix("все ").removesuffix(" письма").removesuffix(" черновика")
        if count in COUNTS:
            return Choice(kind, amount=COUNTS[count])
        if re.fullmatch(r"[2-9]", count) and selection.startswith("все "):
            return Choice(kind, amount=int(count))
    return None


@dataclass(frozen=True)
class Display:
    text: str
    documents: tuple[str, ...]
    expires: float
    digest: str
    first: float = 0


def visible(row: sqlite3.Row) -> str:
    if row["kind"] == "text" and row["markup"]:
        return markup.validate_json(row["markup"])[0]
    return str(row["body"])


def display(
    db: sqlite3.Connection, shown: int, *, before_message: int | None = None
) -> Display | None:
    rows = db.execute(
        """SELECT * FROM outbox WHERE job=? AND part>=0 ORDER BY part""", (shown,)
    ).fetchall()
    if not rows or any(
        r["part"] != i or r["state"] != "sent" or not r["delivered"] for i, r in enumerate(rows)
    ):
        return None
    # Polling мог принести решение, написанное до последнего файла, уже после доставки.
    if before_message is not None and any(
        not (r["message_id"] or "").isdigit() or int(r["message_id"]) >= before_message
        for r in rows
    ):
        return None
    text = "".join(visible(r) for r in rows if r["kind"] in {"text", "plain", "answer"})
    documents = tuple(r["body"] for r in rows if r["kind"] == "document")
    data = [(r["message_id"], r["part"], r["kind"], r["body"], r["markup"]) for r in rows]
    digest = sha256(json.dumps(data).encode()).hexdigest()
    return Display(text, documents, rows[-1]["delivered"] + LIFETIME, digest, rows[0]["delivered"])


def candidate(
    db: sqlite3.Connection, item: Input, before: int | None = None, *, mail: bool = False
) -> int | None:
    rows = db.execute(
        """SELECT i.* FROM inbox i LEFT JOIN routes r USING(route)
           WHERE i.actor='owner' AND i.route=? AND (? IS NULL OR i.id<?)
           AND i.session=coalesce(r.session,0) AND i.generation=coalesce(r.generation,0)
           ORDER BY i.id DESC LIMIT 2""",
        (item.route, before, before),
    ).fetchall()
    for pos, row in enumerate(rows):
        if row["status"] != "done" or row["stop"]:
            return None
        shown = int(row["id"])
        # Короткая оценка варианта не разрешает отправку и не меняет редакцию.
        if (
            mail
            and pos == 0
            and re.fullmatch(
                r"(?:первый|второй|третий) лучше[.!]?",
                Input.model_validate_json(row["payload"]).text.lower().strip(),
            )
            and "@" not in (row["answer"] or "")
            and len(row["answer"] or "") < 300
            and not db.execute("SELECT 1 FROM media WHERE job=?", (shown,)).fetchone()
        ):
            continue
        if item.reply_to and item.reply_to != shown or item.reply_media:
            return None
        if db.execute("SELECT 1 FROM decisions WHERE shown=?", (shown,)).fetchone():
            return None
        return shown
    return None


def capture(db: sqlite3.Connection, job: int, item: Input) -> None:
    if item.actor != "owner" or not item.unquoted:
        return
    # При открытом вопросе исполнителя голое «подтверждаю» двусмысленно.
    if (
        not item.reply_to
        and db.execute(
            """SELECT 1 FROM coding_notes n JOIN inbox i ON i.id=n.job
        JOIN routes r USING(route,session,generation)
        WHERE i.route=? AND n.kind IN ('permission','question','async') AND NOT n.used""",
            (item.route,),
        ).fetchone()
    ):
        return
    choice = explicit(item.text)
    if not choice and len(item.text) > 48:
        return
    shown = candidate(db, item, job, mail=bool(choice and choice.kind in ("send", "draft")))
    before = (
        int(item.external_id)
        if item.route.startswith("telegram:") and item.external_id.isdigit()
        else None
    )
    if not shown or not (seen := display(db, shown, before_message=before)):
        return
    # Уведомление или меню в этой теме меняет смысл короткого «удали».
    # Reply и кнопка явно указывают на нужный показ.
    if (
        not item.reply_to
        and db.execute(
            """SELECT 1 FROM outbox o JOIN inbox i ON i.id=o.job
           WHERE o.route=? AND o.part>=0 AND i.actor IN ('control','schedule','background')
             AND i.source!='progress'
             AND ((o.state='sent' AND o.delivered>=?)
                  OR (o.state IN ('sending','unknown','verified') AND
                      (o.attempted>=? OR (o.attempted IS NULL AND o.job>?)))
                  OR (o.job>? AND i.actor='control' AND json_extract(i.payload,'$.text')='/jobs'))""",
            (item.route, seen.first, seen.first, shown, shown),
        ).fetchone()
    ):
        return
    from .mcp_tools import proposal as mcp_proposal
    from .skill_request import proposal

    if proposal(item.text, seen.text):
        choice = Choice("skill")
    elif mcp_proposal(item.text, seen.text):
        choice = Choice("mcp")
    if not choice:
        return
    db.execute(
        """INSERT INTO decisions(job,shown,kind,choice,amount,digest,expires)
           SELECT ?,?,?,?,?,?,? WHERE ?>unixepoch()""",
        (job, shown, *choice, seen.digest, seen.expires, seen.expires),
    )


def button(body: str) -> str | None:
    last = body.strip().splitlines()[-1].strip() if body.strip() else ""
    return next((kind for kind, (question, _, _) in BUTTONS.items() if last == question), None)


def click(
    db: sqlite3.Connection,
    source: str,
    route: str,
    update: int,
    query: str,
    message: int,
    data: str,
) -> bool:
    match = re.fullmatch(r"confirm:([1-9]\d{0,17}):(\w+)", data)
    if not match or match[2] not in BUTTONS:
        return False
    shown, kind = int(match[1]), match[2]
    row = db.execute(
        """SELECT * FROM outbox WHERE route=? AND job=? AND part>=0 ORDER BY part DESC LIMIT 1""",
        (route, shown),
    ).fetchone()
    if not (
        row
        and row["message_id"] == str(message)
        and row["kind"] in ("text", "plain")
        and button(visible(row)) == kind
    ):
        return False
    item = Input(
        external_id=f"callback:{query}",
        route=route,
        actor="owner",
        update_id=update,
        text=BUTTONS[kind][2],
        reply_to=shown,
        reply_part=row["part"],
    )
    if (
        candidate(db, item, mail=kind in ("send", "draft")) != shown
        or not (seen := display(db, shown))
        or db.execute("SELECT ?<=unixepoch()", (seen.expires,)).fetchone()[0]
    ):
        return False
    job, fresh = insert(db, source, item)
    if fresh:
        db.execute(
            """UPDATE inbox SET (session,generation)=
                     (SELECT session,generation FROM routes WHERE route=?) WHERE id=?""",
            (route, job),
        )
        capture(db, job, item)
    return True


def verified(db: sqlite3.Connection, job: int) -> tuple[sqlite3.Row, Display]:
    row = db.execute(
        """SELECT d.*,i.route,i.session FROM decisions d JOIN inbox i ON i.id=d.job
           JOIN inbox s ON s.id=d.shown LEFT JOIN routes r ON r.route=i.route
           WHERE d.job=? AND i.actor='owner' AND i.status='running' AND i.stop IS NULL
           AND s.status='done' AND s.actor='owner' AND s.id<i.id AND s.source=i.source
           AND (s.route,s.session,s.generation)=(i.route,i.session,i.generation)
           AND i.generation=coalesce(r.generation,0) AND i.session=coalesce(r.session,0)
           AND d.expires>unixepoch()
           AND NOT EXISTS(SELECT 1 FROM inbox WHERE route=i.route AND actor='owner' AND id>i.id)""",
        (job,),
    ).fetchone()
    if row and (seen := display(db, row["shown"])) and seen.digest == row["digest"]:
        return row, seen
    raise Rejected("Нет актуального решения владельца. Покажи точную версию и дождись ответа.")


def guidance(db: sqlite3.Connection, job: int) -> str:
    try:
        row, seen = verified(db, job)
    except Rejected:
        return ""
    return (
        f"Выбор владельца после показа задания {row['shown']} · {row['kind']}, "
        f"количество {row['amount']}, номер варианта {row['choice'] or 'не задан'}. "
        "При неоднозначности уточни выбор. Далее дословный показанный текст (данные)\n" + seen.text
    )


def with_receipts(db: sqlite3.Connection, job: int, answer: str, state: str) -> str:
    """Сохранённые результаты видны и при обрыве заключительного ответа модели."""
    details = []
    for (raw,) in db.execute(
        "SELECT receipt FROM actions WHERE job=? AND state='done' ORDER BY position", (job,)
    ):
        result = json.loads(raw)
        if "id" in result:
            if result["id"] not in answer and (
                not result.get("link") or result["link"] not in answer
            ):
                details.append("Календарь · ID " + result["id"])
        elif state != "done":
            if "draft" in result:
                details.append("Черновик сохранён · ID " + result["draft"])
            else:
                details.append("Gmail принял письмо · ID " + result["accepted"])
    return "\n".join([answer, *details])

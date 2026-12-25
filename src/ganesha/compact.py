"""Адреса уже показанных групп. Оригиналы остаются в turns и calls."""

import json
import sqlite3
from collections.abc import Sequence
from typing import ClassVar, Literal

from pydantic import Field
from pydantic_ai.messages import ToolCallPart

from .recall import Data, text
from .tools import Context, ToolFailure, TransactionTool
from .turns import arguments


def current(db: sqlite3.Connection, ctx: Context) -> sqlite3.Row:
    row: sqlite3.Row | None = db.execute(
        """SELECT v.* FROM context_views v JOIN inbox i ON i.id=v.job
           WHERE v.job=? AND v.reply=? AND v.state='done' AND i.actor IN ('owner','background','schedule')""",
        (ctx.job, ctx.turn),
    ).fetchone()
    if not row:
        raise ToolFailure("Нет подтверждённого представления этой работы.")
    return row


class EnableTools(TransactionTool):
    """Добавить схемы из текущего каталога в последующие запросы этой задачи. Имена в names."""

    name = "enable_tools"
    effect: ClassVar[Literal["read", "write"]] = "read"
    names: list[str] = Field(min_length=1, max_length=50)

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        tools = json.loads(current(db, ctx)["tools"])
        if set(self.names) - set(tools["allowed"]):
            raise ToolFailure("Нет таких разрешённых действий. Сверь имена в каталоге.")
        return text({"enabled": self.names})


# Что вызывали, чтобы модель могла решить, открывать ли оригинал.
SHOWN = ("skill", "name", "path", "address", "url", "query", "command", "source", "number")


def brief(call: ToolCallPart) -> str:
    args = arguments(call)
    keys = [k for k in SHOWN if k in args] or list(args)
    # Без имён параметров: указатель стоит в тесном окне тоже.
    values = " ".join(" ".join(str(args[k]).split())[:80] for k in keys[:2])
    return f"{call.tool_name} {values}".strip()


def pointer(group: int, note: str = "", calls: Sequence[ToolCallPart] = ()) -> str:
    done = "; ".join(map(brief, calls))[:300]
    link = f"Группа {group}{' · ' + done if done else ''} · compact_context restore [{group}]"
    return f"{link}\nМоя заметка о результатах (данные)\n{note}" if note else link


def inventory(view: sqlite3.Row) -> dict[str, Data]:
    entries: dict[str, Data] = json.loads(view["groups_json"])
    # Квитанция относится к ответу, который и запросил осмотр. При отправке
    # его входа новая группа ещё не имела такого подтверждения.
    for info in entries.values():
        if info["native"] and info["form"] == "full":
            info["protected"] = False
    return entries


class CompactContext(TransactionTool):
    """inspect показывает группы. fold: groups, note с фактами и reason, можно без inspect. Действует всю беседу. restore вернёт оригиналы как данные без запуска инструментов."""

    name = "compact_context"
    effect: ClassVar[Literal["read", "write"]] = "read"
    action: Literal["inspect", "fold", "restore"] = "inspect"
    revision: int | None = Field(default=None, gt=0)
    groups: list[int] = Field(default_factory=list, max_length=100)
    note: str = Field(default="", max_length=8000)
    reason: str = Field(default="", max_length=500)
    offset: int = Field(default=0, ge=0)

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        view = current(db, ctx)
        entries = inventory(view)
        if self.action == "inspect":
            items = [
                {
                    "group": int(k),
                    **{field: v[field] for field in ("job", "names", "protected", "form", "bytes")},
                }
                for k, v in list(entries.items())[self.offset : self.offset + 40]
            ]
            return text({"revision": view["id"], "total": len(entries), "groups": items})
        keys = [str(n) for n in self.groups]
        if not keys or len(set(keys)) != len(keys) or not entries.keys() >= set(keys):
            raise ToolFailure("Выбери разные номера из этой беседы через inspect.")
        if self.action == "restore":
            return text({"restore": self.groups})
        if not self.note.strip() or not self.reason.strip():
            raise ToolFailure("Сохрани существенные факты и основание замены.")
        # Без осмотра сверяемся с тем видом, в ответ на который пришёл вызов.
        old = db.execute(
            """SELECT groups_json FROM context_views
               WHERE id=?1 AND job IN
                  (SELECT id FROM inbox WHERE task=(SELECT task FROM inbox WHERE id=?2))
                  AND model=?3 AND state='done' """,
            (self.revision, ctx.job, view["model"]),
        ).fetchone()
        previous = inventory(old) if old else entries if self.revision is None else {}
        if any(
            previous.get(k) != entries[k] or entries[k]["form"] != "full" or entries[k]["protected"]
            for k in keys
        ):
            raise ToolFailure("Группы защищены или вид изменился. Повтори inspect.")
        for (result,) in db.execute(
            "SELECT result FROM calls WHERE turn=? AND name='compact_context' AND state='done'",
            (ctx.turn,),
        ):
            if set(keys).intersection(json.loads(result).get("fold", {})):
                raise ToolFailure("В этом ответе группа уже выбрана.")
        notes = {
            n: pointer(n, self.note if i == 0 else f"См. заметку к группе {self.groups[0]}")
            for i, n in enumerate(self.groups)
        }
        # Сравниваем с содержательным объёмом, без служебных полей провайдера.
        if sum(len(text(v).encode()) for v in notes.values()) >= sum(
            entries[k]["bytes"] for k in keys
        ):
            raise ToolFailure("Заметка с адресами восстановления не помещается на место группы.")
        return text({"fold": notes})


def choices(
    db: sqlite3.Connection, task: int, previous: Data
) -> tuple[set[str], dict[int, str], set[int], set[int]]:
    """Схемы действуют в задании, свёртка — во всей беседе, restore — в следующем запросе."""
    enabled: set[str] = set()
    notes: dict[int, str] = {}
    restore: set[int] = set()
    proposed: set[int] = set()
    room = db.execute(
        "SELECT route,session,actor,id FROM inbox WHERE task=? ORDER BY id DESC LIMIT 1", (task,)
    ).fetchone()
    if not room:
        return enabled, notes, restore, proposed
    # Принятая свёртка есть в последнем подтверждённом виде беседы. Заметка,
    # отвергнутая сравнением размера, там осталась полной и не оживает.
    last = db.execute(
        """SELECT v.groups_json FROM context_views v JOIN inbox i ON i.id=v.job
           WHERE i.route=? AND i.session=? AND i.actor=? AND i.id<=? AND v.state='done'
           ORDER BY v.id DESC LIMIT 1""",
        tuple(room),
    ).fetchone()
    shown = json.loads(last[0]) if last else {}
    for name, value, own, latest in db.execute(
        # У стёртых ответов problem заполнен, а result пуст.
        """SELECT c.name,c.result,i.task=?5,t.id=(SELECT max(t2.id) FROM turns t2
                JOIN inbox i2 ON i2.id=t2.job WHERE i2.task=?5 AND t2.problem IS NULL)
            FROM calls c JOIN turns t ON t.id=c.turn JOIN inbox i ON t.job=i.id
            WHERE i.route=?1 AND i.session=?2 AND i.actor=?3 AND i.id<=?4
              AND i.status!='forgotten' AND t.problem IS NULL
              AND c.name IN ('compact_context','enable_tools') AND c.state='done'
            ORDER BY t.id,c.ordinal""",
        (*room, task),
    ):
        data = json.loads(value)
        if name == "enable_tools":
            if own:
                enabled.update(data["enabled"])
        else:
            for k, v in data.get("fold", {}).items():
                if latest or shown.get(k, {}).get("form") == "note":
                    notes[int(k)] = v
                    if latest:
                        proposed.add(int(k))
            if latest:
                restore.update(data.get("restore", []))
    return enabled, notes, restore, proposed

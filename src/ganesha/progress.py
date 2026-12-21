"""Одна строка на поручение. Показываем факты из журнала без аргументов и мыслей."""

import math
import sqlite3
import time
from dataclasses import dataclass

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from .inbox import Input, insert
from .work import finish

SHOW_AFTER = 4
EDIT_INTERVAL = 2
LIFETIME = 86400

STEPS = {
    "connect_mcp": ("Проверяю подключение MCP", "Подключение MCP"),
    "manage_mcp": ("Меняю доступ к MCP", "Управление MCP"),
    "mcp_info": ("Проверяю серверы MCP", "Серверы MCP"),
    "read_skill": ("Читаю навык", "Инструкция навыка"),
    "run_skill_script": ("Проверяю результат навыка", "Скрипт навыка"),
    "skill_info": ("Сверяю версии навыка", "Версии навыка"),
    "install_skill": ("Проверяю и адаптирую навык", "Проверка и установка навыка"),
    "change_skill": ("Меняю настройку навыка", "Управление навыком"),
    "read_memory": ("Возвращаюсь к записи", "Чтение памяти"),
    "search_memory": ("Ищу в памяти", "Поиск в памяти"),
    "write_memory": ("Обновляю заметку", "Запись в память"),
    "chronicle": ("Дополняю хронику", "Хроника"),
    "search": ("Ищу источники", "Поиск"),
    "extract": ("Читаю страницы", "Чтение страниц"),
    "research_python": ("Сверяю материалы", "Обработка материалов"),
    "open_source": ("Проверяю источник", "Источник"),
    "browse": ("Открываю браузер", "Просмотр страницы"),
    "read_page": ("Читаю страницу", "Чтение страницы"),
    "open_media": ("Открываю вложение", "Вложение"),
    "remember_voice": ("Сохраняю заметку", "Заметка о голосе"),
    "generate_image": ("Создаю изображение", "Генерация изображения"),
    "read_file": ("Читаю файл", "Чтение файла"),
    "write_file": ("Записываю файл", "Запись файла"),
    "attach_file": ("Готовлю вложение", "Подготовка вложения"),
    "shell": ("Выполняю команду", "Команда"),
    "gmail": ("Проверяю переписку", "Почта"),
    "google_calendar": ("Сверяю расписание", "Календарь"),
    "google_accounts": ("Проверяю доступ", "Доступ Google"),
    "preview_event": ("Сверяю изменение календаря", "Сводка события"),
    "apply_event": ("Проверяю запись календаря", "Изменение календаря"),
    "apply_mail": ("Проверяю согласованное письмо", "Письмо"),
    "connect_google": ("Готовлю вход в Google", "Подключение Google"),
}
OUTCOMES = {
    "started": "в работе",
    "done": "готово",
    "unknown": "нужна сверка",
    "failed": "ошибка",
    "rejected": "отклонено",
    "denied": "недоступно",
    "cancelled": "отменено",
}
FINISHED = {
    "done": "Ответ готов",
    "uncertain": "Нужна сверка",
    "resolved": "Результат сверен",
    "failed": "Работа остановлена",
}


@dataclass(frozen=True)
class Card:
    job: int
    task: int
    text: str
    message_id: int | None

    def button(self) -> InlineKeyboardMarkup:
        button = InlineKeyboardButton(text="Подробнее", callback_data=f"progress:{self.task}")
        return InlineKeyboardMarkup(inline_keyboard=[[button]])


def titles(name: str) -> tuple[str, str]:
    if name.startswith("mcp__"):
        server = name.split("__")[1]
        return f"Запрашиваю MCP {server}", f"MCP {server}"
    return STEPS.get(name, ("Выполняю действие", "Действие"))


def steps(db: sqlite3.Connection, task: int) -> list[sqlite3.Row]:
    return db.execute(
        """SELECT c.name, c.state,
             c.reused AS previous
           FROM inbox i JOIN turns t ON t.job=i.id JOIN calls c ON c.turn=t.id
           WHERE i.task=? AND c.state!='pending' ORDER BY c.turn DESC,c.ordinal DESC LIMIT 5""",
        (task,),
    ).fetchall()


def line(db: sqlite3.Connection, task: int) -> tuple[str, bool]:
    row = db.execute(
        """SELECT status,stop FROM inbox WHERE task=? AND actor='owner'
           ORDER BY id DESC LIMIT 1""",
        (task,),
    ).fetchone()
    if row["stop"] or row["status"] not in ("queued", "running"):
        return FINISHED.get(row["status"], "Работа остановлена"), True
    calls = steps(db, task)
    if not calls:
        return "Обдумываю ответ…", False
    last = calls[0]
    if last["name"] in ("extract", "read_page", "research_python", "browse"):
        summary = db.execute(
            """SELECT count(*) FILTER (WHERE json_extract(s.data,'$.error') IS NULL),
                    count(*) FROM sources s JOIN web w ON w.id=s.request
                JOIN inbox i ON i.id=w.job WHERE i.task=? AND w.operation!='search' AND w.state='done'""",
            (task,),
        ).fetchone()
        if summary[1]:
            return f"Сверил {summary[0]} из {summary[1]} страниц…", False
    if last["state"] == "started":
        return titles(last["name"])[0] + "…", False
    name = titles(last["name"])[1]
    result = "прежний результат" if last["previous"] else OUTCOMES[last["state"]]
    return f"{name} · {result} · Готовлю ответ…", False


def take_card(db: sqlite3.Connection, route: str) -> Card | int | None:
    """Вызывается отправителем после обычной очереди. У карточки своя квитанция."""
    now = time.time()
    row = db.execute(
        """SELECT o.*,i.task FROM outbox o JOIN inbox i ON i.id=o.job
           WHERE o.route=? AND (o.kind='progress' AND o.state IN ('sent','pending') OR o.kind='summary' AND o.state='pending')
           ORDER BY job LIMIT 1""",
        (route,),
    ).fetchone()
    if not row:
        current = db.execute(
            """SELECT i.task,i.session,i.generation,first.received FROM inbox i
               JOIN inbox first ON i.task=first.id JOIN routes r ON r.route=i.route
               WHERE i.route=? AND i.status='running' AND i.actor='owner'
                 AND i.stop IS NULL AND i.generation=r.generation""",
            (route,),
        ).fetchone()
        if not current:
            return None
        delay = float(current["received"]) + SHOW_AFTER - now
        if delay > 0:
            return math.ceil(delay)
        task = current["task"]
        job, fresh = insert(
            db, "progress", Input(external_id=str(task), route=route, actor="control", text="")
        )
        if not fresh:
            return None
        db.execute(
            "UPDATE inbox SET task=?,session=?,generation=?,status='done' WHERE id=?",
            (task, current["session"], current["generation"], job),
        )
        db.execute(
            "INSERT INTO outbox(job,part,route,body,kind) VALUES (?,0,?,'','progress')",
            (job, route),
        )
        message_id = None
    else:
        task, job = row["task"], row["job"]
        message_id = int(row["message_id"]) if row["message_id"] else None
    body, final = line(db, task)
    if row:
        if final and message_id is None:
            db.execute("UPDATE outbox SET state='cancelled' WHERE job=?", (job,))
            return 0
        if row["state"] == "sent" and row["body"] == body and not final:
            return None
        if row["retry_at"] > now:
            return math.ceil(float(row["retry_at"]) - now)
    db.execute(
        "UPDATE outbox SET state='sending',body=?,kind=? WHERE job=?",
        (body, "summary" if final else "progress", job),
    )
    return Card(job, task, body, message_id)


def details(db: sqlite3.Connection, route: str, message: int, data: str) -> str:
    row = db.execute(
        """SELECT i.task FROM outbox o JOIN inbox i ON i.id=o.job JOIN routes r ON r.route=o.route
           WHERE o.route=? AND o.message_id=? AND o.kind IN ('progress','summary')
           AND i.generation=r.generation AND i.received>=unixepoch()-?""",
        (route, str(message), LIFETIME),
    ).fetchone()
    if not row or data != f"progress:{row['task']}":
        return "Кнопка устарела."
    task = row["task"]
    calls = steps(db, task)
    lines = [f"Задание {task}"]
    for call in reversed(calls):
        result = "без повтора" if call["previous"] else OUTCOMES[call["state"]]
        lines.append(f"{titles(call['name'])[1]} · {result}")
    if not calls:
        lines.append("Вызовов инструментов пока нет.")
    return "\n".join(lines)[:200]


def save_click(
    db: sqlite3.Connection,
    source: str,
    route: str,
    update: int,
    query: str,
    message: int,
    data: str,
) -> None:
    job, fresh = insert(
        db,
        source,
        Input(
            external_id=f"callback:{query}",
            route=route,
            actor="control",
            text=data,
            update_id=update,
        ),
    )
    if fresh:
        finish(db, job, "done")
        db.execute("UPDATE inbox SET answer=? WHERE id=?", (details(db, route, message, data), job))

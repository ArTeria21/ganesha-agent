"""Лента последних действий из журнала вызовов."""

import math
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai.messages import ModelResponse

from .captions import command, file_label, page_label
from .inbox import Input, insert
from .recall import access, source_record
from .receipts import Incomplete, incomplete
from .tools import ToolFailure
from .turns import arguments, decode
from .work import TIMEOUT, finish

SHOW_AFTER = 4
EDIT_INTERVAL = 2
HEARTBEAT = 15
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
    "compact_context": ("Пересобираю контекст", "Работа с контекстом"),
    "enable_tools": ("Выбираю инструменты", "Выбор инструментов"),
    "scheduled_jobs": ("Проверяю задания", "Список заданий"),
    "schedule_job": ("Меняю расписание", "Расписание заданий"),
    "start_coding": ("Передаю задачу разработчику", "Запуск разработки"),
    "coding_status": ("Проверяю ход разработки", "Статус разработки"),
    "coding_control": ("Управляю разработкой", "Управление разработкой"),
    "improve_ganesha": ("Готовлю поручение на правку", "Поручение на правку"),
    "a2a_task": ("Проверяю задачу A2A", "Задача A2A"),
    "a2a_action": ("Обращаюсь к агенту A2A", "Запрос A2A"),
    "search": ("Ищу в интернете", "Поиск в интернете"),
    "search_papers": ("Ищу научные статьи", "Поиск статей"),
    "extract": ("Читаю страницы", "Чтение страниц"),
    "research_python": ("Обрабатываю материалы в Python", "Выполнение Python"),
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
    "uncertain": "⚠️ Исход неизвестен · нужна сверка",
    "resolved": "Результат сверен",
    "failed": "❌ Не удалось завершить",
    "cancelled": "⏹ Работа остановлена",
    "superseded": "Остановлено после уточнения",
}


@dataclass(frozen=True)
class Card:
    job: int
    task: int
    text: str
    message_id: int | None
    buttons: tuple[tuple[str, str], ...] = ()


def titles(name: str) -> tuple[str, str]:
    if name.startswith("mcp__"):
        return "Запрашиваю MCP", "Запрос MCP"
    return STEPS.get(name, ("Выполняю действие", "Действие"))


@dataclass(frozen=True)
class Step:
    key: tuple[int, int, int]
    text: str
    active: bool = False
    problem: bool = False


def steps(db: sqlite3.Connection, task: int) -> list[sqlite3.Row]:
    return db.execute(
        """SELECT c.turn,c.ordinal,c.name,c.state,c.reused AS previous,t.job,
                  substr(c.result,1,80) AS receipt,c.call_id
           FROM inbox i JOIN turns t ON t.job=i.id JOIN calls c ON c.turn=t.id
           WHERE i.task=? AND i.actor='owner' AND i.status!='forgotten' AND c.state!='pending'
           ORDER BY c.state='started' DESC,c.turn DESC,c.ordinal DESC LIMIT 16""",
        (task,),
    ).fetchall()


def parameters(
    db: sqlite3.Connection, row: sqlite3.Row, cache: dict[int, ModelResponse]
) -> dict[str, Any]:
    turn = row["turn"]
    if turn not in cache:
        cache[turn] = decode(
            db.execute("SELECT response,digest FROM turns WHERE id=?", (turn,)).fetchone()
        )
    call = cache[turn].tool_calls[row["ordinal"]]
    if call.tool_name != row["name"] or call.tool_call_id != row["call_id"]:
        return {}
    return arguments(call)


def shell_status(state: str, receipt: str, label: str) -> str:
    if state == "started":
        return f"⏳ {label}"
    if state in ("rejected", "denied", "cancelled") or (
        state == "failed" and receipt.startswith("Проверьте параметры")
    ):
        return f"⏭ {label} · без запуска"
    if state == "unknown" and receipt.startswith(TIMEOUT):
        return f"⚠️ {label} · тайм-аут, исход неизвестен"
    match = re.match(r"exit=(-?[0-9]{1,3})(?:\n|$)", receipt)
    if state in ("done", "failed") and match:
        code = int(match[1])
        return f"{'❌' if code else '✅'} {label} · код {code}"
    return f"⚠️ {label} · исход неизвестен"


def pages(db: sqlite3.Connection, row: sqlite3.Row) -> list[Step]:
    """По одной строке на поиск или полученную страницу, в том числе внутри Python."""
    turn, index = row["turn"], row["ordinal"]
    records = db.execute(
        """SELECT w.id,w.operation,w.state,w.found,w.sent_keys='[]' AS cached,
                  s.id AS source,json_extract(s.data,'$.url') AS url,
                  json_extract(s.data,'$.title') AS title,json_extract(s.data,'$.format') AS format,
                  json_type(s.data,'$.error') IS NOT NULL AS error
           FROM web w LEFT JOIN json_each(CASE WHEN w.operation IN ('extract','read_page','browse')
               AND w.state='done' THEN w.refs END) r ON NOT json_extract(r.value,'$.duplicate')
           LEFT JOIN sources s ON s.id=json_extract(r.value,'$.source')
           WHERE w.turn=? AND w.ordinal=? AND w.job=? AND (w.state='done' OR ?)
           ORDER BY w.state='started' DESC,w.id DESC,r.key DESC LIMIT 5""",
        (turn, index, row["job"], row["name"] == "research_python"),
    )
    history = []
    for visit in records:
        # Отрицательный номер обращения не пересекается с номерами источников.
        key = (turn, index, -visit["id"])
        operation, state = visit["operation"], visit["state"]
        current, noun = titles("search_papers" if operation == "papers" else operation)
        if state == "started" and row["state"] == "started":
            history.append(Step(key, f"⏳ {current}", active=True))
        elif state != "done":
            reason = "запрос отклонён" if state == "rejected" else "исход неизвестен"
            history.append(Step(key, f"⚠️ {noun} · {reason}", problem=True))
        elif operation in ("search", "papers") and type(visit["found"]) is int:
            cached = " · из кэша" if visit["cached"] else ""
            history.append(Step(key, f"🔎 {noun} · результатов {visit['found']}{cached}"))
        elif visit["source"]:
            label = page_label(visit["url"], visit["title"])
            prefix = "✅ Выдержки · " if visit["format"] == "excerpts" else "✅ Прочитал "
            error = bool(visit["error"])
            text = ("⚠️ Не открыл " if error else prefix) + label
            history.append(Step((turn, index, visit["source"]), text, problem=error))
    return history


def describe(
    db: sqlite3.Connection, row: sqlite3.Row, cache: dict[int, ModelResponse], terminal: bool
) -> list[Step]:
    name, state = row["name"], row["state"]
    key = (row["turn"], row["ordinal"], 0)
    live, done = state == "started", state == "done"
    current, noun = titles(name)
    if row["previous"]:
        return [Step(key, f"↪ {noun} · прежний результат, без повтора")]
    receipt = row["receipt"] or ""
    history: list[Step] = []
    if name == "research_python" or (
        done and name in ("search", "search_papers", "extract", "read_page", "browse")
    ):
        history = pages(db, row)
        if name != "research_python" and history:
            return history
    if live and name == "search":
        queries = parameters(db, row, cache).get("search_queries")
        if isinstance(queries, list):
            current += f" · запросов {len(queries)}"
    if live and name == "search_papers":
        provider = parameters(db, row, cache).get("provider", "arxiv")
        if provider in ("arxiv", "crossref"):
            current += " · arXiv" if provider == "arxiv" else " · Crossref"
    if done and name == "read_skill" and parameters(db, row, cache).get("skill") == "research":
        noun = "Чтение навыка research"
    if name in (
        "shell",
        "read_file",
        "write_file",
        "open_source",
        "read_page",
        "browse",
        "extract",
    ):
        args = parameters(db, row, cache)
        if name == "shell":
            label = command(args.get("command"), terminal=terminal)
            return [Step(key, shell_status(state, receipt, label), live, not (live or done))]
        writing = name == "write_file"
        if name in ("read_file", "write_file"):
            label = file_label(args, writing and live)
        elif name == "open_source":
            number = args.get("source")
            label = "источник"
            if type(number) is int and 0 < number < 2**63:
                _, page = source_record(db, number, access(db, row["job"]))
                label = page_label(page.get("url"), page.get("title"))
                part = {
                    "abstract": "аннотацию",
                    "metadata": "описание статьи",
                    "excerpts": "выдержки",
                }.get(page.get("format", ""))
                if part:
                    label = part if label == "страницу" else f"{part} · {label}"
        else:
            urls = args.get("urls")
            label = page_label(
                urls[0] if isinstance(urls, list) and len(urls) == 1 else args.get("url")
            )
            if name == "extract" and label == "страницу":
                label = "страницы"
        if live:
            return [Step(key, ("✍️ Пишу " if writing else "📖 Читаю ") + label, True)]
        if done and not receipt.startswith("Файл больше 64 КиБ"):
            return [Step(key, ("✅ Записал " if writing else "✅ Прочитал ") + label)]
        if state == "failed" or done:
            return [
                Step(key, ("⚠️ Не записал " if writing else "⚠️ Не открыл ") + label, problem=True)
            ]
    if live:
        text = f"⏳ {current}"
    elif done:
        text = f"✅ {noun} · готово"
    else:
        text = f"⚠️ {noun} · {OUTCOMES.get(state, 'исход неизвестен')}"
    return [Step(key, text, live, not (live or done)), *history]


@dataclass(frozen=True)
class Feed:
    items: list[Step]
    status: str
    final: bool
    elapsed: int
    delivery: Incomplete | None = None

    def card(self) -> str:
        # В начале списка текущие шаги, затем результаты от новых к старым.
        recent: list[Step] = []
        counts: dict[str, int] = {}
        for step in self.items:
            counts[step.text] = counts.get(step.text, 0) + 1
            if counts[step.text] == 1:
                recent.append(step)
        problem = next((s for s in recent if s.problem), None)
        visible = recent[:4]
        if problem and problem not in visible:
            visible[-1] = problem
        lines = [
            s.text + (f" ×{counts[s.text]}" if counts[s.text] > 1 else "")
            for s in reversed(visible)
        ]
        if self.final:
            lines.append(f"{self.status} · {self.elapsed} с")
        else:
            status = self.status or ("💭 Готовлю ответ" if not lines else "")
            if self.elapsed >= HEARTBEAT:
                elapsed = self.elapsed - self.elapsed % HEARTBEAT
                status = " · ".join(filter(None, (status, f"⏱ С начала запроса ≥{elapsed} с")))
            if status:
                lines.append(status)
        return "\n".join(lines)


def feed(db: sqlite3.Connection, task: int, *, terminal: bool = False) -> Feed:
    row = db.execute(
        """SELECT i.id,i.status,i.stop,first.received FROM inbox i JOIN inbox first ON first.id=i.task
           WHERE i.task=? AND i.actor='owner' AND i.status!='forgotten'
           ORDER BY (i.status IN ('running','queued')) DESC,i.id DESC LIMIT 1""",
        (task,),
    ).fetchone()
    if not row:
        return Feed([], "Данные недоступны", True, 0)
    items: list[Step] = []
    cache: dict[int, ModelResponse] = {}
    for call in steps(db, task):
        try:
            items.extend(describe(db, call, cache, terminal))
        except (ValueError, TypeError, KeyError, IndexError, RecursionError, ToolFailure):
            # Старая или недоступная запись не должна мешать доставке ответа.
            items.append(Step((call["turn"], call["ordinal"], 0), "ℹ️ Подробности недоступны"))
    views = [
        r[0]
        for r in db.execute(
            "SELECT state FROM context_views WHERE job=? ORDER BY id DESC LIMIT 2", (row["id"],)
        )
    ]
    state = row["status"]
    final = state not in ("queued", "running")
    delivery = None
    if final:
        if views and views[0] in ("failed", "size", "unfit"):
            items.insert(0, Step((0, row["id"], 0), "⚠️ Модель не вернула ответ", problem=True))
        elif not items and views[:1] == ["done"]:
            items.append(Step((0, row["id"], 0), "✅ Получил ответ модели"))
        status = FINISHED.get(state, "Работа остановлена")
        if state in ("uncertain", "failed"):
            status += f" · задание №{row['id']}"
        if state in ("done", "failed") and (delivery := incomplete(db, row["id"])):
            prefix = "" if state == "done" else status + "\n"
            status = prefix + f"№{row['id']} · {delivery.status(prompt=not terminal)}"
    elif row["stop"]:
        status = "⏸ Остановка запрошена · жду завершения шага"
    elif state == "queued":
        status = "⏳ В очереди"
    elif views[:1] == ["size"]:
        status = "📐 Модель отклонила размер запроса"
    elif views == ["sending", "size"]:
        status = "🔄 Повтор с меньшим запросом · жду ответа модели"
    elif any(s.active for s in items):
        status = ""
    else:
        waiting = views[:1] == ["sending"]
        status = "💭 Готовлю ответ" if items else "⏳ Обрабатываю запрос"
        if waiting:
            status = "⏳ Жду ответа модели"
        if items and items[0].key[2] > 0:
            turn, index, _ = items[0].key
            summary = db.execute(
                """SELECT sum(found),sum((SELECT count(*) FROM json_each(w.refs) r
                       WHERE NOT json_extract(r.value,'$.duplicate')))
                   FROM web w WHERE w.turn=? AND w.ordinal=?
                     AND w.job=(SELECT job FROM turns WHERE id=w.turn)
                     AND w.state='done' AND w.operation IN ('extract','read_page','browse')""",
                (turn, index),
            ).fetchone()
            if summary[1]:
                next_step = "жду ответа модели" if waiting else "готовлю ответ"
                status = f"📚 Получено {summary[0]} из {summary[1]} · {next_step}"
        if waiting:
            requests = db.execute(
                "SELECT count(*) FROM context_views WHERE job=?", (row["id"],)
            ).fetchone()[0]
            status += f" · запрос №{requests}"
        elif not views:
            media = db.execute(
                """SELECT count(*) FILTER (WHERE m.artifact IS NULL),
                          count(*) FILTER (WHERE m.mode='stt' AND c.state='reserved')
                   FROM media m JOIN inbox i ON i.id=m.job LEFT JOIN costs c ON c.id=m.charge
                   WHERE i.task=? AND i.actor='owner' AND i.status!='forgotten'""",
                (task,),
            ).fetchone()
            if media[1]:
                status = "🎙 Жду расшифровку голосового"
            elif media[0]:
                status = "⏳ Готовлю вложения"
    # Сверка относится к конкретному вызову, даже если уточнение уже отменено
    # или вызов выпал из окна недавних действий.
    unknown = db.execute(
        """SELECT i.id FROM inbox i WHERE i.task=? AND i.actor='owner' AND i.status!='forgotten'
           AND (i.status='uncertain' OR EXISTS (
               SELECT 1 FROM turns t JOIN calls c ON c.turn=t.id
               WHERE t.job=i.id AND c.state='unknown' AND c.resolution IS NULL))
           ORDER BY i.id LIMIT 1""",
        (task,),
    ).fetchone()
    if unknown:
        warning = f"{FINISHED['uncertain']} · задание №{unknown[0]}"
        if terminal:
            warning = f"⚠️ №{unknown[0]} · нужна сверка · исход неизвестен"
        if final:
            status = warning + ("\n" + status if delivery else "")
        else:
            status = " · ".join(filter(None, (status, warning)))
    return Feed(items, status, final, max(0, int(time.time() - row["received"])), delivery)


def line(db: sqlite3.Connection, task: int) -> tuple[str, bool]:
    snapshot = feed(db, task)
    return snapshot.card(), snapshot.final


def create_card(db: sqlite3.Connection, route: str, current: sqlite3.Row) -> int | None:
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
    return job


def interrupted(
    db: sqlite3.Connection, route: str, job: int | None = None, *, automatic: bool = False
) -> sqlite3.Row | None:
    """Без запроса показываем лишь свежий обрыв продолжения последнего ответа."""
    if automatic:
        last = db.execute(
            """SELECT i.id FROM inbox i JOIN routes r USING(route,session,generation)
               WHERE i.route=? AND i.actor='owner' ORDER BY i.id DESC LIMIT 1""",
            (route,),
        ).fetchone()
        if not last:
            return None
        job = last[0]
    selected = "i.id=?2" if job is not None else "?2 IS NULL"
    row: sqlite3.Row | None = db.execute(
        f"""SELECT i.id,i.task,i.session,i.generation FROM inbox i
           JOIN routes r USING(route,session,generation)
           JOIN outbox o ON o.job=i.id
           WHERE i.route=?1 AND i.actor='owner' AND i.status IN ('done','failed')
             AND (i.status='done' OR EXISTS (
                 SELECT 1 FROM outbox WHERE job=i.id AND kind='document'))
             AND {selected}
             AND o.part>=0 AND o.state IN ('failed','unknown')
             AND (NOT ?3 OR (o.part>0 AND o.kind IN ('text','plain','answer')
                  AND i.received>=unixepoch()-?4
                  AND NOT EXISTS (SELECT 1 FROM inbox WHERE source='progress'
                      AND external_id=CAST(i.task AS TEXT))))
           ORDER BY i.id DESC LIMIT 1""",
        (route, job, automatic, LIFETIME),
    ).fetchone()
    return row


def offer_delivery(db: sqlite3.Connection, job: int | None, *, route: str) -> str | None:
    """По явной команде показать сверку внизу темы или ответить, что мешает."""
    row = interrupted(db, route, job)
    if not row:
        return "В этой теме нет незавершённой доставки для сверки."
    if create_card(db, route, row):
        return None
    # Отзываем кнопки старого показа. Сохраняем ограничение Telegram при 429
    # и не перехватываем уже начатую отправку до её квитанции.
    changed = db.execute(
        """UPDATE outbox SET state='pending',message_id=NULL,delivered=NULL,markup=NULL,
                  retry_at=CASE WHEN state='pending' THEN retry_at ELSE 0 END
           WHERE job=(SELECT id FROM inbox WHERE source='progress' AND external_id=?
                      AND route=? AND status!='forgotten')
           AND state!='sending'""",
        (str(row["task"]), route),
    )
    if not changed.rowcount:
        return "Карточка обновляется. Если она не появилась, повторите /delivery."
    return None


def take_card(db: sqlite3.Connection, route: str) -> Card | int | None:
    """Вызывается отправителем после обычной очереди. У карточки своя квитанция."""
    now = time.time()
    row = db.execute(
        """SELECT o.*,i.task FROM outbox o JOIN inbox i ON i.id=o.job
           WHERE o.route=? AND i.status!='forgotten' AND (o.kind='progress' AND o.state IN ('sent','pending') OR o.kind='summary' AND o.state='pending')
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
        if current:
            delay = float(current["received"]) + SHOW_AFTER - now
            if delay > 0:
                return math.ceil(delay)
        else:
            current = interrupted(db, route, automatic=True)
            if not current:
                return None
        task = current["task"]
        job = create_card(db, route, current)
        if not job:
            return None
        message_id = None
    else:
        task, job = row["task"], row["job"]
        message_id = int(row["message_id"]) if row["message_id"] else None
    snapshot = feed(db, task)
    if row and row["kind"] == "summary":
        # Повторно проверяем исход и подписи. Из прошлой правки берём лишь длительность.
        duration = re.search(r" · ([0-9]{1,12}) с$", row["body"])
        if duration:
            snapshot = replace(snapshot, elapsed=int(duration[1]))
    body, final = snapshot.card(), snapshot.final
    partial = snapshot.delivery
    buttons: tuple[tuple[str, str], ...]
    if (
        partial
        and partial.state in ("unknown", "failed")
        and db.execute(
            """SELECT 1 FROM inbox i JOIN routes r USING(route,session,generation)
           WHERE i.id=? AND i.route=? AND (i.status='done' OR EXISTS (
           SELECT 1 FROM outbox WHERE job=i.id AND kind='document'))""",
            (partial.job, route),
        ).fetchone()
    ):
        # Новый показ даже той же части отзывает прежнее решение.
        token = f"delivery:{partial.job}:{partial.part}:{secrets.token_hex(8)}"
        buttons = (
            (("Получил", token + ":ok"), ("Не получил, дослать", token + ":miss"))
            if partial.state == "unknown"
            else (("Дослать", token + ":retry"),)
        )
    else:
        token, buttons = None, ()
    if final and message_id is None and not buttons:
        db.execute("UPDATE outbox SET state='cancelled' WHERE job=?", (job,))
        return 0
    if row:
        if row["state"] == "sent" and row["body"] == body and not final:
            # Изменение журнала разбудит отправителя и до ближайшей отметки.
            return HEARTBEAT - snapshot.elapsed % HEARTBEAT
        if row["retry_at"] > now:
            return math.ceil(float(row["retry_at"]) - now)
    db.execute(
        "UPDATE outbox SET state='sending',body=?,kind=?,markup=? WHERE job=?",
        (body, "summary" if final else "progress", token, job),
    )
    return Card(job, task, body, message_id, buttons)


def details(db: sqlite3.Connection, route: str, message: int, data: str) -> str:
    row = db.execute(
        """SELECT i.task FROM outbox o JOIN inbox i ON i.id=o.job JOIN routes r ON r.route=o.route
           WHERE o.route=? AND i.status!='forgotten' AND o.message_id=? AND o.kind IN ('progress','summary')
           AND i.generation=r.generation AND i.received>=unixepoch()-?""",
        (route, str(message), LIFETIME),
    ).fetchone()
    if not row or data != f"progress:{row['task']}":
        return "Кнопка устарела."
    task = row["task"]
    calls = steps(db, task)[:5]
    lines = [f"Задание {task}"]
    for call in reversed(calls):
        result = "без повтора" if call["previous"] else OUTCOMES.get(call["state"], "нужна сверка")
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
        if data.startswith("delivery:"):
            from .delivery import delivery_click

            answer = delivery_click(db, route, message, data)
        else:
            answer = details(db, route, message, data)
        db.execute("UPDATE inbox SET answer=? WHERE id=?", (answer, job))

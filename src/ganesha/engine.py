import asyncio
import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    SystemPromptPart,
    ToolCallPart,
    UserPromptPart,
)

from . import background, mcp_tools, research, skills, sources, tracing
from .config import Settings
from .context import appends, shell_guide, snapshot
from .context_request import ask
from .costs import Budget, Unavailable
from .db import Database
from .direct import Direct, Router
from .inbox import Input
from .media import Download, media_content, prepare_media, processing_speech
from .memory import MEMORY_TOOLS
from .tools import (
    LOCAL_TOOLS,
    Context,
    FileSource,
    Rejected,
    Tool,
    ToolFailure,
    TransactionTool,
    bind_source,
    folded,
)
from .turns import arguments, decode, problem
from .work import CONFIRMED, PREPARED, TIMEOUT, UNCERTAIN, active, claim, finish, settle

# Их журнал уже различает поручения и поправки по входу владельца.
JOURNALED = (
    CONFIRMED + PREPARED + ("coding_control", "start_coding", "improve_ganesha", "a2a_action")
)


def pending(db: sqlite3.Connection, job: int) -> tuple[int, int, str, list[ToolCallPart]] | None:
    row = db.execute(
        """SELECT t.*,c.ordinal,c.effect,c.name,c.call_id FROM turns t JOIN calls c ON t.id=c.turn
           WHERE t.job=? AND c.state='pending' ORDER BY t.id,c.ordinal LIMIT 1""",
        (job,),
    ).fetchone()
    if not row:
        return None
    group = decode(row).tool_calls
    call = group[row["ordinal"]]
    if (call.tool_call_id, call.tool_name) != (row["call_id"], row["name"]):
        raise ValueError("Вызов изменён")
    return row["id"], row["ordinal"], row["effect"], group


def following_actions(
    settings: Settings, tools: dict[str, type[Tool]], calls: list[ToolCallPart]
) -> list[str]:
    keys = []
    for call in calls:
        tool = tools.get(call.tool_name)
        if tool and tool.effect == "write" and tool.name not in JOURNALED:
            try:
                keys.append(tool.model_validate(arguments(call)).action_key(settings))
            except (ValueError, OSError, RuntimeError):
                continue  # Свою ошибку вызов получит в обычной очереди.
    return keys


def reuse(
    db: sqlite3.Connection, job: int, turn: int, action: str, following: list[str]
) -> tuple[str, str] | None:
    """Сверка владельца действует до конца поручения, остальные результаты — до новой записи."""
    # Повтор того же платного изображения до нового поручения не оплачиваем,
    # в том числе если ответ был получен, но декодировать файл не удалось.
    generated = db.execute(
        """SELECT c.state,c.result FROM calls c JOIN turns t ON t.id=c.turn
         JOIN inbox i ON i.id=t.job WHERE c.action=? AND c.name='generate_image'
         AND c.state IN ('done','failed') AND i.task=(SELECT task FROM inbox WHERE id=?) LIMIT 1""",
        (action, job),
    ).fetchone()
    if generated:
        return generated["state"], generated["result"]
    last = db.execute(
        """SELECT c.turn,t.job FROM calls c JOIN turns t ON t.id=c.turn
        JOIN inbox i ON i.id=t.job WHERE i.task=(SELECT task FROM inbox WHERE id=?)
        AND c.action IS NOT NULL AND (c.state IN ('done','failed') OR c.resolution='applied'
            OR (c.action=? AND c.resolution='absent'))
        ORDER BY (c.action=? AND c.resolution IS NOT NULL) DESC, c.turn DESC LIMIT 1""",
        (job, action, action),
    ).fetchone()
    if not last or last["turn"] == turn:
        return None
    if (
        last["job"] == job
        and not db.execute(
            """SELECT 1 FROM turns WHERE job=?1 AND id>=?2 AND id<?3
               AND (interrupted OR model!=(SELECT model FROM turns WHERE id=?3))""",
            (job, last["turn"], turn),
        ).fetchone()
    ):
        return None
    matches = db.execute(
        """SELECT state,result,resolution FROM calls WHERE turn=? AND action=?
           ORDER BY ordinal DESC""",
        (last["turn"], action),
    ).fetchall()
    if not matches:
        return None
    # Последний X соответствует последнему X, даже если остальные действия переставлены.
    old = matches[min(following.count(action), len(matches) - 1)]
    if old["resolution"] == "applied":
        return "done", "Владелец подтвердил выполнение. Вызов не повторялся."
    if old["resolution"] == "absent":
        return "rejected", "Действие не состоялось. Для повтора нужно отдельное поручение."
    note = "Вызов не повторялся. Ранее полученный результат, проверьте актуальность."
    return old["state"], f"{note}\n{old['result']}"


def begin(
    db: sqlite3.Connection,
    job: int,
    turn: int,
    index: int,
    action: str | None,
    following: list[str] | None = None,
) -> bool:
    if not active(db, job):
        return False
    if action:
        unknown = db.execute(
            """SELECT job FROM calls JOIN turns ON turns.id=calls.turn
            WHERE action=? AND state IN ('started','unknown') AND resolution IS NULL LIMIT 1""",
            (action,),
        ).fetchone()
        if unknown:
            finish(
                db, job, "failed", f"Повтор остановлен. Сначала сверьте задание {unknown['job']}."
            )
            return False
        if prior := reuse(db, job, turn, action, following or []):
            db.execute("UPDATE calls SET reused=1 WHERE turn=? AND ordinal=?", (turn, index))
            complete(db, job, turn, index, *prior)
            return False
    return bool(
        db.execute(
            """UPDATE calls SET state='started',action=? WHERE turn=? AND ordinal=? AND state='pending'
               AND turn IN (SELECT id FROM turns WHERE job=?)""",
            (action, turn, index, job),
        ).rowcount
    )


def shell_widened(db: sqlite3.Connection, settings: Settings, turn: int) -> bool:
    """У ожидавшей команды стало больше прав, чем при выборе моделью, или прежние неизвестны."""
    if settings.shell_isolated:
        return False
    row = db.execute(
        "SELECT json_extract(tools,'$.shell') FROM context_views WHERE reply=?", (turn,)
    ).fetchone()
    return not row or row[0] not in (settings.shell_mode, "local")


def complete(
    db: sqlite3.Connection,
    job: int,
    turn: int,
    index: int,
    state: str,
    result: str,
    source: FileSource | None = None,
) -> None:
    if (
        state == "failed"
        and db.execute(
            """SELECT 1 FROM calls WHERE turn=? AND ordinal=?
              AND name='a2a_action' AND action IS NOT NULL""",
            (turn, index),
        ).fetchone()
    ):
        state, result = "unknown", UNCERTAIN
    if (
        state != "done"
        and db.execute(
            "SELECT 1 FROM actions WHERE turn=? AND ordinal=? AND state='started'", (turn, index)
        ).fetchone()
    ):
        state, result = "unknown", UNCERTAIN
    requested, target = (source.requested, source.target) if source else (None, None)
    if requested and target is None:
        # При недоступном workspace не следуем через подменённый каталог.
        # Точная привязка link/../file важнее лексического имени. Последнее только для отзыва.
        for key in dict.fromkeys((requested, os.path.normpath(requested))):
            previous = db.execute(
                """SELECT c.target FROM calls c JOIN turns t ON t.id=c.turn
                   WHERE t.job=?1 AND c.target IS NOT NULL
                     AND (c.requested IN (?2,?3) OR c.target IN (?2,?3))
                   ORDER BY c.requested IN (?2,?3) DESC,c.turn DESC,c.ordinal DESC LIMIT 1""",
                (job, key, folded(key)),
            ).fetchone()
            if previous:
                target = previous[0]
                break
    db.execute(
        """UPDATE calls SET state=?,result=?,target=?,requested=?
           WHERE turn=? AND ordinal=? AND state IN ('started','pending')""",
        (state, result, target, requested, turn, index),
    )
    if state == "unknown":
        finish(db, job, "uncertain", UNCERTAIN)


def local_change(
    db: sqlite3.Connection,
    *,
    tool: TransactionTool,
    ctx: Context,
    turn: int,
    index: int,
    action: str | None,
    following: list[str],
) -> None:
    if not begin(db, ctx.job, turn, index, action, following):
        return
    db.execute("SAVEPOINT change")
    try:
        result = tool.apply(db, ctx)
        state = "done"
    except ToolFailure as exc:
        db.execute("ROLLBACK TO change")
        state, result = "rejected", str(exc)
    db.execute("RELEASE change")
    complete(db, ctx.job, turn, index, state, result)


async def invoke(
    ctx: Context,
    tools: dict[str, type[Tool]],
    turn: int,
    index: int,
    effect: str,
    group: list[ToolCallPart],
) -> None:
    on_success: list[Callable[[sqlite3.Connection], None]] = []
    call = group[index]
    implementation = tools.get(call.tool_name)
    state = "failed"
    source = None
    if implementation is None or implementation.effect != effect:
        state, result = "denied", "Инструмент недоступен"
    elif call.tool_name == "shell" and await ctx.store.run(
        lambda db: shell_widened(db, ctx.settings, turn)
    ):
        # Без ключа действия, иначе сверка повторов вернула бы этот отказ на новое решение.
        state = "rejected"
        result = (
            "Команда не запускалась. Она выбрана в другом или неизвестном режиме shell, "
            "сейчас прав больше. Решите заново, нужна ли она в этой среде."
        )
    else:
        params = arguments(call)
        if implementation.file_parameter:
            name = params.get(implementation.file_parameter)
            if isinstance(name, str):
                source = await asyncio.to_thread(bind_source, ctx.settings, name)
        try:
            tool = implementation.model_validate(params)
            tool._source = source
            action = (
                await asyncio.to_thread(tool.action_key, ctx.settings)
                if effect == "write" and tool.name not in JOURNALED
                else None
            )
        except ValidationError as error:
            result = "Проверьте параметры: " + ", ".join(
                ".".join(map(str, e["loc"])) for e in error.errors()
            )
        except (OSError, ValueError, RuntimeError) as exc:
            # Например, путь не удалось раскрыть даже для сверки с журналом.
            state = "rejected"
            result = f"Действие не начато ({type(exc).__name__}). Проверьте путь и параметры."
        else:
            following = (
                await asyncio.to_thread(following_actions, ctx.settings, tools, group[index + 1 :])
                if action and index + 1 < len(group)
                else []
            )
            if isinstance(tool, TransactionTool):
                await ctx.store.run(
                    partial(
                        local_change,
                        tool=tool,
                        ctx=replace(ctx, turn=turn, ordinal=index),
                        turn=turn,
                        index=index,
                        action=action,
                        following=following,
                    )
                )
                return
            if not await ctx.store.run(
                lambda db: begin(db, ctx.job, turn, index, action, following)
            ):
                return
            try:
                result = await tool.execute(
                    replace(ctx, turn=turn, ordinal=index, on_success=on_success)
                )
                state = "done"
            except asyncio.CancelledError:
                if action:
                    await ctx.store.run(
                        lambda db: complete(db, ctx.job, turn, index, "unknown", UNCERTAIN)
                    )
                raise
            except Budget:
                if ctx.message.actor == "background" and effect == "read":
                    await ctx.store.execute(
                        "UPDATE calls SET state='pending' WHERE turn=? AND ordinal=? AND state='started'",
                        turn,
                        index,
                    )
                raise
            except Rejected as exc:
                state, result = "rejected", str(exc)
            except ToolFailure as exc:
                result = str(exc)
            except Exception as exc:  # noqa: BLE001 — граница исполнения стороннего инструмента
                if action:
                    state, result = "unknown", UNCERTAIN
                    if call.tool_name == "shell" and isinstance(exc, TimeoutError):
                        result = TIMEOUT + " " + UNCERTAIN
                else:
                    result = f"Ошибка чтения ({type(exc).__name__})"

    def commit(db: sqlite3.Connection) -> None:
        if state == "done" and on_success:
            db.execute("SAVEPOINT change")
            try:
                for update in on_success:
                    update(db)
            except Rejected as exc:
                db.execute("ROLLBACK TO change")
                complete(db, ctx.job, turn, index, "rejected", str(exc))
                return
            finally:
                db.execute("RELEASE change")
        complete(db, ctx.job, turn, index, state, result, source)

    # Действие уже выполнено. Остановка не должна снять запись результата с очереди.
    await ctx.store.run(commit, durable=True)


@dataclass
class Engine:
    settings: Settings
    store: Database
    model: Direct | Router
    tools: tuple[type[Tool], ...] = (*LOCAL_TOOLS, *MEMORY_TOOLS)
    download: Download | None = None

    async def run(self, job: int) -> None:
        def take(db: sqlite3.Connection) -> tuple[str | None, bool]:
            before = db.total_changes
            payload = claim(db, job)
            return payload, db.total_changes != before

        payload, changed = await self.store.run(take)
        if payload is not None:
            await self.run_claimed(job, payload)
        elif changed:
            # Вытеснение ещё в очереди завершает реплику без запроса модели.
            async with tracing.message(self.store, job):
                pass

    async def run_claimed(self, job: int, payload: str) -> None:
        async with tracing.message(self.store, job):
            try:
                async with asyncio.TaskGroup() as group:
                    worker = group.create_task(self._execute(job, payload))
                    watch = group.create_task(self._watch(job, worker))
                    worker.add_done_callback(lambda _: watch.cancel())
            except* sqlite3.Error as failed:
                raise failed.exceptions[0] from None
            await self.store.run(lambda db: settle(db, job))

    async def _watch(self, job: int, worker: asyncio.Task[None]) -> None:
        while not worker.done():
            changed = self.store.changed
            if not await self.store.run(lambda db: active(db, job) or processing_speech(db, job)):
                worker.cancel()
                return
            await changed.wait()

    async def _execute(self, job: int, payload: str) -> None:
        try:
            message = Input.model_validate_json(payload)
            if message.actor == "background":
                from .scheduler import current

                if not await self.store.run(lambda db: current(db, job)):
                    raise PermissionError
            elif message.actor != "owner":
                raise PermissionError

            async def review(prompt: str, data: str) -> str:
                model = (
                    await self.model.select(
                        job, "background" if message.actor == "background" else "chat"
                    )
                    if isinstance(self.model, Router)
                    else self.model
                )
                messages: list[ModelMessage] = [
                    ModelRequest(parts=[SystemPromptPart(prompt), UserPromptPart(data)])
                ]
                name = "consult-assistant" if message.actor == "background" else "verify-package"
                async with tracing.generation(model.name, messages, [], name=name) as step:
                    response = await model.request(messages, [])
                    step.response = response
                    if problem(response) or response.tool_calls or not response.text:
                        raise Rejected("Проверка не завершена. Пакет не установлен.")
                    return response.text

            ctx = Context(self.settings, self.store, job, message, review=review)
            if self.download and message.actor == "owner":
                await prepare_media(ctx, self.download)
            await self._loop(ctx)
        except asyncio.CancelledError:
            raise  # Остановка службы. На старте recover разбирает фактическую стадию.
        except sqlite3.Error:
            raise
        except Budget as issue:
            reason = str(issue)
            await self.store.run(lambda db: background.wait_budget(db, job, reason))
        except Unavailable as issue:
            reason = str(issue)
            await self.store.run(lambda db: finish(db, job, "failed", reason))
        except Exception as exc:  # noqa: BLE001 — отказ провайдера завершает только эту работу
            text = f"Работа остановлена ({type(exc).__name__})."
            await self.store.run(lambda db: finish(db, job, "failed", text))

    async def _loop(self, ctx: Context) -> None:
        job = ctx.job
        wake = ctx.message.actor == "background"
        tools = background.tools(self.tools) if wake else {t.name: t for t in self.tools}
        instructions = await research.guide(self.settings) if "open_source" in tools else ""
        work = ""
        if "shell" in tools:
            # Без переменной HOME домашняя папка читается из базы пользователей системы.
            instructions += "\n\n" + await asyncio.to_thread(shell_guide, self.settings)
        if "read_skill" in tools:
            await self.store.run(lambda db: skills.options(db, job, tools))
        if "gmail" in tools:
            from .office import GUIDE

            instructions = (instructions + "\n\n" + GUIDE).strip()
        if "apply_mail" in tools or "apply_event" in tools:
            from .office import APPROVAL_GUIDE

            instructions += "\n\n" + APPROVAL_GUIDE
            decision = await self.store.rows("SELECT kind FROM decisions WHERE job=?", job)
            kind = decision[0][0] if decision else None
            if kind not in ("send", "draft"):
                tools.pop("apply_mail", None)
            if kind not in ("event", "create", "delete", "accept", "decline", "move", "edit"):
                tools.pop("apply_event", None)
        if "schedule_job" in tools:
            from .schedule import GUIDE as schedule_guide

            instructions += "\n\n" + schedule_guide
        if "a2a_task" in tools:
            from .a2a import options as a2a_options

            instructions += "\n\n" + a2a_options(self.settings, ctx.message, tools)
        if "coding_status" in tools:
            from .coding import options

            coding_guide, work = await self.store.run(lambda db: options(db, job, tools))
            instructions += "\n\n" + coding_guide + (f"\n{work}" if work else "")
        if "improve_ganesha" in tools:
            from .evolution import GUIDE as evolution_guide

            instructions += "\n\n" + evolution_guide
        if "mcp_info" in tools:
            await self.store.run(lambda db: mcp_tools.options(db, job, tools))
            instructions += "\n\n" + mcp_tools.GUIDE
        base = tools
        agenda = ""
        attached: list[tuple[str, int]] = []
        now = datetime.now(ZoneInfo(self.settings.timezone))
        worker = asyncio.current_task()
        while (
            worker and not worker.cancelling() and await self.store.run(lambda db: active(db, job))
        ):
            if "mcp_info" in base:
                servers = await self.store.run(lambda db: mcp_tools.bindings(db, job))
                current = [(row["server"], row["source"]) for row in servers]
                if current != attached:
                    tools = await asyncio.to_thread(mcp_tools.attach, base, servers)
                    attached = current
            if wake:
                await self.store.run(lambda db: background.ensure_enabled(db, self.settings))
            call = await self.store.run(lambda db: pending(db, job))
            if call:
                turn, index, effect, group = call
                async with tracing.tool(self.store, turn, index, group[index]):
                    tool = tools.get(group[index].tool_name)
                    if effect == "write" and tool and tool.serialize:
                        if wake:
                            # Прежде чем занять очередь изменений, уступаем работающему диалогу.
                            while True:
                                changed = self.store.changed
                                if not await self.store.rows(
                                    "SELECT 1 FROM inbox WHERE actor='owner' AND status='running' LIMIT 1"
                                ):
                                    break
                                await changed.wait()
                        async with self.store.writes:
                            await invoke(ctx, tools, *call)
                    else:
                        await invoke(ctx, tools, *call)
                continue
            model = (
                await self.model.select(job, "background" if wake else "chat")
                if isinstance(self.model, Router)
                else self.model
            )
            media, heard = (
                await media_content(ctx, model.name) if self.download and not wake else ({}, ())
            )
            guide = (
                await self.store.run(lambda db: skills.guide(db, job))
                if "read_skill" in tools
                else ""
            )
            rules = instructions
            ordered = appends(model.name)
            if ordered and work:
                rules = rules.replace(f"\n{work}", "", 1)
            if wake:
                # Проверяет действующий запуск перед каждым запросом.
                agenda = await self.store.run(
                    partial(background.agenda, job=job, now=now, cached=agenda if ordered else "")
                )
                guide += "\n\n" + background.GUIDE
                if not ordered:
                    guide += "\n\n" + agenda
            snap = await self.store.run(
                partial(
                    snapshot,
                    job=job,
                    model=model.name,
                    zone=self.settings.timezone,
                    now=now,
                    instructions=(rules + "\n\n" + guide).strip(),
                    agenda=agenda,
                    work=work,
                    shortened=self.settings.shorten_answers,
                    media=media,
                    role="wake" if wake else "direct",
                )
            )
            if "open_source" in tools and (pictures := await sources.screenshots(ctx)):
                snap.messages.append(pictures)
            await ask(ctx, model, snap, tools, heard)

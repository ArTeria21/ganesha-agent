"""Один трейс на вход в движок. Никаких сетевых запросов из транзакций SQLite."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.tools import ToolDefinition

from . import package_version
from .config import Settings
from .costs import UNIT, Budget
from .db import Database
from .trace_data import Redact

if TYPE_CHECKING:
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider

log = logging.getLogger(__name__)
Data = dict[str, Any]
Kind = Literal["agent", "generation", "retriever", "tool"]
NOT_REQUESTED = "not_requested"


@contextmanager
def optional() -> Iterator[None]:
    # Охватывает только диагностику. Исключения самого агента не перехватываем.
    try:
        yield
    except Exception as exc:  # noqa: BLE001 — сбой диагностики не меняет результат агента
        log.warning("Пропущен шаг трассировки Langfuse (%s)", type(exc).__name__)


async def settle(futures: Iterable[asyncio.Future[Any]]) -> None:
    """Дожидается всех и лишь затем пробрасывает отмену. Новых задач не создаёт."""
    pending = set(futures)
    cancelled: asyncio.CancelledError | None = None
    while pending:
        try:
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled:
        raise cancelled


class PrivateKey(str):
    """Для запросов это обычный public_key, в общем реестре SDK он равен только себе."""

    __slots__ = ()
    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass
class Export:
    client: "Langfuse"
    provider: "TracerProvider"
    redact: Redact
    skipped: set[str]  # ID шагов, которые не дошли до провайдера.
    tasks: set[asyncio.Task[None]] = field(default_factory=set)

    def start(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None] | None:
        """Отказ создать задачу теряет только эту запись. Остальные дождётся выход из экспорта."""
        with optional():
            try:
                task = asyncio.create_task(work)
            except Exception:
                work.close()
                raise
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
            return task
        return None

    def close(self) -> None:
        # Каждый ресурс освобождаем даже при сбое предыдущего. Порядок обратный.
        with optional(), ExitStack() as stack:
            if own := self.client._resources:
                # Кеш и HTTP-клиент shutdown в SDK не затрагивает, потоки пропускает при сбое flush.
                stack.callback(own.httpx_client.close)
                stack.callback(own.prompt_cache._task_manager.shutdown)
                stack.callback(own._stop_and_join_consumer_threads)
            stack.callback(self.provider.shutdown)
            self.client.shutdown()  # Включает flush очереди SDK.


def connect(settings: Settings) -> Export:
    from langfuse import Langfuse, is_langfuse_span
    from langfuse._client.resource_manager import LangfuseResourceManager
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.trace import format_span_id

    skipped: set[str] = set()

    def include(span: ReadableSpan) -> bool:
        # Отказ локальной проверки виден в корне. До провайдера запрос не дошёл.
        return bool(
            is_langfuse_span(span)
            and span.context
            and format_span_id(span.context.span_id) not in skipped
        )

    public, secret = settings.langfuse_public_key, settings.langfuse_secret_key
    base = settings.tracing_endpoint
    if not (base and public and secret):
        raise ValueError(settings.tracing_status())
    redact = Redact(settings)
    # Не устанавливаем глобальный OTel provider и не экспортируем чужие спаны.
    provider = TracerProvider(
        resource=Resource({"service.name": "ganesha"}), shutdown_on_exit=False
    )
    # SDK навсегда запоминает ресурсы по public_key, даже после shutdown и при другом адресе.
    # Под настоящим ключом свои ресурсы не публикуем, запись о них сразу убираем.
    key = PrivateKey(public.get_secret_value())
    with LangfuseResourceManager._lock:
        try:
            client = Langfuse(
                public_key=key,
                secret_key=secret.get_secret_value(),
                base_url=base,
                environment=settings.langfuse_environment,
                release=settings._build or settings.langfuse_release or package_version(),
                tracer_provider=provider,
                should_export_span=include,
                timeout=4,
            )
            if own := client._resources:
                # SDK отправляет распознанные файлы отдельно от трейса. Здесь он заменяет их ссылкой
                # без содержимого, а в очередь не ставит. Чужие клиенты и os.environ не меняем.
                own._media_manager._enabled = True
                own._media_manager._process_media = lambda **_: None  # type: ignore[method-assign]
        finally:
            LangfuseResourceManager._instances.pop(key, None)
    return Export(client, provider, redact, skipped)


_export = ContextVar[Export | None]("ganesha_export", default=None)


@asynccontextmanager
async def exporting(settings: Settings) -> AsyncIterator[None]:
    export: Export | None = None
    loop = asyncio.get_running_loop()

    def start() -> None:
        nonlocal export
        with optional():
            export = connect(settings)

    try:
        if settings.tracing_endpoint:
            with optional():
                await settle([loop.run_in_executor(None, start)])
        elif settings.langfuse_enabled and (
            settings.langfuse_secret_key or settings.langfuse_public_key
        ):
            log.warning(settings.tracing_status())
        token = _export.set(export)
        try:
            yield
        finally:
            _export.reset(token)
    finally:
        if export:
            try:
                await settle(export.tasks)
            finally:
                with optional():
                    await settle([loop.run_in_executor(None, export.close)])


@dataclass
class Trail:
    """Запись шагов одного корня по порядку. Работа агента её не ждёт."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closed: asyncio.Event = field(default_factory=asyncio.Event)
    tasks: list[asyncio.Task[None]] = field(default_factory=list)


@dataclass
class Step:
    trail: Trail = field(default_factory=Trail)
    # Читает исход из журнала. False, пока он ещё может измениться.
    journal: Callable[[], Awaitable[bool]] | None = None
    requested: bool = False
    context: Any = None  # Контекст OTel для дочерних шагов. Во время работы не активен.
    metadata: Data = field(default_factory=dict)
    fields: Data = field(default_factory=dict)
    input: Any = None
    output: Any = None
    messages: list[ModelMessage] | None = None
    response: ModelResponse | None = None
    receipt: tuple[Database, int] | None = None

    def status(self, value: str, level: str = "ERROR") -> None:
        self.fields.update(level=level, status_message=value)

    def succeed(self) -> None:
        # Журнал важнее отмены, которая пришла уже после результата.
        self.fields.pop("level", None)
        self.fields.pop("status_message", None)

    def usage(self, incoming: int, outgoing: int) -> None:
        self.fields["usage_details"] = {
            "input": incoming,
            "output": outgoing,
            "total": incoming + outgoing,
        }

    async def cost(self, kind: Kind) -> None:
        if not self.receipt:
            return
        store, number = self.receipt
        [row] = await store.rows(
            "SELECT state,amount,input_tokens,output_tokens FROM costs WHERE id=?", number
        )
        self.metadata["billing"] = row["state"]
        if row["amount"] is not None:
            amount = row["amount"] / UNIT
            if kind == "generation":
                self.fields["cost_details"] = {"total": amount}
            else:
                self.metadata["costUsd"] = amount
        if (
            kind == "generation"
            and row["input_tokens"] is not None
            and row["output_tokens"] is not None
        ):
            self.usage(row["input_tokens"], row["output_tokens"])

    def update(self, send: Callable[..., object], redact: Redact) -> None:
        # Полная текстовая проекция и сериализация SDK происходят вне event loop.
        if reply := self.response:
            usage = reply.usage
            self.usage(usage.input_tokens, usage.output_tokens)
            self.metadata.update(
                finishReason=reply.finish_reason,
                state=reply.state,
                cacheRead=usage.cache_read_tokens,
                cacheWrite=usage.cache_write_tokens,
                reasoningTokens=usage.output_reasoning_tokens,
            )
            if reply.state != "complete" or reply.finish_reason not in ("stop", "tool_call"):
                self.status(reply.finish_reason or reply.state)
        send(
            input=redact.history(self.messages)
            if self.messages is not None
            else redact.clean(self.input),
            output=redact.response(self.response) if self.response else redact.clean(self.output),
            metadata=redact.clean(self.metadata),
            **self.fields,
        )

    async def settled(self) -> bool:
        if self.journal:
            with optional():
                return await self.journal()
        return True

    async def finish(self, kind: Kind, span: Any, export: Export, ended: int) -> None:
        try:
            if kind == "generation" and not self.requested:
                export.skipped.add(span.id)
                return
            with optional():
                await self.cost(kind)
            with optional():
                await asyncio.to_thread(self.update, span.update, export.redact)
        finally:
            with optional():
                span.end(end_time=ended)
            export.skipped.discard(span.id)

    async def write(self, *args: Any) -> None:
        async with self.trail.lock:
            if await self.settled():
                return await self.finish(*args)
        # Исход начатого вызова определит закрытие всей реплики.
        await self.trail.closed.wait()
        async with self.trail.lock:
            await self.settled()
            await self.finish(*args)

    async def close(self, *args: Any) -> None:
        await self.settled()
        if self.trail.tasks:
            await asyncio.wait(self.trail.tasks)
        await self.finish(*args)


_current = ContextVar[Step | None]("ganesha_step", default=None)


def sent() -> None:
    # Без этой отметки generation не экспортируется.
    if step := _current.get():
        step.requested = True


def model_request(stream: bool, max_tokens: int | None, *, started: bool = True) -> None:
    if started:
        sent()
    step = _current.get()
    if step and step.messages is not None:
        step.fields["model_parameters"] = {"stream": stream}
        if not stream and max_tokens is not None:
            step.fields["model_parameters"]["max_tokens"] = max_tokens


def first_token() -> None:
    step = _current.get()
    if step and step.messages is not None and "completion_start_time" not in step.fields:
        step.fields["completion_start_time"] = datetime.now(UTC)


def bill(store: Database, number: int | None) -> None:
    if number is not None and (step := _current.get()):
        step.receipt = store, number


@asynccontextmanager
async def observe(
    name: str,
    kind: Kind,
    *,
    trace_id: str | None = None,
    model: str | None = None,
    **attributes: Any,
) -> AsyncIterator[Step]:
    export = _export.get()
    parent = _current.get()
    if not export or (trace_id is None and parent is None):
        yield Step()
        return
    if parent and trace_id is None:
        step = Step(parent.trail, context=parent.context)
    else:
        step = Step()
    span = None
    # Свой контекст OTel действует только при создании шага. Чужие спаны снаружи и внутри
    # не получают наших атрибутов, а их атрибуты не попадают к нам.
    with optional(), ExitStack() as stack:
        from langfuse import propagate_attributes
        from opentelemetry import context as otel

        stack.callback(otel.detach, otel.attach(step.context or otel.Context()))
        options: Data = {
            "name": export.redact.text(name),
            "as_type": kind,
            "end_on_exit": False,
        }
        if trace_id:
            stack.enter_context(propagate_attributes(trace_name=name, **attributes))
            options["trace_context"] = {"trace_id": trace_id}
        if model:
            provider, _, short = model.partition(":")
            step.fields["model"] = export.redact.text(short or model)
            step.metadata["provider"] = provider
        span = stack.enter_context(export.client.start_as_current_observation(**options))
        step.context = otel.get_current()
    token = _current.set(step if span else None)
    try:
        yield step
    except asyncio.CancelledError:
        step.status("cancelled", "WARNING")
        raise
    except Budget:
        step.metadata["billing"] = NOT_REQUESTED
        step.status("budget", "WARNING")
        raise
    except Exception as exc:
        step.status(type(exc).__name__)
        raise
    finally:
        _current.reset(token)
        if span is not None:
            args = kind, span, export, time.time_ns()
            if trace_id is None:
                # Здесь нельзя ждать. Отмена в этом окне потеряла бы готовый результат.
                if task := export.start(step.write(*args)):
                    step.trail.tasks.append(task)
            else:
                # Освобождает ожидающие шаги, даже если запись самого корня не начнётся.
                step.trail.closed.set()
                if task := export.start(step.close(*args)):
                    await settle([task])


@asynccontextmanager
async def message(store: Database, job: int) -> AsyncIterator[None]:
    export = _export.get()
    trace_id = None
    if export:
        with optional():
            [row] = await store.rows(
                """SELECT installation,i.actor,i.route,i.session,i.external_id,
                          json_extract(i.payload,'$.text') AS text,p.kind,r.plan,r.attempts
                   FROM inbox i CROSS JOIN memory_state
                   LEFT JOIN runs r ON r.job=i.id LEFT JOIN plans p ON p.id=r.plan
                   WHERE i.id=? AND i.actor IN ('owner','background')""",
                job,
            )
            user = sha256(row["installation"].encode()).hexdigest()[:16]
            wake = row["actor"] == "background"
            channel = "telegram" if row["route"].startswith("telegram:") else "local"
            feature = row["kind"] if wake else channel
            dialog = row["session"] or sha256(row["route"].encode()).hexdigest()[:12]
            session = f"{feature}-{user}-{job if wake else dialog}"
            name = "run-wake" if feature == "wake" else "run-task" if wake else "answer-message"
            trace_id = export.client.create_trace_id(
                seed=f"ganesha:{user}:{job}:{row['route']}:{row['external_id']}"
            )
    if not trace_id:
        yield
        return
    async with observe(
        name,
        "agent",
        trace_id=trace_id,
        user_id=user,
        session_id=session,
        tags=["ganesha", row["actor"]],
        metadata={"feature": feature, "job": str(job)},
    ) as step:
        step.input = row["text"]
        if wake:
            step.metadata.update(plan=row["plan"], attempt=row["attempts"])

        async def journal() -> bool:
            [end] = await store.rows(
                """SELECT i.status,i.answer,r.outcome,r.note,m.kind,m.transcript,m.note AS voice
                   FROM inbox i LEFT JOIN runs r ON r.job=i.id LEFT JOIN media m ON m.job=i.id
                   WHERE i.id=?""",
                job,
            )
            state = end["status"]
            step.metadata["status"] = state
            if end["kind"]:
                text = end["transcript"] or end["voice"] or f"[{end['kind']}]"
                step.input = "\n".join(filter(None, (row["text"], text)))
            output = end["answer"]
            if wake:
                found = await store.rows("SELECT body FROM findings WHERE job=? ORDER BY id", job)
                step.metadata.update(outcome=end["outcome"], findings=len(found))
                output = "\n\n".join(r[0] for r in found) or end["note"] or output
            step.output = output or end["outcome"] or state
            if state == "done":
                step.succeed()
            elif state != "running":  # Остановка службы оставляет собственную отметку.
                step.status(
                    end["outcome"] or state,
                    "ERROR" if state in ("failed", "uncertain") else "WARNING",
                )
            return True

        step.journal = journal
        yield


def closed(store: Database, jobs: Iterable[int]) -> None:
    """После транзакции записать корни таких реплик, не задерживая приём."""

    async def write(job: int) -> None:
        with optional():
            async with message(store, job):
                pass

    if export := _export.get():
        for job in jobs:
            export.start(write(job))


@asynccontextmanager
async def generation(
    model: str,
    messages: list[ModelMessage],
    tools: list[ToolDefinition],
    *,
    name: str = "generate-response",
    **metadata: Any,
) -> AsyncIterator[Step]:
    async with observe(name, "generation", model=model) as step:
        if _current.get():
            with optional():
                step.messages = messages
                step.metadata.update(metadata)
                if tools:
                    step.metadata["tools"] = [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters_json_schema,
                        }
                        for t in tools
                    ]
        yield step


RETRIEVERS = {
    "search",
    "search_papers",
    "extract",
    "browse",
    "read_page",
    "open_source",
    "read_memory",
    "search_memory",
    "read_file",
    "read_skill",
    "open_media",
}


@asynccontextmanager
async def tool(store: Database, turn: int, index: int, call: ToolCallPart) -> AsyncIterator[None]:
    if not _current.get():
        yield
        return
    name = call.tool_name
    kind: Kind = (
        "agent" if name == "background_opinion" else "retriever" if name in RETRIEVERS else "tool"
    )
    async with observe(name, kind) as step:
        step.input = call
        step.metadata.update(turn=turn, ordinal=index, toolCallId=call.tool_call_id)

        async def journal() -> bool:
            [row] = await store.rows(
                "SELECT state,result,reused FROM calls WHERE turn=? AND ordinal=?", turn, index
            )
            state = row["state"]
            step.metadata.update(state=state, reused=bool(row["reused"]))
            step.output = row["result"] or state
            if state in ("pending", "started"):
                return False
            if state == "done":
                step.succeed()
            else:
                step.status(state, "WARNING" if state == "cancelled" else "ERROR")
            return True

        step.journal = journal
        yield

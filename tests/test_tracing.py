"""Проверяем дерево и данные настоящего Langfuse SDK до отправки, на синтетическом профиле."""

import asyncio
import base64
import gc
import gzip
import json
import sqlite3
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx2
import langfuse
import pytest
import test_background as bg
import test_direct
import test_media
import test_research
from langfuse._client.resource_manager import LangfuseResourceManager
from openai import AsyncOpenAI
from opentelemetry import trace as otel
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider
from test_engine import Script, enqueue, final, write
from test_schedule import START
from test_skills import call
from test_telegram import ADDRESS, UTC, Wire, bind, packet, running, update, wait_db

from ganesha import memory_files, tracing
from ganesha.artifacts import Artifact
from ganesha.cli import local_chat
from ganesha.codex_stream import CodexModel
from ganesha.config import Settings, Tariff
from ganesha.db import Database
from ganesha.delivery import deliver
from ganesha.direct import CodexProfile, Direct, Router
from ganesha.engine import Engine
from ganesha.inbox import position
from ganesha.installation import Installation
from ganesha.media_api import GenerateImage
from ganesha.telegram import commit_packet, extract, poll, save_packet
from ganesha.tools import Context, ReadFile
from ganesha.trace_data import Redact
from ganesha.work import recover

provider = test_research.provider
voice = test_media.voice
images = test_media.images
OBS = "langfuse.observation."


@pytest.fixture
def exporter(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    settings.langfuse_public_key = SecretStr("pk-lf-" + uuid4().hex)
    settings.langfuse_secret_key = SecretStr("sk-lf-" + uuid4().hex)
    settings.langfuse_environment = "development"
    settings.langfuse_base_url = "https://tracing.invalid"
    settings.langfuse_release = "test-release"
    settings.openai_api_key = SecretStr("synthetic-value-for-openai")
    settings.background_model = settings.model = bg.MODEL
    settings.background_budget_usd = Decimal(3)
    settings.tariffs = {bg.MODEL: Tariff(context=100_000, input=Decimal(1), output=Decimal(1))}
    sink = InMemorySpanExporter()
    monkeypatch.setattr(langfuse, "Langfuse", partial(langfuse.Langfuse, span_exporter=sink))
    return sink


@pytest.fixture(autouse=True)
def sdk_released() -> Iterator[None]:
    """После каждого теста в процессе нет новых потоков SDK и записей его реестра."""
    before, known = sdk_threads(), dict(LangfuseResourceManager._instances)
    yield
    assert sdk_threads() <= before
    assert LangfuseResourceManager._instances == known


def refuse_task(name: str, skip: int = 0) -> list[str]:
    """Фабрика задач один раз отказывает указанной корутине, пропустив первые skip."""
    refused: list[str] = []

    def factory(loop: asyncio.AbstractEventLoop, work: Any, **options: Any) -> asyncio.Task[Any]:
        nonlocal skip
        if not refused and work.__qualname__ == name:
            if not skip:
                refused.append(name)
                raise RuntimeError("synthetic")
            skip -= 1
        return asyncio.Task(work, loop=loop, **options)

    asyncio.get_running_loop().set_task_factory(factory)
    return refused


def attr(span: ReadableSpan, key: str) -> Any:
    assert span.attributes
    return span.attributes[key]


def trace(span: ReadableSpan) -> int:
    assert span.context
    return int(span.context.trace_id)


def child_of(span: ReadableSpan, parent: ReadableSpan) -> bool:
    return bool(
        span.parent == parent.context and attr(span, "session.id") == attr(parent, "session.id")
    )


def test_installation_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text(
        "LANGFUSE_BASE_URL=https://tracing.invalid\n"
        "LANGFUSE_PUBLIC_KEY=synthetic-public\nLANGFUSE_SECRET_KEY=synthetic-secret\n"
    )
    config = Installation.load(None).settings()
    assert config.tracing_endpoint == "https://tracing.invalid"
    assert "память" in config.tracing_status() and "synthetic" not in config.tracing_status()
    assert Installation.load(tmp_path / "private").settings().tracing_endpoint is None
    for url in ("http://remote.invalid", "https://key@host.invalid", "https://host.invalid/?k=x"):
        config.langfuse_base_url = url
        assert config.tracing_endpoint is None
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    assert Installation.load(None).settings().tracing_endpoint is None


async def test_cli_exports_memory(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def connected(config: Settings, storage: Database) -> AsyncIterator[Direct]:
        yield Script(final("Учту")).direct

    monkeypatch.setattr("ganesha.direct.Router", connected)
    home = settings.home
    await store.run(lambda c: memory_files.start_files(c, home))
    file = home / "memory/identity.md"
    marker = "Я люблю синтетические проверки"
    file.write_text(file.read_text() + "\n" + marker)
    await store.run(lambda c: memory_files.import_file(c, home, "identity"))
    await local_chat(store, settings, "Новый вопрос")
    generation, root = exporter.get_finished_spans()
    assert attr(root, "session.id").startswith("local-") and child_of(generation, root)
    assert attr(root, OBS + "output") == "Учту"
    assert marker in repr(json.loads(attr(generation, OBS + "input")))


async def test_chat_trajectory(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    script = Script(
        ModelResponse(
            [
                ThinkingPart("private-marker"),
                write(),
                ToolCallPart("read_file", {"path": "a"}, "r"),
            ],
            finish_reason="tool_call",
        ),
        final("Написал"),
        final("Продолжаю"),
    )
    async with tracing.exporting(settings), Router(settings, store) as router:
        router.models[settings.model] = script.direct
        engine = Engine(settings, store, router)
        job = await enqueue(store, text="Проверь письмо на немецком")
        await engine.run(job)
        await engine.run(job)
        await engine.run(await enqueue(store, "2", text="И подпись"))
    first, write_step, read_step, last, root, follow, other = exporter.get_finished_spans()
    assert root.name == other.name == "answer-message"
    assert attr(root, "session.id") == attr(other, "session.id")
    assert trace(root) != trace(other)
    assert attr(root, OBS + "input") == "Проверь письмо на немецком"
    assert attr(root, OBS + "output") == "Написал"
    assert attr(root, "langfuse.release") == "test-release"
    assert attr(root, "langfuse.environment") == "development"
    assert attr(root, OBS + "type") == "agent"
    assert all(child_of(s, root) for s in (first, write_step, read_step, last))
    assert child_of(follow, other)
    assert [attr(s, OBS + "type") for s in (first, write_step, read_step, last)] == [
        "generation",
        "tool",
        "retriever",
        "generation",
    ]
    assert attr(last, OBS + "model.name") == "night"
    assert json.loads(attr(last, OBS + "metadata.provider")) == "openai"
    assert json.loads(attr(last, OBS + "metadata.tools"))
    assert json.loads(attr(write_step, OBS + "input")) == {"path": "a", "text": "Верно"}
    tool_call = json.loads(attr(first, OBS + "output"))["tool_calls"][1]
    assert json.loads(attr(read_step, OBS + "metadata.toolCallId")) == tool_call["id"] == "r"
    context = json.loads(attr(last, OBS + "input"))
    assert context[0]["role"] == "system"
    assert context[-1]["role"] == "tool" and context[-1]["tool_call_id"] == "r"
    assert "Верно" in context[-1]["content"] and "private-marker" not in repr(context)
    history = repr(json.loads(attr(follow, OBS + "input")))
    assert "Написал" in history and "И подпись" in history
    ledger = await store.rows("SELECT amount,input_tokens,output_tokens FROM costs ORDER BY id")
    for row, span in zip(ledger, (first, last, follow), strict=True):
        usage = json.loads(attr(span, OBS + "usage_details"))
        assert row[1] == usage["input"] and row[2] == usage["output"]
        assert json.loads(attr(span, OBS + "cost_details"))["total"] == row[0] / 1_000_000


async def test_telegram_sessions(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    await bind(store)
    wire = Wire()
    script = Script(*(final(str(n)) for n in range(5)))
    async with running(Engine(settings, store, script.direct), wire):
        for i, (text, topic) in enumerate(
            [
                ("Первая", 7),
                ("Комментарий", 7),
                ("/new", 7),
                ("Новая", 7),
                ("/resume", 7),
                ("/resume 2", 7),
                ("Продолжим", 7),
                ("Другая", 8),
            ],
            2,
        ):
            await wire.input.put([update(i, text, topic)])
            await wire.sent.get()
        await wait_db(store, "SELECT 1 FROM outbox WHERE job=8 AND state='sent'")
    roots = [s for s in exporter.get_finished_spans() if s.name == "answer-message"]
    assert len({trace(s) for s in roots}) == len(roots) == 5
    a, b, c, d, e = [attr(s, "session.id") for s in roots]
    assert a == b == d and len({a, c, e}) == 3
    assert len({attr(s, "user.id") for s in roots}) == 1
    assert all("telegram:321:42" not in attr(s, "session.id") for s in roots)


async def test_wakes_and_helper(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    await bind(store)
    await bg.start(store, settings)
    script = Script(
        call("background_opinion", "help", question="Чем интересна выставка?", materials=["Кино"]),
        final("Свет"),
        bg.report(),
        final("В журнал"),
        final("Без новостей"),
    )
    async with tracing.exporting(settings):
        engine = bg.worker(settings, store, script)
        await bg.launch(engine)
        await bg.launch(engine, START + 7200)
    first, helper, opinion, second, result, last, root, quiet, other = exporter.get_finished_spans()
    assert root.name == other.name == "run-wake"
    assert trace(root) != trace(other)
    assert attr(root, "session.id") != attr(other, "session.id")
    assert all(child_of(s, root) for s in (first, opinion, second, result, last))
    assert child_of(quiet, other)
    assert child_of(helper, opinion) and attr(opinion, OBS + "type") == "agent"
    assert json.loads(attr(helper, OBS + "input"))[1]["role"] == "user"
    assert "Выставка за 20" in attr(root, OBS + "output")
    assert json.loads(attr(other, OBS + "metadata.outcome")) == "quiet"
    assert attr(other, OBS + "output") == "Без новостей"


async def test_budget_resume_one_trace(settings: Settings, exporter: InMemorySpanExporter) -> None:
    async with tracing.exporting(settings):
        async with Database(settings.database, create=True) as db, Router(settings, db) as router:
            await bind(db)
            await bg.start(db, settings)
            settings.background_budget_usd = Decimal("0.108192")
            script = Script(bg.report())
            router.models[bg.MODEL] = script.direct
            job = await bg.launch(Engine(settings, db, router))
            assert (await db.rows("SELECT outcome FROM runs"))[0][0] == "budget"
        async with Database(settings.database) as db, Router(settings, db) as router:
            await db.run(recover)
            settings.background_budget_usd = Decimal(2)
            router.models[bg.MODEL] = Script(final()).direct
            assert job == await bg.launch(Engine(settings, db, router))
            assert len(await db.rows("SELECT * FROM findings")) == 1
    spans = exporter.get_finished_spans()
    assert len({trace(s) for s in spans}) == len({attr(s, "session.id") for s in spans}) == 1
    assert [s.name for s in spans].count("background_result") == 1
    generations = [s for s in spans if attr(s, OBS + "type") == "generation"]
    assert len(generations) == 2
    assert all(OBS + "usage_details" in (s.attributes or {}) for s in generations)
    assert {
        json.loads(attr(s, OBS + "metadata.outcome")) for s in spans if s.name == "run-wake"
    } == {"budget", "found"}


async def test_nested_lookup(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    provider: test_research.Provider,
) -> None:
    await bind(store)
    await bg.start(store, settings)
    script = Script(
        call("research_python", "s", code="await search('Афиша', ['Film'])"),
        final(),
    )
    async with tracing.exporting(settings):
        await bg.launch(bg.worker(settings, store, script))
    _, search, python, _, root = exporter.get_finished_spans()
    assert len(provider.bodies) == 1 and child_of(search, python) and child_of(python, root)
    assert search.name == "search" and attr(search, OBS + "type") == "retriever"
    assert json.loads(attr(search, OBS + "metadata.costUsd")) > 0
    assert json.loads(attr(search, OBS + "output"))["items"]


async def test_sensitive_data(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    settings.mcp_tokens = {"docs": SecretStr("private-value-mcp")}
    secret = "synthetic-value-for-openai"
    text = "Счёт на имя Макса. " + secret
    messages: list[ModelMessage] = [
        ModelRequest(
            [
                SystemPromptPart("Предыдущие письма"),
                UserPromptPart(
                    [
                        text,
                        "private-value-mcp",
                        BinaryContent(b"never-record", media_type="audio/ogg"),
                    ]
                ),
            ]
        ),
        ModelResponse([ToolCallPart("safe", '{"accessToken": "drop-it"}', "id")]),
        ModelRequest(
            [
                ToolReturnPart(
                    "safe", {"type": "base64", "data": "QkJC", "media_type": "image/png"}, "id"
                )
            ]
        ),
    ]
    response = ModelResponse(
        [ThinkingPart("private-note", signature="private-signature"), TextPart("Письмо осталось")],
        finish_reason="stop",
    )
    job = await enqueue(store, text=text)
    async with (
        tracing.exporting(settings),
        tracing.message(store, job),
        tracing.generation("test", messages, []) as step,
    ):
        tracing.model_request(False, None)
        step.response = response
        step.metadata["document"] = "data:image/png;base64,UkFXUEhPVE8="
        step.metadata["url"] = "https://docs.example/page?api_key=SECRETQUERY"
        step.metadata["out"] = 'Authorization: Bearer ABC123ABC123\n"token":"ABC456"'
    generation, root = exporter.get_finished_spans()
    data = repr([dict(s.attributes or {}) for s in (generation, root)])
    for prohibited in (
        secret,
        "private-value-mcp",
        "never-record",
        "private-note",
        "private-signature",
        "drop-it",
        "QkJC",
        "UkFXUEhPVE8",
        "SECRETQUERY",
        "ABC123",
        "ABC456",
    ):
        assert prohibited not in data
    history = repr(json.loads(attr(generation, OBS + "input")))
    assert "Счёт на имя Макса" in history and "audio/ogg" in history
    assert "Письмо осталось" in json.loads(attr(generation, OBS + "output"))["content"]
    assert secret in repr(messages)


async def test_interruption_and_failure(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    started = asyncio.Event()

    async def blocked(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if started.is_set():
            raise ValueError("private-error-detail")
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    async with tracing.exporting(settings):
        engine = Engine(settings, store, Direct("test", FunctionModel(blocked)))
        job = await enqueue(store, "1")
        work = asyncio.create_task(engine.run(job))
        async with asyncio.timeout(5):
            await started.wait()
            await engine.run(await enqueue(store, "2", route="other"))
            pending = await enqueue(store, "3")
            await work
            last = await enqueue(store, "4")
            await engine.run(pending)
            await engine.run(last)
    spans = exporter.get_finished_spans()
    assert "private-error-detail" not in repr([s.attributes for s in spans])
    assert not any(s.events for s in spans)
    roots = [s for s in spans if s.name == "answer-message"]
    assert len({trace(s) for s in roots}) == 4
    assert {json.loads(attr(s, OBS + "metadata.status")) for s in roots} == {"failed", "superseded"}
    assert all(
        s.parent
        and s.parent.span_id
        in {r.context.span_id for r in roots if r.context and trace(r) == trace(s)}
        for s in spans
        if s.name == "generate-response"
    )


def test_redaction_preserves_context(settings: Settings) -> None:
    redact = Redact(settings)
    for tags in ({"format": "wav"}, {"type": "base64"}, {"kind": "binary"}):
        assert "QkJC" not in repr(redact.clean({"data": "QkJC", **tags}))
    for text in (
        r"{\"access_token\":\"DROP\"}",
        r'{"password":"x\"DROP"}',
        "openai api key: DROP",
        "COOKIE: id=abc; auth=DROP",
        "Bearer DROP-123",
        "https://example.test/?q=abc&X-Amz-Signature=DROP",
        "https://user:DROP@example.test/login",
        "key: -----BEGIN RSA PRIVATE KEY-----\nDROP\n-----END RSA PRIVATE KEY-----",
    ):
        assert "DROP" not in redact.text(text)
    text = "https://example.test/path?lang=de&q=key\n" + "." * 450_000 + "Прошу ответить"
    assert redact.text(text) == text


async def test_stream(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.model = "openai-codex:gpt-6.3-astra"
    await CodexProfile(settings.home / "codex.json").save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(test_direct.stream))
    monkeypatch.setattr(
        "ganesha.direct.OpenAICodexProvider", partial(OpenAICodexProvider, http_client=client)
    )
    async with tracing.exporting(settings), Router(settings, store) as router:
        await Engine(settings, store, router, (ReadFile,)).run(await enqueue(store))
    span, root = exporter.get_finished_spans()
    assert attr(root, OBS + "output") == "Ответ"
    assert json.loads(attr(span, OBS + "model.parameters")) == {"stream": True}
    assert datetime.fromisoformat(json.loads(attr(span, OBS + "completion_start_time"))).tzinfo
    assert json.loads(attr(span, OBS + "metadata.billing")) == "subscription"
    assert json.loads(attr(span, OBS + "cost_details")) == {"total": 0}
    assert json.loads(attr(span, OBS + "usage_details"))["total"] == 8


async def test_voice_and_image(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    voice: bytes,
    images: dict[str, bytes],
) -> None:
    settings.voice_mode = "stt"
    settings.openrouter_api_key = SecretStr("fake-image-key")
    settings.image_model = "openrouter:publisher/model"
    encoded = base64.b64encode(images["pic-3"]).decode()

    def reply(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/images"):
            return httpx2.Response(
                200,
                json={
                    "data": [{"b64_json": encoded, "media_type": "image/png"}],
                    "usage": {"cost": 0.0123},
                },
            )
        return httpx2.Response(200, json=test_media.SAMPLE)

    test_media.api(monkeypatch, reply)
    await bind(store, update(2, "", test_media.TOPIC, voice=test_media.VOICE))
    ctx = test_media.Conversation(
        settings, {"secret-handle": voice}, ToolCallPart("generate_image", {"prompt": "Лес"})
    )
    async with tracing.exporting(settings):
        await ctx.engine(store).run(1)
    speech, first, image, tool, last, root = exporter.get_finished_spans()
    assert child_of(speech, root) and child_of(image, tool) and child_of(tool, root)
    assert speech.name == "transcribe-voice" and image.name == "generate-image"
    assert attr(root, OBS + "input") == attr(speech, OBS + "output") == test_media.SPEECH
    assert attr(image, OBS + "input") == "Лес"
    assert json.loads(attr(image, OBS + "cost_details"))["total"] == 0.0123
    traced = repr([dict(s.attributes or {}) for s in (speech, first, image, tool, last, root)])
    for raw in ("secret-handle", encoded[:32], base64.b64encode(voice).decode()[:32]):
        assert raw not in traced


@pytest.mark.parametrize("failure", ["disabled", "partial", "offline", "serialize"])
async def test_trace_fault_does_not_change_action(
    failure: str,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("private-error-detail")

    if failure == "disabled":
        settings.langfuse_enabled = False
    elif failure == "partial":
        settings.langfuse_public_key = None
    elif failure == "offline":
        monkeypatch.setattr(tracing, "connect", broken)
    else:
        monkeypatch.setattr(tracing.Step, "update", broken)
    script = Script(ModelResponse([write()], finish_reason="tool_call"), final())
    async with tracing.exporting(settings):
        engine = Engine(settings, store, script.direct)
        await engine.run(await enqueue(store))
        await engine.run(await enqueue(store))
    assert (settings.workspace / "a").read_text() == "Верно" and len(script.requests) == 2
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "done"
    if failure != "serialize":
        assert not exporter.get_finished_spans()


@pytest.mark.parametrize("queued", [False, True], ids=["now", "busy-journal"])
@pytest.mark.parametrize("export", ["on", "off", "broken", "image", "tool", "root"])
@pytest.mark.parametrize(
    ("reply", "status"), [("/stop", "cancelled"), ("Лучше закат", "superseded")]
)
async def test_saved_image_survives_interruption(
    reply: str,
    status: str,
    export: str,
    queued: bool,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    images: dict[str, bytes],
    recwarn: pytest.WarningsRecorder,
) -> None:
    settings.openrouter_api_key = SecretStr("fake-image-key")
    settings.image_model = "openrouter:publisher/model"
    settings.langfuse_enabled = export != "off"
    refused: list[str] = []
    if export == "broken":
        monkeypatch.setattr(tracing.Step, "update", lambda *_: 1 / 0)
    paid = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        paid.append(request)
        body = {"b64_json": base64.b64encode(images["pic-3"]).decode(), "media_type": "image/png"}
        return httpx2.Response(200, json={"data": [body], "usage": {"cost": 0.0123}})

    test_media.api(monkeypatch, respond)
    generate = GenerateImage.generate
    saved = []

    async def interrupted(self: GenerateImage, *args: Any) -> str:
        nonlocal refused
        saved.append(await generate(self, *args))
        await packet(store, update(3, reply, test_media.TOPIC))
        if export == "root":
            refused = refuse_task("Step.close")
        elif export in ("image", "tool"):
            refused = refuse_task("Step.write", skip=int(export == "tool"))
        if queued:
            # Результат ждёт очереди к журналу, пока наблюдатель отменяет исполнителя.
            gate = threading.Event()
            store._pool.submit(gate.wait, 5)
            asyncio.get_running_loop().call_later(0.1, gate.set)
        return saved[0]

    monkeypatch.setattr(GenerateImage, "generate", interrupted)
    await bind(store, update(2, "Нарисуй лес", test_media.TOPIC))
    ctx = test_media.Conversation(settings, {}, ToolCallPart("generate_image", {"prompt": "Лес"}))
    async with tracing.exporting(settings):
        await ctx.engine(store).run(1)
    assert len(paid) == len(saved) == 1
    [row] = await store.rows("SELECT state,result FROM calls")
    assert tuple(row) == ("done", saved[0])
    assert Artifact.model_validate_json(row["result"]).load(store.path.parent) == images["pic-3"]
    assert [
        tuple(r) for r in await store.rows("SELECT state,amount FROM costs WHERE amount>0")
    ] == [("billed", 12300)]
    assert (await store.rows("SELECT status FROM inbox WHERE id=1"))[0][0] == status
    spans = {s.name: s for s in exporter.get_finished_spans()}
    if export == "off":
        assert not spans
        return
    if export in ("image", "tool", "root"):
        # Теряется только шаг, задачу которого не удалось создать. Остальные дописаны.
        lost = {"image": "generate-image", "tool": "generate_image", "root": "answer-message"}
        assert refused and set(spans) == {"generate-response", *lost.values()} - {lost[export]}
        assert asyncio.all_tasks() == {asyncio.current_task()}
        gc.collect()
        assert not [w for w in recwarn if "never awaited" in str(w.message)]
        return
    image, step, root = (spans[k] for k in ("generate-image", "generate_image", "answer-message"))
    assert child_of(image, step) and child_of(step, root)
    if export == "on":
        assert json.loads(attr(step, OBS + "metadata.state")) == "done"
        assert json.loads(attr(step, OBS + "output")) == json.loads(saved[0])
        assert OBS + "level" not in (step.attributes or {})
        assert OBS + "level" not in (image.attributes or {})
        assert json.loads(attr(root, OBS + "metadata.status")) == status


@pytest.mark.parametrize("command", ["/stop", "/new"])
async def test_input_closed_in_queue(
    command: str, settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    await bind(store)
    wire = Wire()
    started, release = asyncio.Event(), asyncio.Event()

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if "Долгая" in repr(messages[-1]):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()
        return final("Быстро")

    async with running(Engine(settings, store, Direct("test", FunctionModel(model))), wire):
        await wire.input.put([update(2, "Долгая", 7)])
        await started.wait()
        await wire.input.put([update(3, "Уточнение", 7)])
        await wait_db(store, "SELECT 1 FROM inbox WHERE id=2")
        # Вторая реплика закрыта, пока первая освобождает ветку. Третья — тем же пакетом.
        await wire.input.put([update(4, command, 7), update(5, "Сразу", 9), update(6, "/stop", 9)])
        await wire.input.put(
            [
                update(7, "", 7).model_copy(update={"message": update(3, "Уточнение", 7).message}),
                update(8, "", 7).model_copy(update={"message": update(4, command, 7).message}),
                update(9, "Другая", 8),
            ]
        )
        await wait_db(store, "SELECT 1 FROM outbox WHERE body='Быстро' AND state='sent'")
        release.set()
        await wait_db(store, "SELECT 1 FROM inbox WHERE id=1 AND status='superseded'")
    spans = exporter.get_finished_spans()
    roots = {attr(s, OBS + "input"): s for s in spans if s.name == "answer-message"}
    assert len(roots) == len(spans) - 2 == 4  # Модель вызвали только «Долгая» и «Другая».
    assert {k: json.loads(attr(s, OBS + "metadata.status")) for k, s in roots.items()} == {
        "Долгая": "superseded",
        "Уточнение": "cancelled",
        "Сразу": "cancelled",
        "Другая": "done",
    }
    assert len({trace(s) for s in roots.values()}) == 4
    sessions = {k: attr(s, "session.id") for k, s in roots.items()}
    assert sessions["Долгая"] == sessions["Уточнение"] and len(set(sessions.values())) == 3
    assert {trace(s) for s in spans if s.name == "generate-response"} == {
        trace(roots["Долгая"]),
        trace(roots["Другая"]),
    }


async def test_resume_reports_input_closed_in_queue(store: Database) -> None:
    await bind(
        store,
        update(2, "Первая", 7),
        update(3, "/new", 7),
        update(4, "Вторая", 7),
        update(5, "/resume", 8),
    )
    await deliver(Wire().bot, store, ADDRESS, ADDRESS.route(8))
    event = extract(update(6, "/resume 2", 8), 321, "synthetic_bot")
    assert event
    save = partial(save_packet, bot=321, owner=42, code=None, events=(event,), offset=7, zone=UTC)
    _, closed = await store.run(partial(commit_packet, save=save))
    assert closed == [3]
    rows = await store.rows("SELECT id,status FROM inbox WHERE id IN (1,3)")
    assert [tuple(r) for r in rows] == [(1, "cancelled"), (3, "cancelled")]


@pytest.mark.parametrize("refusal", ["tariff", "disabled", "key", "opinion"])
async def test_refusal_is_not_generation(
    refusal: str,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    voice: bytes,
) -> None:
    await bind(store)
    async with tracing.exporting(settings), Router(settings, store) as router:
        if refusal == "key":
            settings.voice_mode, settings.openai_api_key = "stt", None
            await packet(store, update(2, "", test_media.TOPIC, voice=test_media.VOICE))
            ctx = test_media.Conversation(settings, {"secret-handle": voice})
            await ctx.engine(store).run(1)
        else:
            await bg.start(store, settings, "task")

            async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                settings.tariffs = {}
                return call("background_opinion", "help", question="Что нового?", materials=["А"])

            router.models[bg.MODEL] = Direct(bg.MODEL, FunctionModel(answer))
            if refusal == "tariff":
                settings.tariffs = {}
            elif refusal == "disabled":
                settings.background_model = None
            await bg.launch(Engine(settings, store, router))
    *steps, root = exporter.get_finished_spans()
    # Провайдера спрашивали один раз, чтобы получить вызов помощника. Сам помощник без тарифа.
    assert [s.name for s in steps] == (
        ["generate-response", "background_opinion"] if refusal == "opinion" else []
    )
    assert len(await store.rows("SELECT 1 FROM costs")) == (refusal == "opinion")
    [answer_row] = await store.rows("SELECT status,answer FROM inbox WHERE actor!='control'")
    assert answer_row["status"] == "failed"
    assert attr(root, OBS + "output") == answer_row["answer"]
    assert attr(root, OBS + "level") == "ERROR"
    assert await store.rows("SELECT 1 FROM outbox")


async def test_provider_error_is_generation(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    async def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise TimeoutError

    async with tracing.exporting(settings), Router(settings, store) as router:
        router.models[bg.MODEL] = Direct(bg.MODEL, FunctionModel(fail))
        await Engine(settings, store, router).run(await enqueue(store))
        await Engine(settings, store, Direct("test", FunctionModel(fail))).run(
            await enqueue(store, "2")
        )
    first, _, second, _ = exporter.get_finished_spans()
    assert first.name == second.name == "generate-response"
    assert json.loads(attr(first, OBS + "metadata.billing")) == "unknown"
    assert OBS + "metadata.billing" not in (second.attributes or {})


async def test_command_errors_can_be_corrected_in_same_job(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    script = Script(
        ModelResponse(
            [
                ToolCallPart("shell", {"cwd": "bad\x00dir", "command": "touch unexpected"}, "s"),
                ToolCallPart("write_file", {"path": "bad\x00file", "text": "x"}, "w"),
                ToolCallPart("shell", {"command": "exit 17 | cat"}, "p"),
            ],
            finish_reason="tool_call",
        ),
        call("shell", "retry", command="printf '%s' {a,b}"),
        final(),
    )
    async with tracing.exporting(settings):
        await Engine(settings, store, script.direct).run(await enqueue(store))
    rows = await store.rows("SELECT state,action,result FROM calls ORDER BY turn,ordinal")
    states = [r["state"] for r in rows]
    assert states == ["rejected", "rejected", "failed", "done"]
    assert not rows[0]["action"] and not rows[1]["action"]
    assert not list(settings.workspace.iterdir())
    assert "exit=17" in rows[2]["result"] and "exit=0\nab" in rows[3]["result"]
    steps = [s for s in exporter.get_finished_spans() if s.name in {"shell", "write_file"}]
    assert [json.loads(attr(s, OBS + "metadata.state")) for s in steps] == states
    assert all(attr(s, OBS + "level") == "ERROR" for s in steps[:3])
    assert len(script.requests) == 3


async def test_shell_timeout_is_unknown(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    command = "echo once >> count; sleep 3"
    script = Script(call("shell", "s", command=command, timeout=1))
    async with tracing.exporting(settings):
        engine = Engine(settings, store, script.direct)
        job = await enqueue(store)
        await engine.run(job)
        await engine.run(job)
    _, step, root = exporter.get_finished_spans()
    [row] = await store.rows("SELECT state,result FROM calls")
    assert row["state"] == json.loads(attr(step, OBS + "metadata.state")) == "unknown"
    assert attr(step, OBS + "status_message") == "unknown"
    assert attr(step, OBS + "level") == attr(root, OBS + "level") == "ERROR"
    assert attr(step, OBS + "output") == row["result"]
    assert json.loads(attr(root, OBS + "metadata.status")) == "uncertain"
    assert (settings.workspace / "count").read_text() == "once\n" and len(script.requests) == 1


async def test_stopped_group_shows_final_states(
    settings: Settings, store: Database, exporter: InMemorySpanExporter, monkeypatch: Any
) -> None:
    async def hold(self: ReadFile, ctx: Context) -> str:
        await packet(store, update(3, "/stop", 7))
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(ReadFile, "execute", hold)
    group = [ToolCallPart("write_file", {"path": "../x", "text": ""}, "w")]
    group += [ToolCallPart("read_file", {"path": str(i)}, str(i)) for i in range(2)]
    await bind(store, update(2, "Прочитай", 7))
    async with tracing.exporting(settings):
        script = Script(ModelResponse(group, finish_reason="tool_call"))
        await Engine(settings, store, script.direct).run(1)
    _, rejected, stopped, root = exporter.get_finished_spans()
    for step, row in zip(
        (rejected, stopped), await store.rows("SELECT state,result FROM calls"), strict=False
    ):
        assert json.loads(attr(step, OBS + "metadata.state")) == row["state"]
        assert attr(step, OBS + "output") == row["result"]
    assert [attr(s, OBS + "status_message") for s in (rejected, stopped, root)] == [
        "rejected",
        "cancelled",
        "cancelled",
    ]
    assert stopped.end_time and root.end_time and stopped.end_time <= root.end_time


async def test_diagnostics_do_not_delay_result(
    settings: Settings, store: Database, exporter: InMemorySpanExporter, monkeypatch: Any
) -> None:
    release = threading.Event()
    send = tracing.Step.update

    def slow(self: tracing.Step, *args: Any) -> None:
        assert release.wait(5)
        send(self, *args)

    monkeypatch.setattr(tracing.Step, "update", slow)
    script = Script(ModelResponse([write()], finish_reason="tool_call"), final())
    async with tracing.exporting(settings):
        work = asyncio.create_task(Engine(settings, store, script.direct).run(await enqueue(store)))
        await wait_db(store, "SELECT 1 FROM inbox WHERE status='done'")
        assert not exporter.get_finished_spans()
        release.set()
        await work
    first, step, last, root = exporter.get_finished_spans()
    assert all(child_of(s, root) for s in (first, step, last))
    ends = [s.end_time or 0 for s in (first, step, last, root)]
    assert ends == sorted(ends) and ends[0]


async def test_shutdown_after_result(
    settings: Settings, store: Database, exporter: InMemorySpanExporter, monkeypatch: Any
) -> None:
    release = threading.Event()
    send = tracing.Step.update

    def slow(self: tracing.Step, *args: Any) -> None:
        assert release.wait(5)
        send(self, *args)

    monkeypatch.setattr(tracing.Step, "update", slow)
    async with tracing.exporting(settings):
        engine = Engine(settings, store, Script(final()).direct)
        work = asyncio.create_task(engine.run(await enqueue(store)))
        await wait_db(store, "SELECT 1 FROM inbox WHERE status='done'")
        work.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
    _, root = exporter.get_finished_spans()
    assert attr(root, OBS + "output") == "Готово"
    assert OBS + "level" not in (root.attributes or {})


async def test_repeated_export_and_foreign_client(
    settings: Settings, store: Database, exporter: InMemorySpanExporter, monkeypatch: Any
) -> None:
    sinks: list[InMemorySpanExporter] = []
    targets: list[tuple[str, str]] = []
    assert settings.langfuse_public_key and settings.langfuse_secret_key
    key = settings.langfuse_public_key.get_secret_value()
    monkeypatch.undo()
    global_provider = otel.get_tracer_provider()

    def client(**options: Any) -> langfuse.Langfuse:
        sinks.append(InMemorySpanExporter())
        result = langfuse_class(**options, span_exporter=sinks[-1])
        assert result._resources
        targets.append((result._resources.base_url, result._resources.secret_key))
        return result

    langfuse_class = langfuse.Langfuse
    monkeypatch.setattr(langfuse, "Langfuse", client)

    with neighbours() as create:
        foreign, foreign_sink = create(key)
        before = sdk_threads()
        for i, url in enumerate(
            ["https://one.invalid", "https://one.invalid", "https://two.invalid"]
        ):
            settings.langfuse_base_url = url
            if i == 2:
                settings.langfuse_secret_key = SecretStr("sk-lf-rotated")
            async with tracing.exporting(settings):
                engine = Engine(settings, store, Script(final(str(i))).direct)
                await engine.run(await enqueue(store, str(i)))
            assert len(sinks) == i + 1
            _, root = sinks[i].get_finished_spans()
            assert attr(root, OBS + "output") == str(i)
        assert targets[0] == targets[1] != targets[2] == ("https://two.invalid", "sk-lf-rotated")
        assert sdk_threads() == before
        assert langfuse.get_client(public_key=key)._resources is foreign._resources
        foreign.start_observation(name="foreign").end()
        foreign.flush()
        assert [s.name for s in foreign_sink.get_finished_spans()] == ["foreign"]
        assert otel.get_tracer_provider() is global_provider


def sdk_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if not t.name.startswith(("asyncio_", "sqlite"))}


LANGFUSE = langfuse.Langfuse  # До подмен в тестах.
type Neighbour = Callable[[str], tuple[langfuse.Langfuse, InMemorySpanExporter]]


@pytest.fixture(scope="module", autouse=True)
def stranger() -> Iterator[None]:
    """Клиент, созданный до всех тестов модуля, остаётся живым, даже если его ключ занимают снова."""
    before, known = sdk_threads(), dict(LangfuseResourceManager._instances)
    with neighbours() as create:
        client, sink = create("pk-lf-foreign")
        yield
        client.start_observation(name="survived").end()
        client.flush()
        assert [s.name for s in sink.get_finished_spans()] == ["survived"]
        assert langfuse.get_client(public_key="pk-lf-foreign")._resources is client._resources
        assert client._resources and not client._resources._shutdown
    assert sdk_threads() == before and LangfuseResourceManager._instances == known


@contextmanager
def neighbours() -> Iterator[Neighbour]:
    """Сторонние клиенты настоящего SDK со своим провайдером и приёмником."""
    made: list[tuple[langfuse.Langfuse, TracerProvider]] = []
    registry = pytest.MonkeyPatch()
    # Под занятым ключом SDK вернул бы чужие ресурсы. Свой реестр оставляет их владельцу.
    registry.setattr(LangfuseResourceManager, "_instances", {})

    def create(key: str) -> tuple[langfuse.Langfuse, InMemorySpanExporter]:
        sink, provider = InMemorySpanExporter(), TracerProvider(shutdown_on_exit=False)
        client = LANGFUSE(
            public_key=key,
            secret_key="foreign",
            base_url="https://foreign.invalid",
            tracer_provider=provider,
            span_exporter=sink,
        )
        made.append((client, provider))
        return client, sink

    try:
        yield create
    finally:
        for client, provider in made:
            own = client._resources
            assert own
            # Сам SDK не закрывает переданный провайдер и кеш промптов.
            client.shutdown()
            provider.shutdown()
            own.prompt_cache._task_manager.shutdown()
            own.httpx_client.close()
        registry.undo()


@pytest.fixture
def neighbour() -> Iterator[Neighbour]:
    with neighbours() as create:
        yield create


def test_neighbours_release_only_their_own(neighbour: Neighbour) -> None:
    outer, sink = neighbour("pk-lf-same")
    before, known = sdk_threads(), dict(LangfuseResourceManager._instances)
    with neighbours() as create:
        inner, _ = create("pk-lf-same")
        create("pk-lf-other")
        assert inner._resources is not outer._resources
        assert len(sdk_threads()) > len(before)
    assert sdk_threads() == before and LangfuseResourceManager._instances == known
    outer.start_observation(name="after").end()
    outer.flush()
    assert [s.name for s in sink.get_finished_spans()] == ["after"]


async def test_failed_flush_releases_threads(
    settings: Settings,
    neighbour: Neighbour,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: Any) -> bool:
        raise RuntimeError("synthetic")

    foreign, sink = neighbour("pk-lf-foreign")
    before = sdk_threads()
    async with tracing.exporting(settings):
        export = tracing._export.get()
        assert export and len(sdk_threads()) > len(before)
        monkeypatch.setattr(export.provider, "force_flush", broken)
    assert sdk_threads() == before
    async with asyncio.timeout(3):
        await asyncio.to_thread(export.close)
    foreign.start_observation(name="after").end()
    foreign.flush()
    assert [s.name for s in sink.get_finished_spans()] == ["after"]


async def test_foreign_span_context(
    settings: Settings, store: Database, neighbour: Neighbour, exporter: InMemorySpanExporter
) -> None:
    foreign, sink = neighbour("pk-lf-foreign")
    script = Script(ModelResponse([write()], finish_reason="tool_call"), final())

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Чужая библиотека внутри нашего шага тоже остаётся в своём трейсе.
        with foreign.start_as_current_observation(name="library"):
            return await script.ask(messages, info)

    job = await enqueue(store)
    async with tracing.exporting(settings):
        with (
            langfuse.propagate_attributes(
                user_id="stranger", session_id="strange", tags=["alien"], metadata={"alien": "yes"}
            ),
            foreign.start_as_current_observation(name="outer") as outer,
        ):
            before = otel.get_current_span()
            await Engine(settings, store, Direct("test", FunctionModel(model))).run(job)
            assert otel.get_current_span() is before
            with pytest.raises(ZeroDivisionError):
                async with tracing.message(store, job):
                    raise ZeroDivisionError
            assert otel.get_current_span() is before
    foreign.flush()
    ours, theirs = exporter.get_finished_spans(), sink.get_finished_spans()
    first, step, last, root, _ = ours
    assert all(child_of(s, root) for s in (first, step, last))
    assert [s.name for s in theirs] == ["library", "library", "outer"]
    data = repr([dict(s.attributes or {}) for s in ours])
    assert "alien" not in data and "strange" not in data
    assert "ganesha" not in repr([dict(s.attributes or {}) for s in theirs])
    assert {attr(s, "session.id") for s in theirs} == {"strange"}
    assert {attr(s, "user.id") for s in theirs} == {"stranger"}
    assert {trace(s) for s in theirs} == {int(outer.trace_id, 16)}
    assert {trace(s) for s in ours} == {trace(root)} != {int(outer.trace_id, 16)}


@pytest.mark.parametrize("earlier", [False, True])
async def test_concurrent_client_with_same_key(
    earlier: bool,
    settings: Settings,
    store: Database,
    neighbour: Neighbour,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert settings.langfuse_public_key and settings.langfuse_secret_key
    key = settings.langfuse_public_key.get_secret_value()
    made = [neighbour(key)] if earlier else []
    own = []
    construct = langfuse.Langfuse
    rival = threading.Thread(target=lambda: made.append(neighbour(key)))

    def client(**options: Any) -> langfuse.Langfuse:
        own.append(construct(**options))
        # Опубликованные ресурсы соседний поток получит без замка. Иначе он ждёт замок SDK.
        rival.start()
        rival.join(0.3)
        return own[0]

    monkeypatch.setattr(langfuse, "Langfuse", client)
    async with tracing.exporting(settings):
        await asyncio.to_thread(rival.join, 5)
        await Engine(settings, store, Script(final()).direct).run(await enqueue(store))
        resources = own[0]._resources
        assert resources and resources.secret_key == settings.langfuse_secret_key.get_secret_value()
        assert resources.base_url == settings.tracing_endpoint
        assert resources.public_key.encode() == key.encode()
        for other, _ in made:
            assert other._resources and other._resources is not resources
            assert other._resources.base_url == "https://foreign.invalid"
        assert langfuse.get_client(public_key=key)._resources is made[0][0]._resources
        assert langfuse.get_client()._resources is made[0][0]._resources
    assert len(exporter.get_finished_spans()) == 2
    other, sink = made[0]
    assert other._resources and not other._resources._shutdown
    other.start_observation(name="after").end()
    other.flush()
    assert [s.name for s in sink.get_finished_spans()] == ["after"]


async def test_real_transport_keeps_credentials(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    sent: list[requests.PreparedRequest] = []

    def send(self: Any, request: requests.PreparedRequest, **_: Any) -> requests.Response:
        sent.append(request)
        response = requests.Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    # Штатный экспортёр SDK вместо приёмника в памяти, подменён только транспорт.
    construct: Any = langfuse.Langfuse
    monkeypatch.setattr(langfuse, "Langfuse", construct.func)
    async with tracing.exporting(settings):
        await Engine(settings, store, Script(final()).direct).run(await enqueue(store))
    public, secret = settings.langfuse_public_key, settings.langfuse_secret_key
    assert sent and public and secret
    pair = f"{public.get_secret_value()}:{secret.get_secret_value()}"
    for request in sent:
        assert request.url == "https://tracing.invalid/api/public/otel/v1/traces"
        assert request.headers["Authorization"] == (
            "Basic " + base64.b64encode(pair.encode()).decode()
        )
        sent_key = request.headers["x-langfuse-public-key"]
        assert str(sent_key).encode() == public.get_secret_value().encode()


async def test_attachment_is_not_sent(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Письмо с вложением прочитано файлом и командой, затем попадает в контекст следующего шага."""
    import requests

    packets: list[bytes] = []

    def send(self: Any, request: requests.PreparedRequest, **_: Any) -> requests.Response:
        assert isinstance(request.body, bytes)
        zipped = request.headers.get("Content-Encoding") == "gzip"
        packets.append(gzip.decompress(request.body) if zipped else request.body)
        response = requests.Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    construct: Any = langfuse.Langfuse
    monkeypatch.setattr(langfuse, "Langfuse", construct.func)
    rows = base64.encodebytes(b"\xff\xd8\xff\xe0" + bytes(range(256))).decode().splitlines()
    mail = "\r\n".join(
        [
            "Subject: Tickets",
            "",
            "Билет во вложении. Regards, Max",
            "postgresql+psycopg://max:SYNTHETIC@db.test/app",
            "--b1",
            "Content-Type: image/jpeg",
            "Content-Transfer-Encoding: base64",
            "",
            *rows,
            "--b1--",
            "Конец письма",
        ]
    )
    (settings.workspace / "mail.eml").write_bytes(mail.encode())
    script = Script(
        call("read_file", "file", path="mail.eml"),
        call("shell", "command", command="cat mail.eml"),
        final("Билет найден"),
    )
    async with tracing.exporting(settings):
        await Engine(settings, store, script.direct).run(await enqueue(store))

    results: list[str] = []
    contexts: list[str] = []
    for packet_ in packets:
        body = packet_.decode(errors="replace")
        assert "SYNTHETIC" not in body and not any(row in body for row in rows)
        for resource in ExportTraceServiceRequest.FromString(packet_).resource_spans:
            for span in (span for scope in resource.scope_spans for span in scope.spans):
                values = {a.key: a.value.string_value for a in span.attributes}
                if values[OBS + "type"] == "generation":
                    messages = json.loads(values[OBS + "input"])
                    contexts.append("".join(m["content"] for m in messages))
                elif span.name in ("read_file", "shell"):
                    results.append(values[OBS + "output"])
    assert len(results) == 2 and len(contexts) == 3
    for text in (*results, max(contexts, key=len)):
        for kept in ("[медиа ", "Билет во вложении. Regards, Max", "@db.test/app", "Конец письма"):
            assert text.count(kept) == (1 if text in results else 2)
    # Модель и журнал получили исходный текст.
    seen = str(script.requests[-1])
    query = "SELECT group_concat(result) FROM calls"
    saved = await store.run(lambda db: str(db.execute(query).fetchone()[0]))
    for source in (seen, saved):
        assert all(source.count(row) == 2 for row in rows) and source.count("SYNTHETIC") == 2


@pytest.mark.parametrize("uploads", ["True", "False"])
async def test_sdk_does_not_upload_media(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    uploads: str,
) -> None:
    """SDK умеет отправлять файлы в обход трейса. Проверяем и очередь, и сами атрибуты."""
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", uploads)
    data = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M1 2L3 4"/></svg>'
    body = base64.b64encode(data).decode()
    head = "data:image/svg+xml;name=study%20draft.svg;base64,"
    async with tracing.exporting(settings):
        export = tracing._export.get()
        own = export.client._resources if export else None
        assert export and own
        queued: list[Any] = []
        monkeypatch.setattr(own._media_upload_queue, "put", lambda item, **_: queued.append(item))
        for n, text in enumerate((body, " " + body, body[:12] + " " + body[12:])):
            job = await enqueue(store, str(n), text=head + text)
            await Engine(settings, store, Script(final()).direct).run(job)
        # Граница SDK закрывает и форму, которую наш фильтр не узнал.
        with export.client.start_as_current_observation(name="direct", as_type="tool") as span:
            span.update(input="data:x;a;b;c;d;e;f;g;base64," + body, output={"kept": "Text"})
        monkeypatch.undo()
    assert not queued
    spans = str([dict(s.attributes or {}) for s in exporter.get_finished_spans()])
    assert not any(body[i : i + 12] in spans for i in range(len(body) - 11))
    assert "[медиа image/svg+xml, 66 байт]" in spans and "Text" in spans


@pytest.mark.parametrize("fault", ["off", "sql", "register", "task", "closed", "busy"])
async def test_diagnostics_cannot_reject_packet(
    fault: str,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await bind(store)
    settings.langfuse_enabled = fault != "off"

    refused: list[str] = []

    def refuse(*_: Any) -> Any:
        refused.append(fault)
        if fault == "closed":
            raise RuntimeError("synthetic")
        error = sqlite3.OperationalError("synthetic")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    if fault == "register":
        monkeypatch.setattr(tracing, "message", refuse)
    elif fault == "task":
        refused = refuse_task("closed.<locals>.write")
    elif fault in ("closed", "busy"):
        monkeypatch.setattr(tracing, "closed", refuse)
    else:
        await store.run(lambda db: db.create_function("max", 1, refuse))
    wire = Wire()
    async with tracing.exporting(settings):
        task = asyncio.create_task(poll(wire.bot, "synthetic_bot", store, settings))
        await wire.input.put([update(2, "Вопрос", 7), update(3, "/stop", 7)])
        async with asyncio.timeout(3):
            while await wire.offsets.get() != 4:
                assert not task.done()
            await wire.input.put([update(4, "Ещё", 7)])
            while await wire.offsets.get() != 5:
                assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    if fault not in ("off", "sql"):
        assert len(refused) == 1 + (fault in ("closed", "busy"))  # По одному на пакет.
    assert await position(store, "telegram:321") == 5
    rows = await store.rows("SELECT status FROM inbox ORDER BY id")
    assert [r[0] for r in rows] == ["cancelled", "done", "queued"]


@pytest.mark.parametrize("command", ["/stop", "/new"])
@pytest.mark.parametrize("outcome", ["commit", "again", "fault", "rollback", "queued"])
async def test_cancel_on_commit_notice(
    outcome: str,
    command: str,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await bind(store)
    wire = Wire()
    batch = [update(2, "Вопрос", 7), update(3, command, 7)]
    if outcome == "rollback":
        await store.execute(
            "CREATE TRIGGER full BEFORE UPDATE ON offsets BEGIN SELECT raise(ABORT,'full'); END"
        )
    if outcome == "fault":
        monkeypatch.setattr(tracing, "closed", lambda *_: 1 / 0)
    loop = asyncio.get_running_loop()
    gate = threading.Event()
    submit = store._pool.submit

    async with tracing.exporting(settings):
        task = asyncio.create_task(poll(wire.bot, "synthetic_bot", store, settings))
        assert await wire.offsets.get() == 2

        def execute(operation: Callable[[], Any]) -> Any:
            try:
                return operation()
            finally:
                # Отмена обгоняет доставку результата уже завершённой транзакции.
                loop.call_soon_threadsafe(task.cancel)
                gate.wait(0.05)
                if outcome == "again":
                    loop.call_soon_threadsafe(task.cancel)
                    gate.wait(0.05)

        def interrupted(operation: Callable[[], Any]) -> Any:
            monkeypatch.setattr(store._pool, "submit", submit)
            if outcome == "queued":
                submit(gate.wait, 0.05)
                loop.call_soon(task.cancel)
                return submit(operation)
            return submit(execute, operation)

        monkeypatch.setattr(store._pool, "submit", interrupted)
        await wire.input.put(batch)
        with pytest.raises(asyncio.CancelledError):
            await task
    rows = await store.rows("SELECT status FROM inbox WHERE actor='owner'")
    roots = exporter.get_finished_spans()
    if outcome in ("rollback", "queued"):
        assert not rows and not roots and await position(store, "telegram:321") == 2
        return
    assert [r[0] for r in rows] == ["cancelled"] and await position(store, "telegram:321") == 4
    if outcome == "fault":
        assert not roots
    else:
        [root] = roots
        assert json.loads(attr(root, OBS + "metadata.status")) == "cancelled"
    await packet(store, *batch)
    assert len(await store.rows("SELECT id FROM inbox")) == 2


async def test_cancel_while_disk_is_full(
    settings: Settings, store: Database, exporter: InMemorySpanExporter
) -> None:
    await bind(store)
    wire = Wire()
    attempted = asyncio.Event()
    loop = asyncio.get_running_loop()

    def observe_sql(sql: str) -> None:
        if sql.lstrip().startswith("INSERT INTO inbox"):
            loop.call_soon_threadsafe(attempted.set)

    await store.run(lambda db: db.execute("PRAGMA max_page_count=1").fetchone())
    await store.run(lambda db: db.set_trace_callback(observe_sql))
    async with tracing.exporting(settings):
        task = asyncio.create_task(poll(wire.bot, "synthetic_bot", store, settings))
        texts = [update(i, "а" * 4000, 7) for i in range(2, 8)]
        await wire.input.put([*texts, update(8, "/stop", 7)])
        await attempted.wait()
        await store.rows("SELECT 1")  # Попытка откатилась, идёт пауза в 2 с перед повтором.
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=1)
        assert done and task.cancelled()
    assert not exporter.get_finished_spans()
    assert not await store.rows("SELECT 1 FROM inbox")


@pytest.mark.parametrize("cancels", [1, 2])
async def test_cancel_during_connect(
    cancels: int,
    settings: Settings,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = sdk_threads()
    created, release = threading.Event(), threading.Event()
    exports: list[tracing.Export] = []
    connect = tracing.connect

    def held(config: Settings) -> tracing.Export:
        exports.append(connect(config))
        created.set()
        assert release.wait(5)
        return exports[-1]

    monkeypatch.setattr(tracing, "connect", held)

    async def start() -> None:
        async with tracing.exporting(settings):
            raise AssertionError

    for number in range(3):
        created.clear()
        release.clear()
        task = asyncio.create_task(start())
        assert await asyncio.to_thread(created.wait, 5)
        for _ in range(cancels):
            task.cancel()
            await asyncio.sleep(0)
        asyncio.get_running_loop().call_later(0.02, release.set)
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(release.wait, 5)
        resources = exports[number].client._resources
        assert resources and resources._shutdown
    assert sdk_threads() == before


@pytest.mark.parametrize("cancels", [1, 2])
async def test_cancel_during_export_exit(
    cancels: int,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = sdk_threads()
    entered, release = threading.Event(), threading.Event()
    send = tracing.Step.update

    def slow(self: tracing.Step, *args: Any) -> None:
        entered.set()
        assert release.wait(5)
        send(self, *args)

    monkeypatch.setattr(tracing.Step, "update", slow)
    await bind(store, update(2, "Вопрос", 7), update(3, "/stop", 7))

    async def work() -> None:
        async with tracing.exporting(settings):
            tracing.closed(store, [1])

    task = asyncio.create_task(work())
    assert await asyncio.to_thread(entered.wait, 5)
    for _ in range(cancels):
        task.cancel()
        await asyncio.sleep(0)
    asyncio.get_running_loop().call_later(0.02, release.set)
    with pytest.raises(asyncio.CancelledError):
        await task
    [root] = exporter.get_finished_spans()
    assert attr(root, OBS + "input") == "Вопрос"
    assert sdk_threads() == before


@pytest.mark.parametrize("failure", ["missing", "unauthorized", "forbidden", "network", "later"])
async def test_codex_profile_lost(
    failure: str,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.model = "openai-codex:gpt-6.3-astra"
    profile = settings.home / "codex.json"
    await CodexProfile(profile).save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    sent: list[str] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        if failure == "network":
            raise httpx2.ConnectError("synthetic")
        if failure == "later" and len(sent) == 1:
            return test_direct.stream(request)
        if failure == "forbidden":
            return httpx2.Response(403, json={"error": {"message": "denied"}})
        profile.unlink()  # Повторная загрузка упадёт уже после HTTP.
        return httpx2.Response(401, json={"error": {"message": "expired"}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(
        "ganesha.direct.OpenAICodexProvider", partial(OpenAICodexProvider, http_client=client)
    )
    async with tracing.exporting(settings), Router(settings, store) as router:
        await router.select(None)
        if failure == "missing":
            profile.unlink()
        engine = Engine(settings, store, router, (ReadFile,))
        await engine.run(await enqueue(store))
        if failure == "later":
            await engine.run(await enqueue(store, "2"))
    spans = exporter.get_finished_spans()
    *steps, root = spans[2:] if failure == "later" else spans
    assert len(sent) == {"missing": 0, "later": 2}.get(failure, 1)
    assert [s.name for s in steps] == ([] if failure == "missing" else ["generate-response"])
    [row] = await store.rows("SELECT status,answer FROM inbox ORDER BY id DESC LIMIT 1")
    assert row["status"] == "failed" and attr(root, OBS + "output") == row["answer"]
    assert attr(root, OBS + "level") == "ERROR"
    # Местный журнал остаётся осторожным, трассировка его не уточняет.
    [cost] = await store.rows("SELECT state FROM costs ORDER BY id DESC LIMIT 1")
    assert cost[0] == ("rejected" if failure == "forbidden" else "unknown")


TOKEN, RESPONSES = "/oauth/token", "/backend-api/codex/responses"


@pytest.mark.parametrize(
    ("moment", "paths"),
    [
        ("load", []),
        ("reload", []),
        ("refresh", [TOKEN]),
        ("refreshed", [TOKEN, RESPONSES]),
        ("request", [RESPONSES]),
    ],
)
async def test_stop_around_first_codex_request(
    moment: str,
    paths: list[str],
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.model = "openai-codex:gpt-6.3-astra"
    await CodexProfile(settings.home / "codex.json").save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    sent: list[str] = []

    async def stopped() -> Any:
        await packet(store, update(3, "/stop", 7))
        await asyncio.Event().wait()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        if request.url.path == TOKEN and moment == "refreshed":
            return httpx2.Response(200, json={"access_token": "new", "refresh_token": "new"})
        raise AssertionError(await stopped())

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(
        "ganesha.direct.OpenAICodexProvider", partial(OpenAICodexProvider, http_client=client)
    )
    if moment in ("reload", "refresh", "refreshed"):
        monkeypatch.setattr(OpenAICodexProvider, "_is_stale", lambda _: True)
    # Первое чтение при выборе модели, второе у провайдера, третье перед обновлением.
    last = {"load": 2, "reload": 3}.get(moment)
    check = CodexProfile.load
    loads: list[CodexProfile] = []

    async def load(self: CodexProfile) -> Any:
        loads.append(self)
        return await (stopped() if len(loads) == last else check(self))

    monkeypatch.setattr(CodexProfile, "load", load)
    await bind(store, update(2, "Вопрос", 7))
    async with tracing.exporting(settings), Router(settings, store) as router:
        await Engine(settings, store, router, (ReadFile,)).run(1)
    *steps, root = exporter.get_finished_spans()
    assert sent == paths and (last is None or len(loads) == last)
    assert [s.name for s in steps] == ["generate-response"] * paths.count(RESPONSES)
    assert json.loads(attr(root, OBS + "metadata.status")) == "cancelled"
    assert [r[0] for r in await store.rows("SELECT state FROM costs")] == ["unknown"]


async def test_parallel_codex_requests_are_marked_separately(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.model = "openai-codex:gpt-6.3-astra"
    await CodexProfile(settings.home / "codex.json").save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    sent: list[str] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        if request.url.path == TOKEN:
            return httpx2.Response(200, json={"access_token": "synthetic", "refresh_token": "new"})
        return test_direct.stream(request)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(
        "ganesha.direct.OpenAICodexProvider", partial(OpenAICodexProvider, http_client=client)
    )
    monkeypatch.setattr(OpenAICodexProvider, "_is_stale", lambda _: True)
    check = CodexProfile.load
    loads: list[CodexProfile] = []

    async def load(self: CodexProfile) -> Any:
        loads.append(self)
        if len(loads) == 3:
            # Второй ход уже начал свой запрос и ждёт общего обновления.
            await wait_db(store, "SELECT 1 FROM costs WHERE id=2")
            await packet(store, update(4, "/stop", 7))
            await asyncio.Event().wait()
        return await check(self)

    monkeypatch.setattr(CodexProfile, "load", load)
    await bind(store, update(2, "Первый", 7), update(3, "Второй", 8))
    async with tracing.exporting(settings), Router(settings, store) as router:
        engine = Engine(settings, store, router, (ReadFile,))
        async with asyncio.timeout(5):
            await asyncio.gather(engine.run(1), engine.run(2))
    spans = exporter.get_finished_spans()
    roots = {attr(s, OBS + "input"): s for s in spans if s.name == "answer-message"}
    [step] = [s for s in spans if s.name == "generate-response"]
    assert sent == [TOKEN, RESPONSES] and child_of(step, roots["Второй"])
    assert json.loads(attr(roots["Первый"], OBS + "metadata.status")) == "cancelled"
    assert json.loads(attr(roots["Второй"], OBS + "metadata.status")) == "done"


@pytest.mark.parametrize("failure", [None, 401, 403, "network"])
async def test_external_codex_client_is_generation(
    failure: int | str | None,
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
) -> None:
    sent: list[str] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        if failure == "network":
            raise httpx2.ConnectError("synthetic")
        if isinstance(failure, int):
            return httpx2.Response(failure, json={"error": {"message": "denied"}})
        return test_direct.stream(request)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        api = AsyncOpenAI(
            api_key="synthetic",
            base_url="https://codex.invalid/codex",
            http_client=http,
            max_retries=0,
            default_headers={"chatgpt-account-id": "test"},
        )
        codex = CodexModel("gpt-6.3-astra", provider=OpenAICodexProvider(openai_client=api))
        direct = Direct("openai-codex:gpt-6.3-astra", codex, stream=True)
        async with tracing.exporting(settings):
            await Engine(settings, store, direct, (ReadFile,)).run(await enqueue(store))
        assert not http.event_hooks["request"]
    step, root = exporter.get_finished_spans()
    assert sent == ["/codex/responses"] and not await store.rows("SELECT 1 FROM costs")
    assert step.name == "generate-response" and child_of(step, root)
    for span in (step, root):
        assert (OBS + "level" in (span.attributes or {})) == bool(failure)


async def test_broken_update_keeps_filter(
    settings: Settings,
    store: Database,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langfuse._client.span import LangfuseGeneration

    def broken(*_: Any, **__: Any) -> None:
        raise ValueError("synthetic")

    monkeypatch.setattr(LangfuseGeneration, "update", broken)
    await bind(store)
    await bg.start(store, settings, "task")
    tariffs, settings.tariffs = settings.tariffs, {}
    async with tracing.exporting(settings), Router(settings, store) as router:
        router.models[bg.MODEL] = Script(final()).direct
        await bg.launch(Engine(settings, store, router))
        assert not await store.rows("SELECT 1 FROM costs")
        settings.tariffs = tariffs
        await Engine(settings, store, router).run(await enqueue(store))
    refused, real, answered = exporter.get_finished_spans()
    assert [s.name for s in (refused, real, answered)] == [
        "run-task",
        "generate-response",
        "answer-message",
    ]
    assert attr(refused, OBS + "level") == "ERROR" and child_of(real, answered)
    assert len(await store.rows("SELECT 1 FROM costs")) == 1

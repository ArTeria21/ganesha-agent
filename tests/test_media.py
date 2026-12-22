import asyncio
import base64
import json
import os
import shutil
import subprocess
from collections.abc import AsyncGenerator, Callable, Coroutine
from functools import partial
from typing import Any, cast
from unittest.mock import AsyncMock, call

import aiohttp
import httpx2
import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError, TelegramRetryAfter
from aiogram.methods import GetFile, TelegramMethod
from aiogram.types import BufferedInputFile, File, Update
from multidict import CIMultiDict
from pydantic import SecretStr
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_delivery import Documents
from test_models import fixture
from test_telegram import ADDRESS, Wire, bind, packet, running, update, wait_db

from ganesha.artifacts import Artifact
from ganesha.config import Settings, Tariff
from ganesha.costs import Unavailable
from ganesha.db import Database
from ganesha.delivery import deliver
from ganesha.direct import Direct, Router
from ganesha.engine import Engine
from ganesha.inbox import position
from ganesha.media import OpenMedia, RememberVoice
from ganesha.media_api import GenerateImage
from ganesha.media_codec import MAX_INPUT, inspect_media
from ganesha.telegram import download
from ganesha.tools import ReadFile, WriteFile
from ganesha.work import recover

MODEL = "google:test-native"
TOPIC = 12
ROUTE = ADDRESS.route(TOPIC)
MEDIA = {"file_id": "secret-handle", "file_unique_id": "unique"}
VOICE = {**MEDIA, "duration": 2}
SPEECH = "В субботу после двух."
SAMPLE = {
    "text": SPEECH,
    "usage": {
        "type": "tokens",
        "input_tokens": 30,
        "input_token_details": {"audio_tokens": 25, "text_tokens": 5},
        "output_tokens": 5,
        "total_tokens": 35,
    },
}


def sample(source: str, *args: str) -> bytes:
    if not shutil.which("ffmpeg"):
        pytest.skip("Для мультимедиа нужен ffmpeg")
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", source, *args, "pipe:1"],
        env={"PATH": os.environ.get("PATH", os.defpath)},
        timeout=20,
    )


@pytest.fixture(scope="module")
def voice() -> bytes:
    return sample(
        "sine=frequency=110:sample_rate=16000:duration=1",
        "-c:a",
        "libopus",
        "-b:a",
        "16k",
        "-f",
        "ogg",
    )


@pytest.fixture(scope="module")
def images() -> dict[str, bytes]:
    return {
        f"pic-{i}": sample(
            f"color={color}:s=64x64:d=0.1", "-frames:v", "1", "-c:v", codec, "-f", "image2pipe"
        )
        for i, (color, codec) in enumerate([("red", "mjpeg"), ("blue", "png")], 2)
    }


def photo(number: int, caption: str = "") -> Update:
    pic = {**MEDIA, "height": 3, "width": 3}
    return update(
        number,
        "",
        TOPIC,
        photo=[pic, {**pic, "width": 30, "file_id": f"pic-{number}"}],
        media_group_id="g1",
        caption=caption,
    )


class DownloadWire(Wire):
    def __init__(self, body: bytes) -> None:
        super().__init__()
        self.data = body
        self.fetched: list[str] = []

    async def make_request[T](
        self,
        bot: Bot,
        method: TelegramMethod[T],
        timeout: int | None = None,  # noqa: ASYNC109
    ) -> T:
        if isinstance(method, GetFile):
            self.fetched.append(method.file_id)
            return cast(T, File(**MEDIA, file_size=len(self.data), file_path="telegram-path"))
        return await super().make_request(bot, method, timeout)

    async def stream_content(self, *args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
        if not self.data:
            raise TimeoutError("321:TEST_ONLY")
        yield self.data[:10]
        yield self.data[10:]


class Conversation:
    def __init__(self, settings: Settings, blobs: dict[str, bytes], *calls: ToolCallPart) -> None:
        self.settings = settings
        settings.album_wait = 0.01
        self.downloads: list[str] = []
        self.requests: list[list[ModelMessage]] = []
        self.calls = list(calls)
        self.blobs = blobs

    async def read(self, key: str, expected: int | None) -> bytes:
        self.downloads.append(key)
        return self.blobs[key]

    def engine(self, store: Database, name: str = MODEL) -> Engine:
        async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.requests.append(messages)
            if self.calls:
                return ModelResponse([self.calls.pop(0)], finish_reason="tool_call")
            return ModelResponse([TextPart("Ответ")], finish_reason="stop")

        return Engine(
            self.settings,
            store,
            Direct(name, FunctionModel(answer)),
            (OpenMedia, RememberVoice, ReadFile, GenerateImage),
            self.read,
        )

    def inputs(self, index: int = -1) -> list[bytes]:
        return [
            content.data
            for message in self.requests[index]
            for part in message.parts
            if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
            for content in part.content
            if isinstance(content, BinaryContent)
        ]


def api(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx2.Request], httpx2.Response]
    | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]],
) -> None:
    monkeypatch.setattr(
        "ganesha.media_api.transport",
        lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(handler), trust_env=False),
    )


def stt(settings: Settings) -> None:
    settings.stt_model = "gpt-4o-mini-transcribe"
    settings.voice_mode = "stt"
    settings.openai_api_key = SecretStr("test-key")
    settings.tariffs["openai:" + settings.stt_model] = Tariff.model_validate(
        {"context": 100000, "input": 1, "output": 2}
    )


async def test_album_caption_speech_and_late_reply(
    settings: Settings, store: Database, voice: bytes, images: dict[str, bytes]
) -> None:
    settings.voice_mode = "native"
    settings.native_audio_models = MODEL
    wire = Wire()
    ctx = Conversation(
        settings,
        {"secret-handle": voice, **images},
        ToolCallPart("remember_voice", {"number": 3, "note": "Только после 15:00"}),
    )
    await bind(store)
    async with running(ctx.engine(store), wire):
        wire.input.put_nowait([photo(2, "Витрина"), photo(3), update(4, "", TOPIC, voice=VOICE)])
        await wait_db(store, "SELECT 1 FROM inbox WHERE id=3 AND status='done'")
        assert (await wire.sent.get()).text == "Ответ"
        previous = photo(2).message
        ctx.calls.append(ToolCallPart("open_media", {"number": 1}))
        wire.input.put_nowait([update(5, "А на предыдущем?", TOPIC, reply_to_message=previous)])
        await wait_db(store, "SELECT 1 FROM inbox WHERE id=4 AND status='done'")
    assert ctx.downloads == ["pic-2", "pic-3", "secret-handle"]
    assert (
        ctx.inputs(0) == [*images.values(), voice]
        and ctx.inputs(1) == list(images.values())
        and ctx.inputs(2) == []
    )
    assert ctx.inputs(3) == [images["pic-2"]]
    prompt = repr(ctx.requests[2])
    for text in (
        "Витрина",
        "альбом №1",
        "В ответ на вложение №1",
        "А на предыдущем?",
        "Только после 15:00",
        "audio/ogg",
    ):
        assert text in prompt
    assert "secret-handle" not in repr(ctx.requests)
    assert await position(store, ADDRESS.source) == 6
    assert not await store.rows("SELECT 1 FROM outbox WHERE kind='transcript'")
    assert len(await store.rows("SELECT job FROM media WHERE heard IS NOT NULL")) == 3
    assert not await store.rows("SELECT 1 FROM costs")


async def test_native_incompatible_and_manual_retry(settings: Settings, voice: bytes) -> None:
    settings.voice_mode = "native"
    settings.native_audio_models = MODEL
    ctx = Conversation(settings, {"secret-handle": voice})
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "", TOPIC, voice=VOICE))
        await ctx.engine(db, "anthropic:no-voice").run(1)
        assert not ctx.requests
        assert "/retry 1" in (await db.rows("SELECT answer FROM inbox"))[0][0]
    async with Database(settings.database) as db:
        await db.run(recover)
        await packet(db, update(3, "/retry 1", TOPIC), update(4, "/retry 1", TOPIC))
        await ctx.engine(db).run(2)
        assert ctx.inputs() == [voice] and len(ctx.downloads) == 1
        await packet(db, update(5, "Продолжим", TOPIC))
        await ctx.engine(db, "anthropic:no-voice").run(4)
        assert ctx.inputs() == [] and "без заметки" in repr(ctx.requests[-1])
        assert not await db.rows("SELECT 1 FROM costs")


@pytest.mark.parametrize("interrupt", [False, True])
async def test_stt_retry_same_recording(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, voice: bytes, interrupt: bool
) -> None:
    stt(settings)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer synthetic-other")
    sent: list[httpx2.Request] = []
    ready = asyncio.Event()

    async def respond(req: httpx2.Request) -> httpx2.Response:
        sent.append(req)
        if len(sent) == 1:
            ready.set()
            if interrupt:
                await asyncio.Future[None]()
            return httpx2.Response(429, json={"error": {"message": "secret-error"}})
        return httpx2.Response(200, json=SAMPLE)

    api(monkeypatch, respond)
    ctx = Conversation(settings, {"secret-handle": voice})
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "", TOPIC, voice=VOICE))
        task = asyncio.create_task(ctx.engine(db).run(1))
        async with asyncio.timeout(5):
            await ready.wait()
        if interrupt:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
    async with Database(settings.database) as db:
        await db.run(recover)
        await ctx.engine(db).run(1)
        assert len(sent) == 1 and not ctx.requests
        answer = (await db.rows("SELECT answer FROM inbox"))[0][0]
        assert "secret-error" not in answer and "/retry 1" in answer
        await packet(db, update(3, "/retry 1", TOPIC))
        await ctx.engine(db).run(2)
        assert len(ctx.downloads) == 1 and len(ctx.requests) == 1
        assert ctx.inputs() == [] and SPEECH in repr(ctx.requests[0])
        assert [r[0] for r in await db.rows("SELECT state FROM costs ORDER BY id")] == [
            "unknown" if interrupt else "rejected",
            "estimated",
        ]
        assert (await db.rows("SELECT amount FROM costs WHERE id=2"))[0][0] == 40
        assert all(
            req.url.path == "/v1/audio/transcriptions"
            and voice in req.content
            and req.headers["authorization"] == "Bearer test-key"
            for req in sent
        )
        await packet(db, update(4, "/retry 2", TOPIC))
        assert not await db.rows("SELECT 1 FROM inbox WHERE id=3 AND actor='owner'")
        assert len(await db.rows("SELECT 1 FROM outbox WHERE kind='transcript'")) == 1


async def test_correction_during_transcription(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, voice: bytes
) -> None:
    stt(settings)
    started = asyncio.Event()
    go = asyncio.Event()

    async def respond(req: httpx2.Request) -> httpx2.Response:
        started.set()
        await go.wait()
        return httpx2.Response(200, json=SAMPLE)

    api(monkeypatch, respond)
    wire = DownloadWire(voice)
    await bind(store)
    ctx = Conversation(settings, {})
    engine = ctx.engine(store)
    engine.download = None
    async with running(engine, wire):
        wire.input.put_nowait([update(2, "", TOPIC, voice=VOICE)])
        await started.wait()
        wire.input.put_nowait([update(3, "Нет, после трёх", TOPIC), update(4, "Другое", 17)])
        assert (await wire.sent.get()).message_thread_id == 17
        go.set()
        assert (await wire.sent.get()).text == "🎙 " + SPEECH
        assert (await wire.sent.get()).text == "Ответ"
    assert len(ctx.requests) == 2 and "Другое" not in repr(ctx.requests[-1])
    assert SPEECH in repr(ctx.requests[-1]) and "после трёх" in repr(ctx.requests[-1])
    assert wire.fetched == ["secret-handle"]
    assert len(await store.rows("SELECT 1 FROM costs")) == 1


async def test_voice_recovers_from_broken_stream(
    settings: Settings, store: Database, voice: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    class BrokenStream(DownloadWire):
        async def stream_content(self, *args: Any, **kwargs: Any) -> AsyncGenerator[bytes]:
            if len(self.fetched) == 1:
                yield self.data[:10]
                raise TimeoutError("321:TEST_ONLY")
            yield self.data

    settings.voice_mode = "native"
    settings.native_audio_models = MODEL
    wire = BrokenStream(voice)
    ctx = Conversation(settings, {})
    engine = ctx.engine(store)
    engine.download = None
    await bind(store)
    async with running(engine, wire):
        wire.input.put_nowait([update(2, "", TOPIC, voice=VOICE)])
        assert (await wire.sent.get()).text == "Ответ"
    assert wire.fetched == ["secret-handle"] * 2
    assert len(ctx.requests) == 1 and ctx.inputs() == [voice]
    assert len(await store.rows("SELECT 1 FROM outbox WHERE kind='text'")) == 1
    assert "TimeoutError" in caplog.text
    assert "TEST_ONLY" not in caplog.text and "secret-handle" not in caplog.text


async def test_download_rate_limit_then_short_read(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    wire = DownloadWire(b"complete")
    method = GetFile(file_id="abc")
    get = AsyncMock(
        side_effect=[
            TelegramRetryAfter(method, "limited", retry_after=7),
            File(**MEDIA, file_path="first", file_size=None),
            File(**MEDIA, file_path="second", file_size=None),
        ]
    )
    monkeypatch.setattr(wire.bot, "get_file", get)

    async def stream(*, url: str, **kwargs: Any) -> AsyncGenerator[bytes]:
        yield b"short" if url.endswith("/first") else wire.data

    monkeypatch.setattr(wire, "stream_content", stream)
    assert await download(wire.bot, "abc", len(wire.data)) == wire.data
    assert sleep.await_args_list == [call(7), call(2)]


@pytest.mark.parametrize("status, attempts", [(403, 1), (429, 3), (503, 3)])
async def test_download_http_status(
    monkeypatch: pytest.MonkeyPatch, status: int, attempts: int
) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    wire = DownloadWire(b"audio")
    failure = aiohttp.ClientResponseError(
        AsyncMock(), (), status=status, headers=CIMultiDict({"Retry-After": "9"})
    )
    monkeypatch.setattr(wire.bot, "download_file", AsyncMock(side_effect=failure))
    with pytest.raises(Unavailable):
        await download(wire.bot, "abc")
    assert len(wire.fetched) == attempts
    assert sleep.await_args_list == [call(9)] * (attempts - 1)


@pytest.mark.parametrize("restart", [False, True])
async def test_interrupt_voice_download(
    settings: Settings, voice: bytes, monkeypatch: pytest.MonkeyPatch, restart: bool
) -> None:
    settings.voice_mode = "native"
    settings.native_audio_models = MODEL
    wire = DownloadWire(voice)
    waiting = asyncio.Event()
    ctx = Conversation(settings, {})
    original = wire.bot.get_file

    async def busy(file_id: str, **kwargs: Any) -> File:
        waiting.set()
        raise TelegramRetryAfter(GetFile(file_id=file_id), "limited", retry_after=60)

    monkeypatch.setattr(wire.bot, "get_file", busy)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "", TOPIC, voice=VOICE))
        engine = ctx.engine(db)
        engine.download = partial(download, wire.bot)
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            worker = group.create_task(engine.run(1))
            await waiting.wait()
            if restart:
                worker.cancel()
            else:
                await packet(db, update(3, "/stop", TOPIC))
        assert not ctx.requests and not wire.fetched
    monkeypatch.setattr(wire.bot, "get_file", original)
    async with Database(settings.database) as db:
        await db.run(recover)
        engine = ctx.engine(db)
        engine.download = partial(download, wire.bot)
        await engine.run(1)
        assert len(ctx.requests) == len(wire.fetched) == int(restart)


async def test_download_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = DownloadWire(b"")
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with monkeypatch.context() as patch:
        method = GetFile(file_id="abc")
        for error, attempts in [
            (TelegramBadRequest(method, "bad file"), 1),
            (TelegramRetryAfter(method, "limited", retry_after=120), 1),
            (TelegramNetworkError(method, "disconnected"), 3),
        ]:
            get = AsyncMock(side_effect=error)
            patch.setattr(wire.bot, "get_file", get)
            with pytest.raises(Unavailable):
                await download(wire.bot, "abc")
            assert get.await_count == attempts
        assert sleep.await_args_list == [call(1), call(2)]
    with pytest.raises(Unavailable, match="загрузить") as failed:
        await download(wire.bot, "abc")
    assert "TEST_ONLY" not in str(failed.value)
    assert len(wire.fetched) == 3


async def test_media_limits(settings: Settings, store: Database) -> None:
    for data, kind in [(b"OggS bad", "voice"), (b"abc", "photo"), (b"", "document")]:
        with pytest.raises(Unavailable):
            await inspect_media(data, kind)
    ctx = Conversation(settings, {})
    await bind(store, update(2, "", TOPIC, document={**MEDIA, "file_size": MAX_INPUT + 1}))
    await ctx.engine(store).run(1)
    assert not ctx.downloads and not ctx.requests
    assert "20 МБ" in (await store.rows("SELECT answer FROM inbox"))[0][0]


async def test_document_is_data_not_command(settings: Settings, store: Database) -> None:
    ctx = Conversation(
        settings, {"secret-handle": b"Version 5"}, ToolCallPart("open_media", {"number": 1})
    )
    await bind(
        store,
        update(2, "", TOPIC, document={**MEDIA, "file_name": "../../file.txt"}, caption="/stop"),
    )
    await ctx.engine(store).run(1)
    assert "/stop" in repr(ctx.requests[0])
    assert not list(settings.workspace.iterdir())
    assert "Version 5" in repr(ctx.requests[1])
    for msg, job in [
        (update(3, "Другой", 13), 2),
        (update(4, "/new", TOPIC), 3),
        (update(5, "Покажи", TOPIC), 4),
    ]:
        await packet(store, msg)
        if job != 3:
            ctx.calls.append(ToolCallPart("open_media", {"number": 1}))
            await ctx.engine(store).run(job)
            assert "Вложение недоступно" in repr(ctx.requests[-1])
            assert "Version 5" not in repr(ctx.requests[-1])
    artifact = Artifact.model_validate_json((await store.rows("SELECT artifact FROM media"))[0][0])
    assert artifact.load(store.path.parent) == b"Version 5"


@pytest.mark.parametrize("code", [200, 400, 504])
async def test_image_api_and_delivery(
    settings: Settings,
    store: Database,
    monkeypatch: pytest.MonkeyPatch,
    images: dict[str, bytes],
    code: int,
) -> None:
    calls: list[httpx2.Request] = []

    def respond(req: httpx2.Request) -> httpx2.Response:
        calls.append(req)
        return httpx2.Response(
            code,
            json={
                "data": [
                    {
                        "b64_json": base64.b64encode(images["pic-3"]).decode(),
                        "media_type": "image/png",
                    }
                ],
                "usage": {"cost": 0.0123},
            },
        )

    api(monkeypatch, respond)
    settings.openrouter_api_key = SecretStr("test")
    settings.image_model = "openrouter:publisher/model"
    ctx = Conversation(settings, {}, ToolCallPart("generate_image", {"prompt": "Слон"}))
    await bind(store, update(2, "Нарисуй слона", TOPIC))
    await ctx.engine(store).run(1)
    assert len(calls) == 1 and calls[0].url.path == "/api/v1/images"
    assert json.loads(calls[0].content) == {"model": "publisher/model", "prompt": "Слон"}
    await store.run(recover)
    wire = Documents()
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    (row,) = await store.rows("SELECT amount,state FROM costs")
    if code == 200:
        assert row[0] == 12300 and row[1] == "billed"
        (sent,) = wire.documents
        assert sent.message_thread_id == TOPIC and isinstance(sent.document, BufferedInputFile)
        assert sent.document.data == images["pic-3"]
    else:
        assert not wire.documents and row[1] == ("rejected" if code == 400 else "unknown")
        assert (await store.rows("SELECT status FROM inbox WHERE id=1"))[0][0] == (
            "uncertain" if code == 504 else "done"
        )


@pytest.mark.parametrize("provider", ["google", "openai"])
async def test_mixed_http(
    settings: Settings, store: Database, voice: bytes, images: dict[str, bytes], provider: str
) -> None:
    ctx = Conversation(settings, {"secret-handle": voice, **images})
    sent: list[bytes] = []

    def answer(req: httpx2.Request) -> httpx2.Response:
        sent.append(req.content)
        return httpx2.Response(200, json=fixture(req.url.host, False, False))

    setattr(settings, provider + "_api_key", SecretStr("api-test"))
    settings.voice_mode = "native"
    settings.model = provider + (
        ":gemini-3.5-flash-lite" if provider == "google" else ":gpt-6.3-astra"
    )
    settings.native_audio_models = settings.model
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(answer), timeout=120) as client,
        Router(settings, store) as router,
    ):
        router.clients[provider] = client
        await bind(store, photo(2, "Витрина"), photo(3), update(4, "", TOPIC, voice=VOICE))
        engine = Engine(settings, store, router, download=ctx.read)
        for i in range(1, 4):
            await engine.run(i)
        await packet(store, update(5, "Дальше", TOPIC))
        await engine.run(4)
    assert len(sent) == 2
    for data in [*images.values(), voice]:
        encoded = (base64.urlsafe_b64encode if provider == "google" else base64.b64encode)(data)
        assert encoded in sent[0] and encoded not in sent[1]
    assert b"secret-handle" not in sent[0]
    assert (await store.rows("SELECT status FROM inbox WHERE id=3"))[0][0] == "done"


async def test_stop_during_stt(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, voice: bytes
) -> None:
    stt(settings)
    started = asyncio.Event()

    async def hold(req: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.Future[None]()
        raise AssertionError

    api(monkeypatch, hold)
    ctx = Conversation(settings, {"secret-handle": voice})
    await bind(store, update(2, "", TOPIC, voice=VOICE))
    async with asyncio.timeout(5):
        async with asyncio.TaskGroup() as group:
            group.create_task(ctx.engine(store).run(1))
            await started.wait()
            await packet(store, update(3, "/stop", TOPIC))
    await store.run(recover)
    await packet(store, update(4, "/retry 1", TOPIC))
    assert not ctx.requests and not await store.rows("SELECT 1 FROM inbox WHERE status='queued'")
    assert (await store.rows("SELECT state FROM costs"))[0][0] == "unknown"
    assert not await store.rows("SELECT 1 FROM outbox WHERE kind='transcript'")


@pytest.mark.parametrize("case", ["corrupt", "lost", "stop", "restart", "parallel"])
async def test_paid_image_once(
    settings: Settings,
    store: Database,
    monkeypatch: pytest.MonkeyPatch,
    images: dict[str, bytes],
    case: str,
) -> None:
    ready = asyncio.Event()
    release = asyncio.Event()
    settings.image_model = "openrouter:publisher/model"
    settings.openrouter_api_key = SecretStr("test")
    attempts = 0

    async def respond(req: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        ready.set()
        if case == "parallel":
            await release.wait()
        data = b"corrupt" if case == "corrupt" else images["pic-3"]
        return httpx2.Response(
            200,
            json={
                "usage": {"cost": 0.0123},
                "data": [{"b64_json": base64.b64encode(data).decode(), "media_type": "image/png"}],
            },
        )

    api(monkeypatch, respond)
    seen = 0

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal seen
        seen += 1
        if seen == 1 or (seen == 2 and case == "corrupt") or (seen == 3 and case == "restart"):
            return ModelResponse(
                [ToolCallPart("generate_image", {"prompt": "Слон"}, str(seen))],
                finish_reason="tool_call",
            )
        if seen == 2:
            if case == "restart":
                release.set()
                await asyncio.Future[None]()
            if case in ("stop", "lost"):
                raise Unavailable("Потеряно соединение")
        return ModelResponse([TextPart("Ответ")], finish_reason="stop")

    await bind(store, update(2, "Нарисуй слона", TOPIC))
    engine = Engine(settings, store, Direct("test", FunctionModel(answer)), (GenerateImage,))
    if case == "restart":
        task = asyncio.create_task(engine.run(1))
        async with asyncio.timeout(3):
            await release.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await store.run(recover)
    if case == "parallel":
        async with asyncio.TaskGroup() as work:
            work.create_task(engine.run(1))
            try:
                async with asyncio.timeout(2):
                    await ready.wait()
                    await packet(store, update(3, "Сохрани", 18))
                    ctx = Conversation(
                        settings, {}, ToolCallPart("write_file", {"path": "file", "text": "ok"})
                    )
                    other = ctx.engine(store)
                    other.tools = (WriteFile,)
                    await other.run(2)
                assert (settings.workspace / "file").read_text() == "ok"
            finally:
                release.set()
    else:
        await engine.run(1)
    if case == "stop":
        await packet(store, update(5, "/stop", TOPIC))
    assert attempts == 1 and len(await store.rows("SELECT id FROM costs")) == 1
    wire = Documents()
    for _ in range(4):
        await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert len(wire.documents) == (0 if case in ("corrupt", "stop") else 1)


async def test_denied_media_profiles(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, voice: bytes
) -> None:
    stt(settings)
    settings.openrouter_api_key = SecretStr("test")
    settings.image_model = "openrouter:publisher/model"
    await store.execute(
        "INSERT INTO catalogs(provider,denied) VALUES ('openai',1),('openrouter',1)"
    )
    sent = []

    def respond(req: httpx2.Request) -> httpx2.Response:
        sent.append(req.url.path)
        return httpx2.Response(403, json={"error": {"message": "denied"}})

    api(monkeypatch, respond)
    ctx = Conversation(settings, {"secret-handle": voice})
    await bind(store, update(2, "", TOPIC, voice=VOICE))
    await ctx.engine(store).run(1)
    await packet(store, update(3, "Нарисуй", TOPIC))
    ctx.calls.append(ToolCallPart("generate_image", {"prompt": "Тест"}))
    await ctx.engine(store).run(2)
    assert not sent and not await store.rows("SELECT id FROM costs")
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "rejected"


async def test_audio_file_is_not_dictation(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, voice: bytes
) -> None:
    stt(settings)
    api(monkeypatch, lambda req: httpx2.Response(200, json=SAMPLE))
    ctx = Conversation(settings, {"secret-handle": voice})
    await bind(
        store,
        update(2, "", TOPIC, audio={**VOICE, "file_name": "album.ogg", "performer": "Пример"}),
    )
    await ctx.engine(store).run(1)
    assert not await store.rows("SELECT id FROM costs")
    assert (
        not ctx.inputs()
        and "album.ogg" in repr(ctx.requests[0])
        and "Диктовка" not in repr(ctx.requests[0])
    )
    settings.voice_mode = "native"
    settings.native_audio_models = MODEL
    await packet(store, update(3, "Послушай", TOPIC))
    ctx.calls.append(ToolCallPart("open_media", {"number": 1}))
    await ctx.engine(store).run(2)
    assert ctx.inputs() == [voice]


async def test_stt_priced_by_duration(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, voice: bytes
) -> None:
    settings.voice_mode = "stt"
    settings.openai_api_key = SecretStr("test-key")

    def reply(req: httpx2.Request) -> httpx2.Response:
        assert b"gpt-transcribe" in req.content
        return httpx2.Response(
            200, json={"text": SPEECH, "usage": {"type": "duration", "seconds": 13}}
        )

    api(monkeypatch, reply)
    ctx = Conversation(settings, {"secret-handle": voice})
    await bind(store, update(2, "", TOPIC, voice=VOICE))
    await ctx.engine(store).run(1)
    assert SPEECH in repr(ctx.requests[0])
    rows = await store.rows("SELECT model,state,amount FROM costs")
    assert [tuple(row) for row in rows] == [("openai:gpt-transcribe", "estimated", 975)]

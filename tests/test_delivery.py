import argparse
import asyncio
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Any, cast

import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendDocument, SendMessage, TelegramMethod
from aiogram.types import BufferedInputFile
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_telegram import ADDRESS, BOT, Wire, bind, message, packet, queue_answer, update

from ganesha.artifacts import Artifact, AttachFile
from ganesha.cli import run
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver, retry_delivery
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.formatting import render, split_text, units
from ganesha.inbox import Input
from ganesha.tools import LOCAL_TOOLS, Context, ToolFailure
from ganesha.turns import history
from ganesha.work import recover

ROUTE = ADDRESS.route(12)
FILE = "музей.txt"
DATA = "Артефакт 🐘".encode()
DIGEST = sha256(DATA).hexdigest()


class Documents(Wire):
    def __init__(self) -> None:
        super().__init__()
        self.documents: list[SendDocument] = []
        self.parse_error = False
        self.response: dict[str, Any] = {}
        self.block: asyncio.Event | None = None
        self.sending = asyncio.Event()

    async def make_request[T](
        self,
        bot: Bot,
        method: TelegramMethod[T],
        timeout: int | None = None,  # noqa: ASYNC109 — интерфейс aiogram
    ) -> T:
        if isinstance(method, SendMessage) and method.entities and self.parse_error:
            self.sent.put_nowait(method)
            raise TelegramBadRequest(
                method=method, message="Bad Request: can't parse entities: invalid"
            )
        if not isinstance(method, SendDocument):
            return await super().make_request(bot, method, timeout)
        self.documents.append(method)
        self.sending.set()
        if self.block:
            await self.block.wait()
        code = self.errors.pop(0) if self.errors else 200
        if code == 0:
            raise TimeoutError
        self.ident += 1
        assert isinstance(method.document, BufferedInputFile)
        doc = {
            "file_id": f"file-{self.ident}",
            "file_unique_id": "unique",
            "file_name": method.document.filename,
            "file_size": len(method.document.data),
        }
        result = message(self.ident, "", method.message_thread_id, **{"from": BOT, "document": doc})
        data: dict[str, Any] = {"ok": True, "result": {**result, **self.response}}
        if code != 200:
            data = {"ok": False, "error_code": code, "description": "fail"}
            if code == 429:
                data["parameters"] = {"retry_after": 2}
        return cast(T, self.check_response(bot, method, code, json.dumps(data)).result)


def test_render_utf16_paragraphs_and_links() -> None:
    link = "[🎭 билеты](https://example.org/Museum_(Vienna))"
    raw = f"👨‍👩‍👧‍👦 **Проверка** {link} и `code`."
    text, entities = render(raw)
    assert text == "👨‍👩‍👧‍👦 Проверка 🎭 билеты и code."
    assert [(e.type, e.extract_from(text)) for e in entities] == [
        ("bold", "Проверка"),
        ("text_link", "🎭 билеты"),
        ("code", "code"),
    ]
    assert entities[1].url == "https://example.org/Museum_(Vienna)"
    assert render("[сломано](https://[ссылка)")[1] == []
    for token in (
        link,
        "https://example.org/path/section",
        "**🐘🐘**",
        "`длинное слово`",
        "👨‍👩‍👧‍👦",
    ):
        paragraphs = "А" * 43 + "\n\n"
        source = paragraphs + "а " * 7 + token + "б " * 62
        pieces = split_text(source, 64)
        assert "".join(pieces) == source and all(0 < units(part) <= 64 for part in pieces)
        assert any(token in p for p in pieces)
        assert pieces[0] == paragraphs
    with pytest.raises(ValueError):
        split_text(link, 10)


async def test_plain_fallback_only_for_bad_entity_and_only_this_part(settings: Settings) -> None:
    wire = Documents()
    wire.parse_error = True
    raw = "а" * 3400 + "\n\n" + "Ссылка [🎭](https://example.org/1) " + "б" * 1000
    pieces = split_text(raw)
    assert len(pieces) == 2
    async with Database(settings.database, create=True) as db:
        await queue_answer(db, raw, 12)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        assert (await db.rows("SELECT answer FROM inbox"))[0][0] == raw
        assert (await db.rows("SELECT kind FROM outbox WHERE part=1"))[0][0] == "plain"
    async with Database(settings.database) as db:
        await db.run(recover)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        assert await deliver(wire.bot, db, ADDRESS, ROUTE) is None
        assert [r[0] for r in await db.rows("SELECT state FROM outbox")] == ["sent", "sent"]
    first, rich, plain = [wire.sent.get_nowait() for _ in range(3)]
    assert first.text == pieces[0] and plain.text == pieces[1] and not plain.entities
    assert rich.entities and rich.entities[0].extract_from(rich.text) == "🎭"
    assert wire.sent.empty()


@pytest.mark.parametrize("code", [400, 403, 500, 0])
async def test_markup_does_not_repeat_unrelated_failure(store: Database, code: int) -> None:
    wire = Documents()
    wire.errors = [code]
    await queue_answer(store, "**текст**", 12)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) is None
    assert wire.sent.qsize() == 1


async def prepare_job(
    settings: Settings,
    db: Database,
    *,
    two: bool = False,
    first: str = FILE,
    second: str = "b.txt",
    fail: bool = False,
    revised: bool = False,
    extra: str | None = None,
    expected: str | None = None,
    answer: str = "Файл подготовлен.",
) -> None:
    (settings.workspace / first).write_bytes(DATA)
    await bind(db, update(2, "Дай файл", 12))
    count = 0

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal count
        count += 1
        if count == 1:
            calls = [
                ToolCallPart("attach_file", {"path": first, "expected_sha256": DIGEST}, "file")
            ]
            if two:
                (settings.workspace / second).write_bytes(b"other document")
                calls.append(ToolCallPart("attach_file", {"path": second}, "second"))
            if extra:
                calls.append(
                    ToolCallPart(
                        "attach_file", {"path": extra, "expected_sha256": expected}, "extra"
                    )
                )
            if revised:
                calls.extend(
                    [
                        ToolCallPart(
                            "write_file",
                            {"path": FILE, "text": "новая версия", "previous": DIGEST},
                            "update",
                        ),
                        ToolCallPart("attach_file", {"path": FILE}, "latest"),
                    ]
                )
            return ModelResponse(calls, finish_reason="tool_call")
        result = messages[-1].parts[0]
        assert (
            isinstance(result, ToolReturnPart)
            and isinstance(result.content, str)
            and Artifact.model_validate_json(result.content).digest == DIGEST
        )
        assert not await db.rows("SELECT 1 FROM outbox")
        if fail:
            raise RuntimeError
        return ModelResponse([TextPart(answer)], finish_reason="stop")

    await Engine(
        settings, db, Direct("test", FunctionModel(model)), (*LOCAL_TOOLS, AttachFile)
    ).run(1)
    assert count == 2


async def test_document_uses_immutable_version_and_receipts_after_restart(
    settings: Settings,
) -> None:
    wire = Documents()
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db)
        (settings.workspace / FILE).write_bytes(b"new")
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        assert wire.sent.qsize() == 1 and not wire.documents
    async with Database(settings.database) as db:
        await db.run(recover)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        assert [
            tuple(r)
            for r in await db.rows("SELECT kind,state,message_id,file_id FROM outbox ORDER BY part")
        ] == [("text", "sent", "1001", None), ("document", "sent", "1002", "file-1002")]
        assert await deliver(wire.bot, db, ADDRESS, ROUTE) is None
        assert len(await db.rows("SELECT id FROM turns")) == 2
    (upload,) = wire.documents
    assert upload.chat_id == 42 and upload.message_thread_id == 12
    assert (
        isinstance(upload.document, BufferedInputFile)
        and upload.document.data == DATA
        and upload.document.filename == FILE
    )
    assert DIGEST in (upload.caption or "")


@pytest.mark.parametrize("case", ["missing", "modified", "failed", "stopped"])
async def test_cannot_send_unconfirmed_file(settings: Settings, store: Database, case: str) -> None:
    wire = Documents()
    await prepare_job(settings, store, fail=case == "failed")
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    target = store.path.parent / "objects" / DIGEST
    if case == "missing":
        target.unlink()
    elif case == "modified":
        target.write_bytes(b"y" * len(DATA))
    elif case == "stopped":
        await packet(store, update(3, "/stop", 12))
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    assert not wire.documents
    if case in {"missing", "modified"}:
        assert (await store.rows("SELECT state FROM outbox WHERE part=1"))[0][0] == "failed"


async def test_retry_after_then_manual_resume_failed_tail(
    settings: Settings, store: Database
) -> None:
    wire = Documents()
    wire.errors = [429, 200, 429, 400, 200, 200]
    await prepare_job(settings, store, two=True)
    for delay in (17, 0, 2, 0):
        assert await deliver(wire.bot, store, ADDRESS, ROUTE) == delay
        if delay:
            assert await deliver(wire.bot, store, ADDRESS, ROUTE)
            await store.execute("UPDATE outbox SET retry_at=0")
    assert [r[0] for r in await store.rows("SELECT state FROM outbox ORDER BY part")] == [
        "sent",
        "failed",
        "cancelled",
    ]
    await store.run(lambda c: retry_delivery(c, 1))
    with pytest.raises(RuntimeError):
        await store.run(lambda c: retry_delivery(c, 1))
    while await deliver(wire.bot, store, ADDRESS, ROUTE) == 0:
        pass
    assert len(wire.documents) == 4 and wire.sent.qsize() == 2
    assert [r[0] for r in await store.rows("SELECT state FROM outbox")] == ["sent"] * 3


@pytest.mark.parametrize("case", ["timeout", "size", "wrong_topic", "no_receipt", "crash"])
async def test_uncertain_file_stops_tail(settings: Settings, store: Database, case: str) -> None:
    wire = Documents()
    await prepare_job(settings, store, two=True)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    if case == "timeout":
        wire.errors = [0]
    elif case == "size":
        wire.response = {"document": {"file_id": "f", "file_unique_id": "a", "file_size": 5}}
    elif case == "wrong_topic":
        wire.response = {"message_thread_id": 13}
    elif case == "no_receipt":
        wire.response = {"document": None}
    if case == "crash":
        wire.block = asyncio.Event()
        sending = asyncio.create_task(deliver(wire.bot, store, ADDRESS, ROUTE))
        async with asyncio.timeout(3):
            await wire.sending.wait()
        sending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sending
    else:
        await deliver(wire.bot, store, ADDRESS, ROUTE)
    await store.run(recover)
    assert [r[0] for r in await store.rows("SELECT state FROM outbox ORDER BY part")] == [
        "sent",
        "unknown",
        "cancelled",
    ]
    with pytest.raises(RuntimeError):
        await store.run(lambda c: retry_delivery(c, 1))
    assert await deliver(wire.bot, store, ADDRESS, ROUTE) is None
    assert len(wire.documents) == 1


async def test_cancel_during_document_read(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = Documents()
    await prepare_job(settings, store)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    original = Artifact.load
    busy = asyncio.Event()
    release = Event()
    loop = asyncio.get_running_loop()

    def blocked(self: Artifact, path: Path) -> bytes:
        loop.call_soon_threadsafe(busy.set)
        assert release.wait(5)
        return original(self, path)

    monkeypatch.setattr(Artifact, "load", blocked)
    sending = asyncio.create_task(deliver(wire.bot, store, ADDRESS, ROUTE))
    try:
        async with asyncio.timeout(3):
            await busy.wait()
            await packet(store, update(3, "/new", 12))
    finally:
        release.set()
        await sending
    assert not wire.documents


async def test_attachment_access_and_version(settings: Settings, store: Database) -> None:
    ctx = Context(
        settings, store, 1, Input(external_id="a", route=ROUTE, actor="owner", text="тест")
    )
    (settings.home / "codex.json").write_bytes(DATA)
    (settings.workspace / "link").symlink_to(settings.home / "codex.json")
    (settings.workspace / ".env").write_bytes(DATA)
    (settings.workspace / "empty").touch()
    (settings.workspace / FILE).write_bytes(DATA)
    for name in (str(settings.home / "codex.json"), "link", ".env", "empty", "missing", "."):
        with pytest.raises(ToolFailure):
            await AttachFile(path=name).execute(ctx)
    with pytest.raises(ToolFailure, match="изменилась"):
        await AttachFile(path=FILE, expected_sha256="0" * 64).execute(ctx)
    result = await AttachFile(path=FILE).execute(ctx)
    assert result == await AttachFile(path=FILE).execute(ctx)
    assert len(list((store.path.parent / "objects").iterdir())) == 1


@pytest.mark.parametrize("command", ["/new", "/stop"])
async def test_manual_retry_rejects_revoked_job(
    settings: Settings, store: Database, command: str
) -> None:
    wire = Documents()
    await prepare_job(settings, store)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    wire.errors = [400]
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await packet(store, update(3, command, 12))
    with pytest.raises(RuntimeError, match="активной беседы"):
        await store.run(lambda c: retry_delivery(c, 1))
    assert len(wire.documents) == 1


async def test_only_latest_attachment_and_visible_receipts(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    wire = Documents()
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, revised=True)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    (upload,) = wire.documents
    assert isinstance(upload.document, BufferedInputFile)
    data = "новая версия".encode()
    assert upload.document.data == data
    await run(argparse.Namespace(command="inspect", job=1), settings)
    details = capsys.readouterr().out
    assert DIGEST not in details and sha256(data).hexdigest() in details
    assert FILE in details and "sent · 1002" in details and "sent · 1001" in details


def test_literal_code_and_math_and_uppercase_url() -> None:
    for body in (
        "```python\nf(**a, **b)\n```",
        "def f(*args, **kwargs): g(**kwargs)",
        "2 ** 3 ** 4",
        "x**2+y**2",
    ):
        assert render(body)[0] == body
    link = "[источник](HTTPS://example.org/link)"
    assert any(link in p for p in split_text("а" * 4076 + link))
    assert render(link)[1][0].url == "HTTPS://example.org/link"
    for token in ("**Х**", "`код`", link):
        raw = "а" * (4096 - units(token)) + token + "\u0301я"
        parts = split_text(raw)
        assert "".join(parts) == raw and not parts[1].startswith("\u0301")


@pytest.mark.parametrize("extra", ["same", "invalid", "other"])
async def test_last_attempt_per_source_path(
    settings: Settings, store: Database, extra: str
) -> None:
    wire = Documents()
    if extra == "other":
        path = settings.home.parent / "project" / FILE
        path.parent.mkdir()
        path.write_bytes(b"second")
        await prepare_job(settings, store, extra=str(path))
    else:
        await prepare_job(
            settings, store, extra=f"./{FILE}", expected="bad" if extra == "invalid" else "0" * 64
        )
    while await deliver(wire.bot, store, ADDRESS, ROUTE) == 0:
        pass
    assert [
        d.document.data for d in wire.documents if isinstance(d.document, BufferedInputFile)
    ] == ([DATA, b"second"] if extra == "other" else [])


@pytest.mark.parametrize("change", ["parent", "workspace"])
async def test_refuse_directory_substitution(
    ctx_file: Context, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from ganesha import artifacts

    settings = ctx_file.settings
    (settings.home / "codex.json").write_bytes(DATA)
    parent = settings.workspace / "input"
    parent.mkdir()
    (parent / "codex.json").write_bytes(b"public")
    name = "input/codex.json"
    if change == "workspace":
        settings.workspace.rename(settings.home / "previous")
        settings.workspace.symlink_to(settings.home, target_is_directory=True)
        name = "codex.json"
    else:
        from ganesha.files import read_regular

        def swapped(checked: Path, limit: int) -> bytes:
            parent.rename(settings.workspace / "safe")
            parent.symlink_to(settings.home, target_is_directory=True)
            return read_regular(checked, limit)

        monkeypatch.setattr(artifacts, "read_regular", swapped)
    with pytest.raises(ToolFailure):
        await AttachFile(path=name).execute(ctx_file)
    assert not (settings.home / "state" / "objects" / DIGEST).exists()


@pytest.fixture
def ctx_file(settings: Settings, store: Database) -> Context:
    return Context(
        settings, store, 1, Input(external_id="a", route=ROUTE, actor="owner", text="тест")
    )


async def test_folder_does_not_leak_descriptors(ctx_file: Context) -> None:
    before = len(os.listdir("/dev/fd"))
    for _ in range(10):
        with pytest.raises(ToolFailure):
            await AttachFile(path=".").execute(ctx_file)
    assert len(os.listdir("/dev/fd")) <= before


@pytest.mark.parametrize("case", ["missing", "http413", "linked", "duplicate"])
async def test_classify_delivery(settings: Settings, store: Database, case: str) -> None:
    wire = Documents()
    await prepare_job(settings, store, two=True)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    obj = store.path.parent / "objects" / DIGEST
    if case == "missing":
        obj.unlink()
        await store.execute("""CREATE TEMP TRIGGER no_network BEFORE UPDATE ON outbox
            WHEN new.state='sending' BEGIN SELECT RAISE(ABORT,'no document'); END""")
    elif case == "linked":
        os.link(obj, obj.with_name("temp-crash"))
    elif case == "http413":
        wire.errors = [413]
    else:
        wire.response = {"message_id": 1001}
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    got = [r[0] for r in await store.rows("SELECT state FROM outbox WHERE part>0 ORDER BY part")]
    if case == "linked":
        assert got == ["sent", "pending"]
    else:
        assert got == ["unknown" if case == "duplicate" else "failed", "cancelled"]


@pytest.mark.parametrize("tail", ["\n", "\t\n"])
async def test_whitespace_not_sent(settings: Settings, store: Database, tail: str) -> None:
    wire = Documents()
    answer = "x" * 4096 + tail
    await prepare_job(settings, store, answer=answer)
    while await deliver(wire.bot, store, ADDRESS, ROUTE) == 0:
        pass
    assert wire.sent.qsize() == 1 and wire.sent.get_nowait().text == "x" * 4096
    assert (await store.rows("SELECT answer FROM inbox"))[0][0] == answer
    assert len(wire.documents) == 1


async def test_reply_to_selected_document_after_new(settings: Settings) -> None:
    wire = Documents()
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, two=True)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    async with Database(settings.database) as db:
        await db.run(recover)
        seen = message(1002, "", 12, **{"from": BOT})
        await packet(
            db,
            update(3, "/new", 12),
            update(4, "Как называется этот файл?", 12, reply_to_message=seen),
        )
        messages, _ = await db.run(lambda c: history(c, 3, "test"))
        details = repr(messages)
        assert FILE in details and DIGEST in details and str(len(DATA)) in details
        assert "b.txt" not in details and "file-1002" not in details


@pytest.mark.parametrize("verdict", ["received", "missing"])
async def test_manual_check_only_for_unknown_part(settings: Settings, verdict: str) -> None:
    wire = Documents()
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, two=True)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        wire.errors = [0]
        await deliver(wire.bot, db, ADDRESS, ROUTE)
    args = argparse.Namespace(command="retry-delivery", job=1, received=None, missing=None)
    setattr(args, verdict, 1)
    with pytest.raises(RuntimeError):
        await run(args, settings)
    setattr(args, verdict, 2)
    await run(args, settings)
    with pytest.raises(RuntimeError):
        await run(args, settings)
    async with Database(settings.database) as db:
        await db.run(recover)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
        assert wire.sent.qsize() == 1
        assert len(wire.documents) == (2 if verdict == "received" else 3)
        assert len(await db.rows("SELECT id FROM turns")) == 2


async def test_keep_indivisible_answer_and_documents(settings: Settings, store: Database) -> None:
    wire = Documents()
    raw = "Текст\n\n[ссылка](https://example.org/" + "x" * 4600 + ")"
    await prepare_job(settings, store, answer=raw)
    while await deliver(wire.bot, store, ADDRESS, ROUTE) == 0:
        pass
    assert wire.sent.qsize() == 1
    assert [
        file.document.data
        for file in wire.documents
        if isinstance(file.document, BufferedInputFile)
    ] == [raw.encode(), DATA]


async def test_split_cannot_turn_literal_operators_into_markup(store: Database) -> None:
    # Перед звёздочками цифра. Перенос не должен менять смысл формулы.
    raw = "2" * 4096 + "**3**"
    wire = Documents()
    await queue_answer(store, raw, 12)
    while await deliver(wire.bot, store, ADDRESS, ROUTE) == 0:
        pass
    assert "".join(wire.sent.get_nowait().text for _ in range(wire.sent.qsize())) == raw


@pytest.mark.parametrize("spelling", ["root_alias", "link", "case"])
async def test_attempt_uses_resolved_path_before_restart(settings: Settings, spelling: str) -> None:
    wire = Documents()
    workspace = settings.workspace
    alias = settings.home.parent / "alias"
    alias.symlink_to(workspace, target_is_directory=True)
    extra = str(alias / FILE)
    if spelling == "case":
        (workspace / FILE).write_bytes(DATA)
        if not (workspace / FILE.upper()).exists():
            pytest.skip("Регистр значим")
        extra = f"./{FILE.upper()}"
    if spelling == "link":
        (workspace / "from-link").symlink_to(workspace / FILE)
        extra = "from-link"
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, extra=extra, expected="0" * 64)
        if spelling == "link":
            (workspace / "from-link").unlink()
        alias.unlink()
    async with Database(settings.database) as db:
        await db.run(recover)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    assert not wire.documents


async def test_resolve_link_before_dotdot(settings: Settings, store: Database) -> None:
    wire = Documents()
    w = settings.workspace
    (w / "nested" / "directory").mkdir(parents=True)
    (w / "link").symlink_to(w / "nested" / "directory", target_is_directory=True)
    (w / "nested" / FILE).write_bytes(b"other document")
    await prepare_job(settings, store, extra=f"link/../{FILE}")
    while await deliver(wire.bot, store, ADDRESS, ROUTE) == 0:
        pass
    assert len(wire.documents) == 2


async def test_access_with_directory_search_permission(ctx_file: Context) -> None:
    from ganesha.tools import ReadFile

    root = ctx_file.settings.workspace / "folder"
    root.mkdir()
    file = root / "file"
    file.write_bytes(DATA)
    root.chmod(0o100)
    try:
        assert DIGEST in await ReadFile(path=str(file)).execute(ctx_file)
        assert DIGEST in await AttachFile(path=str(file)).execute(ctx_file)
    finally:
        root.chmod(0o700)


@pytest.mark.parametrize(
    "body",
    ["2 **(n+1)**-1", "def f(**kwargs): return 2**-1", "[t](https://x.org)\u0301", "`код`\u0301"],
)
def test_literal_symbols(body: str) -> None:
    assert render(body) == (body, [])


def test_backticks_in_prose_or_unclosed() -> None:
    for start in ("Используйте ``` в тексте.\n\n", "```python\n"):
        text = start + "f(**a, **b)\n" * 560
        assert "".join(split_text(text)) == text


async def test_only_ambiguous_stars_remain_literal(store: Database) -> None:
    raw = "2" * 4096 + "**3** [сайт](https://x.org) **тест** и `данные`"
    wire = Documents()
    await queue_answer(store, raw, 12)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    first, second = [wire.sent.get_nowait() for _ in range(2)]
    assert first.text + second.text == "2" * 4096 + "**3** сайт тест и данные"
    assert [e.extract_from(second.text) for e in second.entities or []] == [
        "сайт",
        "тест",
        "данные",
    ]


async def test_reply_to_overlong_document(settings: Settings, store: Database) -> None:
    raw = "[URL](https://example.org/" + "x" * 4600 + ")"
    wire = Documents()
    await prepare_job(settings, store, answer=raw)
    while await deliver(wire.bot, store, ADDRESS, ROUTE) == 0:
        pass
    seen = message(1002, "", 12, **{"from": BOT})
    await packet(
        store,
        update(3, "/new", 12),
        update(4, "Как называется этот файл?", 12, reply_to_message=seen),
    )
    messages, _ = await store.run(lambda c: history(c, 3, "test"))
    details = repr(messages)
    assert "Ответ Ganesha.txt" in details and sha256(raw.encode()).hexdigest() in details
    assert str(len(raw.encode())) in details and raw not in details


@pytest.mark.parametrize("fail", [False, True])
async def test_link_change_during_attempt(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    wire = Documents()
    second = settings.workspace / "B"
    second.write_bytes(b"second")
    link = settings.workspace / "latest"
    first = settings.workspace / FILE
    # После привязки и до чтения ссылка указывает уже на противоположный файл.
    link.symlink_to(first if fail else second)
    actual = AttachFile.execute

    async def swap(self: AttachFile, ctx: Context) -> str:
        if self.path == "latest":
            link.unlink()
            link.symlink_to(second if fail else first)
        return await actual(self, ctx)

    monkeypatch.setattr(AttachFile, "execute", swap)
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, extra="latest", expected="0" * 64 if fail else None)
        link.unlink()
    async with Database(settings.database) as db:
        await db.run(recover)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
        rows = await db.rows("SELECT target,action,state FROM calls ORDER BY ordinal")
        assert all(r["action"] is None for r in rows)
        assert (rows[0]["target"] == rows[1]["target"]) is fail
    assert [
        doc.document.data for doc in wire.documents if isinstance(doc.document, BufferedInputFile)
    ] == ([] if fail else [DATA, b"second"])


@pytest.mark.parametrize("token", ["[t](https://x.org)", "`код`"])
async def test_literal_markup_with_accent_stays_in_one_piece(store: Database, token: str) -> None:
    wire = Documents()
    prefix = "а" * (4096 - units(token))
    await queue_answer(store, prefix + token + "\u0301я", 12)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    await deliver(wire.bot, store, ADDRESS, ROUTE)
    first, second = [wire.sent.get_nowait() for _ in range(2)]
    assert first.text == prefix and second.text == token + "\u0301я"
    assert not first.entities and not second.entities


def test_emphasis_inside_punctuation() -> None:
    body, entities = render('(**важно**) и "**помним**"')
    assert body == '(важно) и "помним"'
    assert [e.extract_from(body) for e in entities] == ["важно", "помним"]


def test_case_sensitive_volume(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from ganesha import tools

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "pathconf", lambda path, key: 1)
    assert tools.source_key(settings.workspace / "A.txt") != tools.source_key(
        settings.workspace / "a.txt"
    )


async def test_attempt_after_rename_on_case_sensitive_volume(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def case_sensitive(path: Path, key: int) -> int:
        path.stat()
        return 1

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "pathconf", case_sensitive)
    reports = settings.workspace / "Reports"
    reports.mkdir()
    (settings.workspace / FILE).symlink_to(reports / "May.txt")
    execute = AttachFile.execute

    async def rename(self: AttachFile, ctx: Context) -> str:
        result = await execute(self, ctx)
        if self.path == FILE:
            reports.rename(reports.with_name("Moved"))
        return result

    monkeypatch.setattr(AttachFile, "execute", rename)
    wire = Documents()
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, extra="Reports/May.txt")
        assert [r[0] for r in await db.rows("SELECT state FROM calls ORDER BY ordinal")] == [
            "done",
            "failed",
        ]
    async with Database(settings.database) as db:
        await db.run(recover)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    assert not wire.documents


async def test_denied_source_not_resolved_again(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = Documents()
    w = settings.workspace
    latest = w / "latest"
    latest.symlink_to(w / FILE)
    execute = AttachFile.execute

    async def swap(self: AttachFile, ctx: Context) -> str:
        if self.path != "latest":
            return await execute(self, ctx)
        os.link(w / FILE, w / "alias")
        try:
            return await execute(self, ctx)
        finally:
            latest.unlink()
            latest.symlink_to(w / "b.txt")

    monkeypatch.setattr(AttachFile, "execute", swap)
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, two=True, extra="latest")
        latest.unlink()
    async with Database(settings.database) as db:
        await db.run(recover)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    assert [
        doc.document.data for doc in wire.documents if isinstance(doc.document, BufferedInputFile)
    ] == [b"other document"]


@pytest.mark.parametrize(
    "literal",
    [
        'print("**", "**")',
        's.split("**") + ["**"]',
        'Используйте "**" и "**" для выделения',
        "Знак «**» и «**»",
        "(**) X (**)",
        "2 **(n+1)** -1",
        "def f(**kwargs): return 2** -1",
    ],
)
def test_literal_stars_after_split(literal: str) -> None:
    from ganesha.formatting import formatted

    text = "2" * 4096 + "\n" + literal
    pieces = list(formatted(text))
    assert "".join(body for body, _ in pieces) == text
    assert not any(style for _, style in pieces)


async def test_bad_version_checked_after_binding_source(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = settings.workspace
    latest = w / "latest"
    latest.symlink_to(w / FILE)
    validate = AttachFile.model_validate

    def swap(params: dict[str, object]) -> AttachFile:
        try:
            return validate(params)
        finally:
            if params.get("path") == "latest":
                latest.unlink()
                latest.symlink_to(w / "b.txt")

    monkeypatch.setattr(AttachFile, "model_validate", swap)
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, two=True, extra="latest", expected="bad")
        latest.unlink()
    wire = Documents()
    async with Database(settings.database) as db:
        await db.run(recover)
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    assert [
        doc.document.data for doc in wire.documents if isinstance(doc.document, BufferedInputFile)
    ] == [b"other document"]


@pytest.mark.parametrize("case", ["external", "relative", "spelling", "home"])
async def test_lost_workspace_revokes_matching_attempt(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    w = settings.workspace
    moved = w.with_name("Moved")
    other = settings.home.parent / "project"
    other.mkdir()
    name = str(other / "A") if case in {"external", "home"} else FILE
    extra = name.upper() if case == "spelling" else name
    if case == "home":
        monkeypatch.setenv("HOME", str(other.parent))
        extra = "~/project/A"
    if case == "spelling":
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(os, "pathconf", lambda path, key: 0)
    if case in {"relative", "spelling"}:
        (w / FILE).symlink_to(w / "report")
    actual = AttachFile.execute

    async def lose(self: AttachFile, ctx: Context) -> str:
        result = await actual(self, ctx)
        if self.path == "b.txt":
            w.rename(moved)
            w.symlink_to(settings.home, target_is_directory=True)
        return result

    monkeypatch.setattr(AttachFile, "execute", lose)
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, two=True, first=name, extra=extra)
        w.unlink()
        moved.rename(w)
    wire = Documents()
    async with Database(settings.database) as db:
        await db.run(recover)
        assert [r[0] for r in await db.rows("SELECT state FROM calls ORDER BY ordinal")] == [
            "done",
            "done",
            "failed",
        ]
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    assert [
        doc.document.data for doc in wire.documents if isinstance(doc.document, BufferedInputFile)
    ] == [b"other document"]


@pytest.mark.parametrize(
    "prefix",
    ["В 2024", "Шаг 1", "2 **(n+1)** -1", "def f(**kwargs): return 2** -1", "x **(n+1)** -1"],
)
def test_emphasis_after_number(prefix: str) -> None:
    text, entities = render(prefix + " **итог** [цена](https://x.org)")
    assert text == prefix + " итог цена"
    assert [e.type for e in entities] == ["bold", "text_link"]


def test_many_unclosed_fences_are_literal_but_do_not_swallow_links() -> None:
    raw = ("```py\n" + "x" * 93 + "\n") * 2000 + "[источник](https://x.org)"
    parts = split_text(raw)
    assert "".join(parts) == raw
    assert render(parts[-1])[1][-1].url == "https://x.org"


async def test_emphasis_after_formula_survives_retry_and_restart(settings: Settings) -> None:
    wire = Documents()
    wire.errors = [200, 429]
    prefix = "2 **(n+1)** -1"
    raw = "2" * 4096 + "\n" + prefix + " **итог** [цена](https://x.org)"
    async with Database(settings.database, create=True) as db:
        await queue_answer(db, raw, 12)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        assert await deliver(wire.bot, db, ADDRESS, ROUTE) == wire.retry_after
        await db.execute("UPDATE outbox SET retry_at=0")
    async with Database(settings.database) as db:
        await db.run(recover)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
    first, previous, second = [wire.sent.get_nowait() for _ in range(3)]
    assert first.text + second.text == "2" * 4096 + "\n" + prefix + " итог цена"
    assert previous.text == second.text and previous.entities == second.entities
    assert [e.type for e in second.entities or []] == ["bold", "text_link"]


@pytest.mark.parametrize("spelling", ["case", "alias", "external", "dotdot"])
async def test_workspace_replacement_precedes_all_path_resolution(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    w = settings.workspace
    moved = w.with_name("Moved")
    other = settings.home.parent / "project"
    other.mkdir()
    second = str(other / "a.txt")
    (other / "a.txt").write_bytes(b"other document")
    alias = settings.home.parent / "alias"
    alias.symlink_to(w, target_is_directory=True)
    if spelling == "case":
        alternate = w.with_name("WORKSPACE")
        if not alternate.exists():
            pytest.skip("Регистр значим")
        first = str(alternate / "A.TXT")
    elif spelling == "alias":
        first = str(alias / "a.txt")
    elif spelling == "dotdot":
        (w / "nested" / "directory").mkdir(parents=True)
        (w / "link").symlink_to(w / "nested" / "directory", target_is_directory=True)
        first = "link/../a.txt"
        second = "a.txt"
    else:
        first = str(other / "A.TXT")
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(os, "pathconf", lambda path, key: int(Path(path) == other))
        if (other / "A.TXT").exists():
            pytest.skip("Нужен регистрозависимый каталог")
    execute = AttachFile.execute

    async def lose(self: AttachFile, ctx: Context) -> str:
        result = await execute(self, ctx)
        if self.path == second:
            w.rename(moved)
            w.symlink_to(other, target_is_directory=True)
        return result

    monkeypatch.setattr(AttachFile, "execute", lose)
    async with Database(settings.database, create=True) as db:
        await prepare_job(settings, db, first=first, two=True, second=second, extra=first)
        w.unlink()
        moved.rename(w)
    wire = Documents()
    async with Database(settings.database) as db:
        await db.run(recover)
        assert [r[0] for r in await db.rows("SELECT state FROM calls ORDER BY ordinal")] == [
            "done",
            "done",
            "failed",
        ]
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    assert [
        doc.document.data for doc in wire.documents if isinstance(doc.document, BufferedInputFile)
    ] == [b"other document"]


@pytest.mark.parametrize("between", [" ", " + ", " - ", " = "])
def test_neighboring_emphasis(between: str) -> None:
    raw = f"Шаг 1 **проверить**{between}**источники** [сайт](https://example.org)"
    text, spans = render(raw)
    assert text == f"Шаг 1 проверить{between}источники сайт"
    assert [e.type for e in spans] == ["bold", "bold", "text_link"]
    assert render("**Важно** - срок завтра.")[0] == "Важно - срок завтра."


def test_home_uses_project_volume(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from ganesha.tools import bind_source

    project = settings.home.parent / "Project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(project.parent))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "pathconf", lambda path, key: int(Path(path) == project))
    a = bind_source(settings, "~/Project/a")
    assert a.requested == bind_source(settings, str(project / "a")).requested
    assert a.requested != bind_source(settings, "~/Project/A").requested


@pytest.mark.parametrize("retry", ["a.txt", "sub/../a.txt"])
async def test_unbound_failure_cannot_shadow_known_source(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, retry: str
) -> None:
    w = settings.workspace
    moved = w.with_name("Moved")
    (w / "sub").mkdir()
    (w / "latest").symlink_to(w / "a.txt")
    (w / "a.txt").write_bytes(DATA)
    (w / "b.txt").write_bytes(b"other document")
    w.rename(moved)
    execute = AttachFile.execute

    async def restore(self: AttachFile, ctx: Context) -> str:
        try:
            return await execute(self, ctx)
        finally:
            if self.path == "b.txt":
                w.rename(moved)
            elif moved.exists():
                moved.rename(w)

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 2:
            names = ["a.txt", "latest", "b.txt", retry]
            return ModelResponse(
                [ToolCallPart("attach_file", {"path": n}, str(i)) for i, n in enumerate(names)],
                finish_reason="tool_call",
            )
        return ModelResponse([TextPart("Проверено")], finish_reason="stop")

    monkeypatch.setattr(AttachFile, "execute", restore)
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "Приложи", 12))
        await Engine(
            settings, db, Direct("test", FunctionModel(model)), (*LOCAL_TOOLS, AttachFile)
        ).run(1)
    wire = Documents()
    async with Database(settings.database) as db:
        await db.run(recover)
        rows = await db.rows("SELECT state,target FROM calls ORDER BY ordinal")
        assert [x[0] for x in rows] == ["failed", "done", "done", "failed"]
        assert rows[0][1] is None
        while await deliver(wire.bot, db, ADDRESS, ROUTE) == 0:
            pass
    assert [
        d.document.data for d in wire.documents if isinstance(d.document, BufferedInputFile)
    ] == [b"other document"]


@pytest.mark.parametrize("styled", [False, True])
async def test_map_link_payload(settings: Settings, styled: bool) -> None:
    url = "https://example.org/map"
    link = f"[Открыть карту]({url})"
    raw = f"### 🧭 Обзор\n**{link}**" if styled else link
    wire = Wire()
    async with Database(settings.database, create=True) as db:
        await queue_answer(db, raw, 12)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
    sent = wire.sent.get_nowait()
    expected = "🧭 Обзор\nОткрыть карту" if styled else "Открыть карту"
    spans: list[tuple[str, int, int, str | None]] = []
    if styled:
        spans.extend([("bold", 0, 8, None), ("bold", 9, 13, None)])
    spans.append(("text_link", 9 if styled else 0, 13, url))
    assert sent.parse_mode is None
    assert (sent.text, sent.entities) == render(raw)
    assert sent.text == expected
    assert [(e.type, e.offset, e.length, e.url) for e in sent.entities or []] == spans


def test_literal_headings_and_links() -> None:
    raw = "### 🧭 Обзор\n**[Карта](https://example.org/map)**"
    block = f"```md\n{raw}\n```"
    assert render(block) == (block, [])
    literal = r"\### Текст #метка \[карта](https://example.org)"
    assert render(literal) == (literal, [])
    for url in ("javascript:alert(1)", "https://user@example.org", "https://[bad"):
        link = f"[карта]({url})"
        text, entities = render(f"**{link}**")
        assert text == link
        assert [e.type for e in entities] == ["bold"]


async def test_split_links_survive_retry_and_restart(settings: Settings) -> None:
    wire = Wire()
    wire.errors = [200, 429]
    first_url = "https://example.org/A_(B)?x=1&y=2"
    second_url = "https://example.org/B"
    prefix = "я" * 4080 + "\n"
    raw = prefix + f"🧭 **[Путь]({first_url}) и 🐾 [Цель]({second_url})**"
    async with Database(settings.database, create=True) as db:
        await queue_answer(db, raw, 12)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
        assert await deliver(wire.bot, db, ADDRESS, ROUTE) == wire.retry_after
        await db.execute("UPDATE outbox SET retry_at=0")
    async with Database(settings.database) as db:
        await db.run(recover)
        await deliver(wire.bot, db, ADDRESS, ROUTE)
    first, previous, second = [wire.sent.get_nowait() for _ in range(3)]
    assert first.text == prefix and second.text == "🧭 Путь и 🐾 Цель"
    assert previous.text == second.text and previous.entities == second.entities
    assert [(e.type, e.extract_from(second.text), e.url) for e in second.entities or []] == [
        ("bold", "Путь и 🐾 Цель", None),
        ("text_link", "Путь", first_url),
        ("text_link", "Цель", second_url),
    ]


def test_heading_keeps_code_literal_and_links_clickable() -> None:
    link = "[Карта](https://example.org)"
    text, spans = render(f"## `{link}` и **{link}**")
    assert text == f"{link} и Карта"
    assert [(e.type, e.extract_from(text)) for e in spans] == [
        ("code", link),
        ("bold", " и Карта"),
        ("text_link", "Карта"),
    ]

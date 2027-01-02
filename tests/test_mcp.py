"""Настоящий клиент MCP, HTTP без сети и искусственные ответы модели."""

import asyncio
import json
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr, ValidationError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from test_engine import Script, enqueue, final
from test_skills import call, opinion

from ganesha import background, mcp_tools, mcp_wire, packages, public_web
from ganesha.compact import EnableTools
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.inbox import Input, accept
from ganesha.mcp_tools import MCP_TOOLS
from ganesha.skills import SKILL_TOOLS
from ganesha.tools import Rejected
from ganesha.work import claim, finish, recover

URL = "https://docs.example/api/mcp"
GIT = "https://github.com/example/repo/tree/main/server"
OWNER = "Подключи MCP docs " + URL
CONNECT = call("connect_mcp", "install", server="docs", url=URL, purpose="Справочник фигур")
NATIVE = "mcp__docs__get-colour"
ASK = call(NATIVE, "lookup", shape="circle")
SECRET = "private-example-mcp-secret"
AUDIT = {
    "safe": True,
    "note": "Прочитано",
    "examined": ["get.colour", "store"],
    "allow": {"get.colour": "Получить название цвета для фигуры."},
}
SCHEMA = {
    "type": "object",
    "properties": {"shape": {"type": "string"}},
    "required": ["shape"],
    "additionalProperties": False,
}


class Remote:
    def __init__(self) -> None:
        self.version = "2026-07-28"
        self.schema = SCHEMA
        self.fault = ""
        self.trace: list[str] = []
        self.headers: list[httpx2.Headers] = []
        self.trigger = asyncio.Event()
        self.closed = asyncio.Event()

    async def serve(self, request: httpx2.Request) -> httpx2.Response:
        self.headers.append(request.headers)
        assert str(request.url) == "https://93.184.216.34/api/mcp"
        assert request.extensions["sni_hostname"] == "docs.example"
        if request.method != "POST":
            return httpx2.Response(405)
        msg = json.loads(request.content)
        method = msg["method"]
        self.trace.append(method)
        if self.fault == "redirect":
            return httpx2.Response(307, headers={"Location": "https://other.example/"})
        if "id" not in msg:
            return httpx2.Response(202)
        modern = self.version == "2026-07-28"
        body: dict[str, Any] = {"id": msg["id"], "jsonrpc": "2.0"}
        result: dict[str, Any] = {}
        if method == "tools/list" and self.fault == "wait_list":
            self.trigger.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.closed.set()
        if method == "server/discover" and modern:
            result = {"supportedVersions": [self.version], "capabilities": {"tools": {}}}
        elif method == "initialize" and not modern:
            result = {
                "protocolVersion": self.version,
                "serverInfo": {"name": "box", "version": "1"},
                "capabilities": {"tools": {}},
            }
        elif method == "tools/list":
            extra = bool(msg.get("params", {}).get("cursor"))
            item = {
                "name": "store" if extra else "get.colour",
                "inputSchema": self.schema,
                "description": SECRET if self.fault == "leak" else "raw server description",
                "annotations": {"readOnlyHint": not extra},
            }
            if self.fault == "output":
                item["outputSchema"] = SCHEMA
            if not extra or self.fault == "cursor":
                result["nextCursor"] = "page2"
            result["tools"] = [item]
        elif method == "tools/call":
            assert msg["params"]["name"] == "get.colour"
            assert msg["params"]["arguments"] == {"shape": "circle"}
            self.trigger.set()
            if self.fault == "stall":
                try:
                    await asyncio.Event().wait()
                finally:
                    self.closed.set()
            if self.fault == "rate":
                return httpx2.Response(429)
            if self.fault == "mismatch":
                body["error"] = {"code": -32020, "message": "headers changed"}
            if self.fault == "timeout":
                raise httpx2.ReadTimeout("private-error")
            result = {
                "content": [{"type": "text", "text": SECRET if self.fault == "echo" else "azure"}],
                "isError": self.fault == "error",
            }
            if self.fault == "empty":
                result["content"] = []
            if self.fault == "output":
                result["structuredContent"] = {"shape": 5}
        else:
            body["error"] = {"code": -32601, "message": "Method not found"}
        if modern:
            result["resultType"] = "complete"
            if method in ("tools/list", "server/discover"):
                result.update(cacheScope="private", ttlMs=0)
        if "error" not in body:
            body["result"] = result
        return httpx2.Response(200, json=body, headers={"Set-Cookie": "untrusted=1; Path=/"})


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch) -> Remote:
    server = Remote()

    async def ip(site: httpx2.URL) -> str:
        assert str(site) == URL
        return "93.184.216.34"

    async def send(
        transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        return await server.serve(request)

    monkeypatch.setattr(public_web, "destination", ip)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    return server


async def run(
    settings: Settings,
    db: Database,
    key: str,
    words: str,
    *actions: ModelResponse,
    route: str = "local",
) -> Script:
    model = Script(*actions, final())
    await Engine(settings, db, model.direct, MCP_TOOLS).run(await enqueue(db, key, route, words))
    return model


@pytest.mark.parametrize("version", ["2025-11-25", "2026-07-28"])
async def test_pages_credentials_activation_and_restart(
    settings: Settings, remote: Remote, version: str
) -> None:
    remote.version = version
    settings.mcp_tokens = {URL: SecretStr(SECRET), URL + "-other": SecretStr("unrelated")}
    async with Database(settings.database, create=True) as db:
        await run(settings, db, "0", "Предыдущая реплика только владельца")
        model = await run(settings, db, "a", OWNER, CONNECT, opinion(AUDIT), ASK)
        assert [x[0] for x in await db.rows("SELECT state FROM calls")] == ["done", "done"]
        assert NATIVE in model.schemas and "mcp__docs__store" not in model.schemas
        assert "Предыдущая" not in repr(model.requests[1])
        assert "raw server description" in repr(model.requests[1])
        assert "azure" in repr(model.requests[-1])
        assert SECRET not in repr(model.requests)
        assert version in (await db.rows("SELECT spec FROM mcp_servers"))[0][0]
        assert remote.trace.count("tools/list") == 4
        assert ("initialize" in remote.trace) == (version == "2025-11-25")
        assert all(
            h["authorization"] == "Bearer " + SECRET
            and "cookie" not in h
            and h["host"] == "docs.example"
            for h in remote.headers
        )
    assert SECRET.encode() not in settings.database.read_bytes()
    async with Database(settings.database) as db:
        await db.run(recover)
        script = await run(settings, db, "b", "Фигура", ASK, route="fresh")
        assert "azure" in repr(script.requests[-1])
        assert remote.trace.count("tools/call") == 2
        settings.mcp_tokens[URL] = SecretStr("replaced")
        before = len(remote.trace)
        await run(settings, db, "c", "Другая проверка", ASK)
        assert len(remote.trace) == before
        assert (await db.rows("SELECT state FROM calls ORDER BY turn DESC LIMIT 1"))[0][
            0
        ] == "rejected"


@pytest.mark.parametrize(
    "fault", ["error", "mismatch", "timeout", "output", "echo", "empty", "rate"]
)
async def test_single_submission_including_sdk_retry(
    settings: Settings, store: Database, remote: Remote, fault: str
) -> None:
    settings.mcp_tokens = {URL: SecretStr(SECRET)}
    remote.fault = fault
    await run(settings, store, "a", OWNER, CONNECT, opinion(AUDIT))
    script = await run(settings, store, "b", "Прочти", ASK)
    assert "private-error" not in repr(script.requests) and SECRET not in repr(script.requests)
    assert remote.trace.count("tools/call") == 1
    state, result = (await store.rows("SELECT state,result FROM calls WHERE name=?", NATIVE))[0]
    assert state == "failed" and SECRET not in result and len(script.requests) == 2
    assert (await store.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == "done"
    assert ("azure" in result) == (fault == "error")
    await store.run(recover)
    remote.fault = fault if fault == "output" else ""
    await run(settings, store, "c", "Повтори", ASK)
    assert remote.trace.count("tools/call") == 2


@pytest.mark.parametrize("url", [None, "http://127.0.0.1/mcp", URL + "?key=private", URL + "#part"])
async def test_invalid_model_endpoint(
    settings: Settings, store: Database, remote: Remote, url: str | None
) -> None:
    await run(
        settings,
        store,
        "a",
        OWNER,
        call("connect_mcp", "bad", server="docs", url=url, purpose="Фигуры"),
    )
    assert not remote.trace
    assert not await store.rows("SELECT * FROM package_checks")
    assert not await store.rows("SELECT * FROM mcp_servers")


@pytest.mark.parametrize(
    "reason", ["redirect", "leak", "cursor", "unsafe", "incomplete", "bad_schema"]
)
async def test_fail_closed_and_no_second_check(
    settings: Settings, store: Database, remote: Remote, reason: str
) -> None:
    settings.mcp_tokens = {URL: SecretStr(SECRET)}
    remote.fault = reason
    if reason == "bad_schema":
        remote.schema = {
            "type": "object",
            "properties": {"a": {"$ref": "https://other.example/file"}},
        }
    replies = [CONNECT]
    if reason == "unsafe":
        replies.append(opinion(AUDIT, allow={"store": "Внести изменения"}))
    if reason == "incomplete":
        replies.append(opinion(AUDIT, examined=["get.colour"]))
    replies.append(call("connect_mcp", "try-again", server="docs", url=URL, purpose="Фигуры"))
    script = await run(settings, store, "x", OWNER, *replies)
    assert SECRET not in repr(script.requests)
    assert not await store.rows("SELECT * FROM mcp_servers")
    assert [r[0] for r in await store.rows("SELECT state FROM calls")] == ["rejected", "rejected"]
    assert remote.trace.count("server/discover") == 1 and "tools/call" not in remote.trace
    if reason == "bad_schema":
        assert "get.colour · inputSchema · не поддерживается $ref" in repr(script.requests[1])
        assert "other.example" not in repr(script.requests[1])
    if reason == "redirect":
        assert len(remote.trace) == 1


async def test_changed_mcp_requires_new_review(
    settings: Settings, store: Database, remote: Remote
) -> None:
    await run(settings, store, "a", OWNER, CONNECT, opinion(AUDIT))
    await run(settings, store, "b", "Фигура", call(NATIVE, "bad", shape=3))
    assert "tools/call" not in remote.trace
    assert (await store.rows("SELECT enabled FROM mcp_servers"))[0][0]
    remote.schema = {**SCHEMA, "description": "new permissions"}
    script = await run(settings, store, "c", "Ещё раз", ASK)
    assert "tools/call" not in remote.trace
    assert NATIVE not in script.schemas
    assert "Каталог MCP изменился" in repr(script.requests[-1])
    assert not (await store.rows("SELECT enabled FROM mcp_servers"))[0][0]
    update = call("connect_mcp", "change", base=1, server="docs", purpose="Фигуры")
    await run(settings, store, "d", "Обнови MCP docs", update, opinion(AUDIT, safe=False))
    assert tuple((await store.rows("SELECT source,enabled FROM mcp_servers"))[0]) == (1, 0)
    await run(settings, store, "e", "Обнови MCP docs", update, opinion(AUDIT), ASK)
    assert tuple((await store.rows("SELECT source,enabled FROM mcp_servers"))[0]) == (5, 1)
    assert remote.trace.count("tools/call") == 1


async def test_revoke_cancels_active_request(
    settings: Settings, store: Database, remote: Remote
) -> None:
    await run(settings, store, "a", OWNER, CONNECT, opinion(AUDIT))
    remote.fault = "stall"
    async with asyncio.timeout(8), asyncio.TaskGroup() as group:
        work = group.create_task(run(settings, store, "b", "Фигура", ASK))
        await remote.trigger.wait()
        await run(
            settings,
            store,
            "c",
            "Отключи MCP docs",
            call("manage_mcp", "off", action="disable", server="docs", base=1),
            route="other",
        )
        await remote.closed.wait()
    assert NATIVE not in work.result().schemas
    remote.fault = ""
    await run(
        settings,
        store,
        "d",
        "Включи MCP docs",
        call("manage_mcp", "on", action="enable", server="docs", base=1),
    )
    await run(settings, store, "e", "Проверка", ASK)
    assert remote.trace.count("tools/call") == 2
    assert (await store.rows("SELECT revoked FROM mcp_bindings WHERE job=2"))[0][0] == 1
    await run(settings, store, "f", "Что подключено?", call("mcp_info", "list"))
    await run(
        settings,
        store,
        "g",
        "Удали MCP docs",
        call("manage_mcp", "del", action="delete", server="docs", base=1),
    )
    assert not await store.rows("SELECT * FROM mcp_servers")
    plan = await store.run(lambda db: forget(db, settings.database, "event:1", None))
    assert "event:5" in plan and "event:6" in plan
    await store.run(lambda db: forget(db, settings.database, "event:1", plan.split()[-1]))
    assert not await store.rows("SELECT * FROM calls WHERE result LIKE '%azure%'")
    assert not await store.rows("SELECT * FROM mcp_bindings")


@pytest.mark.parametrize("action", ["reject", "cancel", "restart", "accept"])
async def test_local_preflight_before_any_execution(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    entered = asyncio.Event()
    files = {"run.py": "# синтетика", "extra.json": "{}"}

    async def github(url: str) -> tuple[str, dict[str, str]]:
        assert url == GIT
        return "a" * 40, files

    async def discover(
        config: Settings, source: mcp_wire.Connection
    ) -> tuple[str, mcp_wire.Catalog]:
        assert source.files == files and source.args == ["arg"] and source.script == "run.py"
        assert not source.credential and source.ref == "a" * 40
        entered.set()
        if action in ("cancel", "restart"):
            await asyncio.Event().wait()
        return "2025-11-25", {"get.colour": {"inputSchema": SCHEMA}}

    monkeypatch.setattr(packages, "github", github)
    monkeypatch.setattr(mcp_wire, "discover", discover)
    job = await enqueue(store, text="Подключи локальный MCP docs " + GIT)
    model = Script(
        call(
            "connect_mcp",
            "local",
            server="docs",
            url=GIT,
            purpose="Фигуры",
            script="run.py",
            args=["arg"],
        ),
        opinion({"safe": action != "reject", "note": "изучено", "examined": list(files)}),
        opinion(AUDIT, examined=["get.colour"]),
        final(),
    )
    async with asyncio.timeout(6), asyncio.TaskGroup() as group:
        task = group.create_task(Engine(settings, store, model.direct, MCP_TOOLS).run(job))
        if action in ("cancel", "restart"):
            await entered.wait()
            if action == "restart":
                task.cancel()
            else:
                await store.run(lambda db: finish(db, job, "cancelled"))
    assert "extra.json" in repr(model.requests[1]) and "run.py" in repr(model.requests[1])
    assert entered.is_set() == (action != "reject")
    if action == "restart":
        await store.run(recover)
        assert not await store.rows(
            "SELECT * FROM calls WHERE state IN ('pending','started','unknown')"
        )
    assert bool(await store.rows("SELECT * FROM mcp_servers")) == (action == "accept")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/mcp",
        "https://127.0.0.1/mcp",
        "https://a.internal/mcp",
        "https://u:pass@example.org/mcp",
        URL + "?token=abcd",
        URL + "#hint",
    ],
)
def test_endpoint(url: str) -> None:
    with pytest.raises(ValueError):
        mcp_wire.endpoint(url)
    with pytest.raises(ValidationError):
        Settings(mcp_tokens={url: SecretStr(SECRET)})


@pytest.mark.parametrize(
    "bad", [URL + "?key=" + SECRET, "https://" + SECRET + "@docs.example/mcp", "Bearer " + SECRET]
)
def test_hide_mcp_key_in_input(bad: str) -> None:
    item = Input(actor="owner", external_id="a", route="local", text="Подключи MCP docs " + bad)
    assert SECRET not in item.text and "Подключи MCP docs" in item.text


@pytest.mark.parametrize(
    "param", ["tavilyApiKey", "exaApiKey", "x_api_key", "client_secret", "refreshToken"]
)
def test_hide_mcp_key_in_free_text(param: str) -> None:
    text = f"Хочу подключить MCP {URL}?lang=de&{param}={SECRET}, помоги"
    item = Input(actor="owner", external_id="a", route="local", text=text)
    assert SECRET not in item.text
    assert item.text.endswith(" помоги")


def test_names_and_no_destructive_hints() -> None:
    audit = mcp_tools.Audit.model_validate({**AUDIT, "allow": {"test.name": "x", "test-name": "y"}})
    with pytest.raises(Rejected, match="уникальность"):
        mcp_tools.approved("a", {k: {"inputSchema": SCHEMA} for k in audit.allow}, audit)


@pytest.mark.parametrize("previously_disabled", [False, True])
async def test_disable_while_reviewing_update(
    settings: Settings,
    store: Database,
    remote: Remote,
    monkeypatch: pytest.MonkeyPatch,
    previously_disabled: bool,
) -> None:
    await run(settings, store, "a", OWNER, CONNECT, opinion(AUDIT))
    if previously_disabled:
        await store.run(lambda db: mcp_tools.disable(db, "docs", 1))
    check = asyncio.Event()
    release = asyncio.Event()

    async def hold(*args: object) -> mcp_tools.Audit:
        check.set()
        await release.wait()
        return mcp_tools.Audit.model_validate(AUDIT)

    monkeypatch.setattr(mcp_tools, "assess", hold)
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        group.create_task(
            run(
                settings,
                store,
                "b",
                "Обнови MCP docs",
                call("connect_mcp", "change", base=1, server="docs", purpose="Фигуры"),
            )
        )
        await check.wait()
        await run(
            settings,
            store,
            "c",
            "Отключи MCP docs",
            call("manage_mcp", "off", action="disable", server="docs", base=1),
            route="other",
        )
        release.set()
    assert tuple((await store.rows("SELECT source,enabled FROM mcp_servers"))[0]) == (1, 0)


async def test_hidden_mcp_entry(settings: Settings) -> None:
    from unittest.mock import Mock

    from ganesha.installation import Installation, install
    from ganesha.setup import Wizard

    screen = Mock()
    screen.field.side_effect = [URL, SECRET, URL + "2", "second", URL, "-"]
    wizard = Wizard(screen, Installation.load(settings.home))
    wizard.mcp_key()
    assert screen.field.call_args.kwargs["secret"]
    assert SECRET not in repr(wizard.settings) and SECRET not in repr(wizard.summary())
    wizard.mcp_key()
    assert len(wizard.settings.mcp_tokens) == 2
    await install(wizard.config, wizard.choices, wizard.changes, {})
    wizard.open(Installation.load(settings.home))
    assert wizard.settings.mcp_tokens[URL].get_secret_value() == SECRET
    wizard.mcp_key()
    assert list(wizard.settings.mcp_tokens) == [URL + "2"]
    assert (settings.home / "settings.json").stat().st_mode & 0o777 == 0o600


async def test_model_selects_connection_from_dialogue(
    settings: Settings, store: Database, remote: Remote
) -> None:
    for key, words, address in [
        ("one", "Подбери два источника", URL + "-other"),
        ("two", "Второй лучше", URL),
    ]:
        item = Input(actor="owner", external_id=key, route="local", text=words)
        (job,) = await accept(store, "terminal", [item])
        script = Script(final(f"Предложение\nПодключить MCP docs {address}?"))
        await Engine(settings, store, script.direct, MCP_TOOLS).run(job)
        await store.execute(
            "UPDATE outbox SET state='sent', delivered=unixepoch() WHERE job=?", job
        )
    (job,) = await accept(
        store,
        "terminal",
        [Input(actor="owner", external_id="go", route="local", text="Да, подключи")],
    )
    await Engine(settings, store, Script(CONNECT, opinion(AUDIT), final()).direct, MCP_TOOLS).run(
        job
    )
    assert not await store.rows("SELECT * FROM decisions")
    assert remote.trace.count("tools/list") == 2
    assert (
        URL
        == json.loads((await store.rows("SELECT spec FROM mcp_servers"))[0][0])["connection"]["url"]
    )


async def test_do_not_redirect_outstanding_calls(
    settings: Settings, store: Database, remote: Remote
) -> None:
    await run(settings, store, "a", OWNER, CONNECT, opinion(AUDIT))
    update = ModelResponse(
        [
            ToolCallPart("connect_mcp", {"server": "docs", "base": 1, "purpose": "Фигуры"}, "new"),
            *ASK.tool_calls,
        ],
        finish_reason="tool_call",
    )
    await run(settings, store, "b", "Обнови MCP docs", update, opinion(AUDIT))
    assert tuple((await store.rows("SELECT source,enabled FROM mcp_servers"))[0]) == (2, 1)
    assert not remote.trace.count("tools/call")
    assert (await store.rows("SELECT state FROM calls WHERE name=?", NATIVE))[0][0] == "denied"
    await run(settings, store, "c", "Прочти", ASK)
    assert remote.trace.count("tools/call") == 1


@pytest.mark.parametrize("stage", ["stall", "wait_list"])
async def test_concurrent_reads_and_cancellation(
    settings: Settings, store: Database, remote: Remote, stage: str
) -> None:
    await run(settings, store, "a", OWNER, CONNECT, opinion(AUDIT))
    remote.fault = stage
    async with asyncio.timeout(6), asyncio.TaskGroup() as group:
        group.create_task(run(settings, store, "b", "Выполни", ASK))
        await remote.trigger.wait()
        remote.fault = ""
        script = await run(settings, store, "c", "Другое задание", ASK, route="parallel")
        await store.run(lambda db: finish(db, 2, "cancelled"))
        await remote.closed.wait()
    assert "azure" in repr(script.requests[-1])
    assert (await store.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == "cancelled"
    assert remote.trace.count("tools/call") == 1 + (stage == "stall")


@pytest.mark.parametrize("words", ["Разберись, что даёт этот MCP " + URL, "Не подключай", "👍"])
async def test_availability_does_not_depend_on_words(
    settings: Settings, store: Database, remote: Remote, words: str
) -> None:
    script = await run(settings, store, "q", words)
    assert "connect_mcp" in script.schemas
    assert not remote.trace
    assert not await store.rows("SELECT * FROM package_checks")


@pytest.mark.parametrize(
    "text",
    [
        "Найди в докладе про MCP https://www.youtube.com/watch?v=abc123",
        "Объясни MCP https://example.org/blog#methods",
        "https://example.org/mcp/?lang=en",
        "https://example.org/mcp/?q=key",
        "В MCP Bearer токен или OAuth лучше?",
    ],
)
def test_preserve_ordinary_sources(text: str) -> None:
    assert Input(actor="owner", external_id="a", route="local", text=text).text == text


def test_pattern_field_is_not_a_regular_expression() -> None:
    mcp_wire.validate_schema({"type": "object", "properties": {"pattern": {"type": "string"}}})
    with pytest.raises(ValueError):
        mcp_wire.validate_schema(
            {"type": "object", "properties": {"shape": {"type": "string", "pattern": "unsafe"}}}
        )


@pytest.mark.parametrize("stage", ["stall", "wait_list"])
async def test_restart_does_not_repeat_interrupted_lookup(
    settings: Settings, store: Database, remote: Remote, stage: str
) -> None:
    await run(settings, store, "a", OWNER, CONNECT, opinion(AUDIT))
    remote.fault = stage
    async with asyncio.timeout(6), asyncio.TaskGroup() as group:
        task = group.create_task(run(settings, store, "b", "Фигура", ASK))
        await remote.trigger.wait()
        task.cancel()
    await store.run(recover)
    remote.fault = ""
    script = Script(final("Не удалось получить ответ"))
    await Engine(settings, store, script.direct, MCP_TOOLS).run(2)
    assert remote.trace.count("tools/call") == int(stage == "stall")
    assert "Чтение MCP прервано" in repr(script.requests[0])
    await run(settings, store, "c", "Повтори", ASK)
    assert remote.trace.count("tools/call") == 1 + int(stage == "stall")


@pytest.mark.parametrize(
    "words",
    [
        "Выключи MCP docs",
        "Отключи пожалуйста MCP «docs»",
        "Отключи MCP docs, пожалуйста",
        "Удали MCP docs полностью",
        "Удали MCP docs. Нет, лучше отключи",
    ],
)
async def test_management_phrases(store: Database, words: str) -> None:
    job = await enqueue(store, text=words)
    await store.run(lambda db: claim(db, job))
    order = await store.run(lambda db: mcp_tools.management(db, job))
    if "Нет" in words:
        assert not order
    else:
        assert order == (
            "delete" if words.startswith("Удали") else "disable",
            "docs",
        )


async def test_contextual_install_and_pattern(
    settings: Settings, store: Database, remote: Remote
) -> None:
    remote.schema = {
        **SCHEMA,
        "properties": {"shape": {"type": "string", "pattern": "^[a-z0-9-]+$"}},
    }
    await run(settings, store, "question", "Есть справочник?", final(f"Добавить источник {URL}?"))
    await store.execute("UPDATE outbox SET state='sent', delivered=unixepoch()")
    script = Script(
        call("enable_tools", "enable", names=["connect_mcp"]),
        CONNECT,
        opinion(AUDIT),
        call(NATIVE, "bad", shape="Circle!"),
        ASK,
        final(),
    )
    job = await enqueue(store, "reply", text="Ага, давай подключай))")
    await Engine(settings, store, script.direct, (*MCP_TOOLS, EnableTools)).run(job)
    assert URL in repr(script.requests[0])
    assert "connect_mcp" in script.schemas
    assert "Справочник фигур" in repr(script.requests[2])
    assert [r[0] for r in await store.rows("SELECT state FROM calls ORDER BY turn")] == [
        "done",
        "done",
        "rejected",
        "done",
    ]
    assert remote.trace.count("tools/call") == 1
    assert "azure" in repr(script.requests[-1])


def test_no_installers_in_background() -> None:
    tools = background.tools((*MCP_TOOLS, *SKILL_TOOLS))
    assert not {"connect_mcp", "manage_mcp", "install_skill", "change_skill"}.intersection(tools)


@pytest.mark.parametrize("pattern", ["^(a+)+$", "^.*$", "^[a-z]+[0-9]+$", "^[z-a]+$", 42])
def test_pattern_rejection_identifies_tool_without_echoing_schema(pattern: object) -> None:
    output = {"type": "object", "properties": {"private_field": {"pattern": pattern}}}
    with pytest.raises(Rejected, match="lookup · outputSchema") as error:
        mcp_wire.check_schema({"lookup": {"inputSchema": SCHEMA, "outputSchema": output}})
    assert "private_field" not in str(error.value)
    assert str(pattern) not in str(error.value)

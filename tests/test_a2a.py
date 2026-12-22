"""A2A 1.0. SDK транспорта получает настоящие пакеты, поставщики и полномочия вымышлены."""

import asyncio
import json
from typing import Any
from unittest.mock import Mock

import httpx2
import pytest
from pydantic import SecretStr, ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo
from test_engine import Script, enqueue, final
from test_skills import call

from ganesha import a2a, public_web
from ganesha import a2a_server as server
from ganesha import a2a_wire as wire
from ganesha.config import AgentServer, Peer, Settings
from ganesha.db import Database
from ganesha.direct import Router
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.inbox import Input, accept
from ganesha.installation import Installation, install
from ganesha.setup import Wizard
from ganesha.work import claim, finish, recover

URL = "https://lab.example/rpc"
KEY = "sample-private-test"
SOURCE = "Поручи A2A lab: Проверь цвет"
AGENT = "a2a:synthetic"
ACTION = call("a2a_action", "act")
type Data = dict[str, Any]


def peer(url: str = URL) -> Peer:
    return Peer(url=url, token=SecretStr(KEY))


def incoming(key: str, words: str = "цвет", **extra: Any) -> Data:
    return {
        "message": {"messageId": key, "role": "ROLE_USER", "parts": [{"text": words}], **extra},
        "configuration": {"returnImmediately": True},
    }


class Remote:
    def __init__(self) -> None:
        self.commands: list[Data] = []
        self.card = server.card(URL)
        self.state = "INPUT_REQUIRED"
        self.fault = ""
        self.entered = asyncio.Event()

    async def serve(self, request: httpx2.Request) -> httpx2.Response:
        assert (
            request.url.host == "93.184.216.34"
            and request.extensions["sni_hostname"] == "lab.example"
        )
        assert request.headers["A2A-Version"] == "1.0"
        assert "Cookie" not in request.headers
        if request.method == "GET":
            assert request.url.path == wire.CARD and "Authorization" not in request.headers
            if self.fault == "redirect":
                return httpx2.Response(302, headers={"Location": "https://other.example/"})
            if self.fault == "stall_card":
                self.entered.set()
                await asyncio.Event().wait()
            return httpx2.Response(200, json=self.card, headers={"Set-Cookie": "untrusted=1"})
        assert request.headers["Authorization"] == "Bearer " + KEY and request.url.path == "/rpc"
        item = json.loads(request.content)
        assert item["jsonrpc"] == "2.0"
        method, params = item["method"], item["params"]
        self.commands.append(item)
        reply: Data = {"jsonrpc": "2.0", "id": item["id"]}
        if self.fault == "stall":
            self.entered.set()
            await asyncio.Event().wait()
        if self.fault == "lost" or (self.fault == "send_lost" and method == "SendMessage"):
            raise TimeoutError
        if self.fault == "denied":
            return httpx2.Response(200, json={**reply, "error": {"code": -32001, "message": KEY}})
        if self.fault == "direct":
            reply["result"] = {"message": server.reply("t", "room", 9, "READY")}
            del reply["result"]["message"]["taskId"]
            return httpx2.Response(200, json=reply)
        task: Data = {"id": "t", "contextId": "room"}
        if method == "SendMessage":
            message = params["message"]
            assert message["role"] == "ROLE_USER" and message["messageId"]
            if "taskId" in message:
                assert message["taskId"] == "t" and message["contextId"] == "room"
                self.state = "COMPLETED"
                task["artifacts"] = [
                    {"artifactId": "r", "parts": [{"text": "R" * 8100 + "BLUE-77"}]}
                ]
        else:
            assert params["id"] == "t"
            if method == "CancelTask":
                self.state = "CANCELED"
        task["status"] = {"state": "TASK_STATE_" + self.state}
        if self.state == "INPUT_REQUIRED":
            task["status"]["message"] = server.reply("t", "room", 8, "Какой цвет?")
        if self.fault == "wrong":
            task["contextId"] = "other"
        if self.fault == "echo":
            task["status"]["message"] = server.reply("t", "room", 8, KEY)
        if self.fault == "packet":
            reply["id"] = "other"
        reply["result"] = {"task": task} if method == "SendMessage" else task
        return httpx2.Response(200, json=reply)


@pytest.fixture
def remote(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Remote:
    backend = Remote()
    settings.a2a_peers = {"lab": peer()}

    async def ip(site: httpx2.URL) -> str:
        assert str(site) == URL
        return "93.184.216.34"

    async def post(
        transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        return await backend.serve(request)

    monkeypatch.setattr(public_web, "destination", ip)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", post)
    return backend


async def admit(
    settings: Settings, db: Database, key: str = "1", route: str = "local", words: str = SOURCE
) -> int:
    item = Input(actor="owner", external_id=key, route=route, text=words)
    (job,) = await accept(db, "terminal", [item], settings=settings)
    return job


async def run(
    settings: Settings,
    db: Database,
    key: str,
    words: str,
    *actions: ModelResponse,
    route: str = "local",
) -> Script:
    script = Script(*(actions or (ACTION,)), final())
    await Engine(settings, db, script.direct, a2a.tools(settings)).run(
        await admit(settings, db, key, route, words)
    )
    return script


async def test_exact_task_and_recovery(settings: Settings, remote: Remote) -> None:
    async with Database(settings.database, create=True) as db:
        await run(settings, db, "0", "PRIVATE", final("owner only"))
        model = await run(settings, db, "1", SOURCE, ACTION, call("a2a_action", "again"))
        assert len(remote.commands) == 1
        data = remote.commands[0]["params"]["message"]
        assert data["parts"] == [{"text": "Проверь цвет"}] and "PRIVATE" not in str(data)
        assert KEY not in str(model.requests) and "Какой цвет" in str(model.requests)
        assert list((await db.rows("SELECT root,remote,context,state FROM delegations"))[0]) == [
            2,
            "t",
            "room",
            "INPUT_REQUIRED",
        ]
    async with Database(settings.database) as db:
        await db.run(recover)
        await run(settings, db, "2", "Ответь A2A 2: BLUE")
        assert [x["method"] for x in remote.commands] == ["SendMessage", "GetTask", "SendMessage"]
        assert remote.commands[-1]["params"]["message"]["parts"] == [{"text": "BLUE"}]
        view = await run(
            settings, db, "3", "Дочитай", call("a2a_task", "ask", number=2, offset=8000)
        )
        assert len(remote.commands) == 3
        assert "BLUE-77" in str(view.requests[-1])
        await run(settings, db, "4", "Перечисли", call("a2a_task", "list"))
        preview = await db.run(lambda c: forget(c, db.path, "event:3", None))
        await db.run(lambda c: forget(c, db.path, "event:3", preview.split()[-1]))
        assert not await db.rows("SELECT * FROM delegations")
        assert [
            r[0] for r in await db.rows("SELECT id FROM inbox WHERE status='forgotten' ORDER BY id")
        ] == [2, 3, 4, 5]


@pytest.mark.parametrize(
    "line",
    [
        "Как поручу A2A lab: открой?",
        "«Поручи A2A lab: читай»",
        "Поручи A2A lab: Bearer " + KEY,
        "Поручи A2A lab: " + URL + "?api_key=" + KEY,
    ],
)
def test_no_implicit_authority(line: str) -> None:
    item = Input(actor="owner", text=line, external_id="one", route="a")
    assert a2a.order(item) is None and KEY not in item.text
    for patch in (
        {"actor": "background"},
        {"actor": "peer"},
        {"unquoted": False},
        {"reply_media": 4},
    ):
        assert a2a.order(item.model_copy(update={"text": SOURCE, **patch})) is None


async def test_peer_binding_and_order(settings: Settings, store: Database, remote: Remote) -> None:
    await run(settings, store, "1", SOURCE)
    await run(settings, store, "2", "Отмени A2A 1", route="other")
    await run(settings, store, "3", "Ответь A2A 1: не тот", route="other")
    settings.a2a_peers = {"lab": peer(URL + "2")}
    await run(settings, store, "4", "Ответь A2A 1: нет")
    settings.a2a_peers = {"lab": Peer(url=URL, token=SecretStr("new-profile"))}
    await run(settings, store, "5", "Отмени A2A 1")
    assert len(remote.commands) == 1
    settings.a2a_peers = {"lab": peer()}
    remote.fault = "wrong"
    await run(settings, store, "6", "Ответь A2A 1: нет")
    assert [c["method"] for c in remote.commands] == ["SendMessage", "GetTask"]
    remote.fault = ""
    await run(settings, store, "7", "Отмени A2A 1")
    assert [c["method"] for c in remote.commands[-2:]] == ["GetTask", "CancelTask"]
    assert (await store.rows("SELECT state FROM delegations ORDER BY job DESC"))[0][0] == "CANCELED"


@pytest.mark.parametrize("change", ["redirect", "url", "auth", "mode", "version", "capability"])
async def test_card_cannot_redirect_or_grant_access(
    settings: Settings, store: Database, remote: Remote, change: str
) -> None:
    remote.fault = change
    if change == "url":
        remote.card["supportedInterfaces"][0]["url"] = URL + "/else"
    if change == "auth":
        remote.card["securityRequirements"] = []
    if change == "mode":
        remote.card["defaultInputModes"] = ["image/png"]
    if change == "version":
        remote.card["supportedInterfaces"][0]["protocolVersion"] = "0.3"
    if change == "capability":
        remote.card["capabilities"]["extensions"] = [{"required": True}]
    await run(settings, store, "1", SOURCE)
    assert not remote.commands
    assert (await store.rows("SELECT state FROM calls"))[0][0] == "rejected"


@pytest.mark.parametrize("fault", ["lost", "packet", "echo"])
async def test_interrupted_send_is_not_replayed(
    settings: Settings, remote: Remote, fault: str
) -> None:
    async with Database(settings.database, create=True) as db:
        remote.fault = fault
        await run(settings, db, "a", SOURCE)
        assert (await db.rows("SELECT status FROM inbox"))[0][0] == "uncertain"
    async with Database(settings.database) as db:
        await db.run(recover)
        await run(settings, db, "b", SOURCE)
        assert len(remote.commands) == 1
        assert not await db.rows("SELECT 1 FROM delegations WHERE state IS NOT NULL")
        assert KEY not in str([r[0] for r in await db.rows("SELECT result FROM calls")])


@pytest.mark.parametrize("fault", ["stall", "stall_card"])
async def test_crash_boundary(settings: Settings, remote: Remote, fault: str) -> None:
    remote.fault = fault
    async with Database(settings.database, create=True) as db:
        script = Script(ACTION, final())
        engine = Engine(settings, db, script.direct, a2a.tools(settings))
        task = asyncio.create_task(engine.run(await admit(settings, db)))
        try:
            await asyncio.wait_for(remote.entered.wait(), 5)
            assert not db.writes.locked()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    async with Database(settings.database) as db:
        await db.run(recover)
        if fault == "stall":
            assert (await db.rows("SELECT status FROM inbox"))[0][0] == "uncertain"
            assert len(remote.commands) == 1
        else:
            assert not remote.commands and not await db.rows(
                "SELECT 1 FROM calls WHERE state='unknown'"
            )


@pytest.mark.parametrize("answer", ["direct", "AUTH_REQUIRED", "denied"])
async def test_other_return_modes(
    settings: Settings, store: Database, remote: Remote, answer: str
) -> None:
    if answer == "AUTH_REQUIRED":
        remote.state = answer
    else:
        remote.fault = answer
    script = await run(settings, store, "1", SOURCE)
    assert len(remote.commands) == 1
    assert KEY not in str(script.requests)
    assert {"direct": "READY", "AUTH_REQUIRED": "вне чата", "denied": "отклонил"}[answer] in str(
        script.requests[-1]
    )
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "done"


async def send(store: Database, params: Data, *, wait: bool = False, source: str = AGENT) -> Data:
    if wait:
        params = {**params, "configuration": {"historyLength": 4}}
    reply = await server.request(store, source, "SendMessage", params)
    return dict(reply["task"])


async def test_incoming_context_isolated_and_durable(settings: Settings) -> None:
    script = Script(final("ASK\nКакой цвет?"), final("BLUE"))
    initial = incoming("one", "Пример задачи", contextId="shared")
    async with Database(settings.database, create=True) as db:
        local = await enqueue(db, text="PRIVATE OWNER SECRET")
        await db.run(lambda c: finish(c, local, "done", "PRIVATE ANSWER"))
        other = await send(db, incoming("two", "PRIVATE PEER", contextId="shared"))
        await server.request(db, AGENT, "CancelTask", {"id": other["id"]})
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            run = group.create_task(server.worker(db, script.direct, {AGENT}))
            task = await send(db, initial, wait=True)
            run.cancel()
        remote = task["id"]
        assert task["contextId"] == "shared"
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        assert task["status"]["message"]["parts"] == [{"text": "Какой цвет?"}]
        assert await send(db, initial, wait=True) == task
        with pytest.raises(server.Fault) as changed:
            await send(db, incoming("one", "другое"))
        assert changed.value.code == -32602
    async with Database(settings.database) as db:
        await db.run(recover)
        for method in ("GetTask", "CancelTask"):
            with pytest.raises(server.Fault) as hidden:
                await server.request(db, "a2a:other", method, {"id": remote})
            assert hidden.value.code == -32001
        message = incoming("three", "синий", taskId=remote, contextId="shared")
        with pytest.raises(server.Fault):
            await send(db, message, source="a2a:other")
        with pytest.raises(server.Fault):
            await send(db, incoming("three", "синий", taskId=remote, contextId="mismatch"))
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            run = group.create_task(server.worker(db, script.direct, {AGENT}))
            done = await send(db, message, wait=True)
            run.cancel()
        assert done["id"] == remote and done["status"]["state"] == "TASK_STATE_COMPLETED"
        assert done["artifacts"][0]["parts"] == [{"text": "BLUE"}]
        assert [x["parts"][0]["text"] for x in done["history"]] == [
            "Пример задачи",
            "Какой цвет?",
            "синий",
            "BLUE",
        ]
        data = await server.request(db, AGENT, "GetTask", {"id": remote, "historyLength": 1})
        assert data["history"] == done["history"][-1:]
        assert await send(db, message, wait=True) == done
        with pytest.raises(server.Fault):
            await send(db, incoming("four", taskId=remote))
        with pytest.raises(server.Fault):
            await server.request(db, AGENT, "CancelTask", {"id": remote})
        assert len(script.requests) == 2 and not script.schemas
        assert "PRIVATE" not in repr(script.requests)
        assert all(t in repr(script.requests[-1]) for t in ("синий", "Какой цвет", "Пример задачи"))
        assert not await db.rows("SELECT 1 FROM outbox WHERE job!=?", local)
        from ganesha.recall import find

        assert "Пример задачи" not in str(
            await db.run(lambda c: find(c, "Пример", "history", False, 5, None))
        )


async def test_cancellation_releases_the_next_peer(store: Database) -> None:
    started = asyncio.Event()
    interrupted = asyncio.Event()

    class Slow(Script):
        async def ask(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not started.is_set():
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    interrupted.set()
            return await super().ask(messages, info)

    script = Slow(final("ASK\nПродолжим?"))
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        run = group.create_task(server.worker(store, script.direct, {AGENT}))
        first = await send(store, incoming("one"))
        await started.wait()
        lookup = {"id": first["id"]}
        working = await server.request(store, AGENT, "GetTask", lookup)
        assert working["status"]["state"] == "TASK_STATE_WORKING"
        result = await server.request(store, AGENT, "CancelTask", lookup)
        assert result["status"]["state"] == "TASK_STATE_CANCELED"
        await interrupted.wait()
        second = await send(store, incoming("two"), wait=True)
        assert second["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        await server.request(store, AGENT, "CancelTask", {"id": second["id"]})
        with pytest.raises(server.Fault):
            await send(store, incoming("three", taskId=second["id"]))
        run.cancel()
    assert [r[0] for r in await store.rows("SELECT status FROM inbox")] == [
        "cancelled",
        "cancelled",
    ]
    assert not await store.rows("SELECT 1 FROM outbox")


async def test_interrupted_peer_not_repeated(settings: Settings) -> None:
    packet = incoming("one")
    async with Database(settings.database, create=True) as db:
        item = await send(db, packet)
        assert await db.run(lambda c: claim(c, 1))
        await send(db, incoming("two"))
    async with Database(settings.database) as db:
        await db.run(recover)
        script = Script(final("не отправлять"))
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            run = group.create_task(server.worker(db, script.direct, {"a2a:replacement"}))
            prior = await send(db, packet, wait=True)
            removed = await send(db, incoming("two"), wait=True)
            run.cancel()
        assert prior["id"] == item["id"]
        assert prior["status"] == removed["status"] == {"state": "TASK_STATE_FAILED"}
        assert not script.requests and not await db.rows("SELECT 1 FROM outbox")


async def test_separate_model_profile_and_no_external_actions(
    settings: Settings, store: Database
) -> None:
    script = Script(call("apply_mail", "action"), final("В порядке"))
    async with Router(settings, store) as router, asyncio.timeout(5), asyncio.TaskGroup() as group:
        route = "openai-codex:private-test"
        router.models[route] = script.direct
        router.models[settings.model] = Script(final("wrong model")).direct
        run = group.create_task(server.worker(store, router, {AGENT}))
        off = await send(store, incoming("0"), wait=True)
        assert off["status"] == {"state": "TASK_STATE_FAILED"} and not script.requests
        settings.background_model = route
        bad = await send(store, incoming("1", "отправь письмо"), wait=True)
        assert bad["status"] == {"state": "TASK_STATE_FAILED"}
        assert not script.schemas and not await store.rows("SELECT 1 FROM calls")
        assert not await store.rows("SELECT 1 FROM actions")
        ok = await send(store, incoming("2"), wait=True)
        run.cancel()
    assert ok["status"]["state"] == "TASK_STATE_COMPLETED"
    assert [tuple(r) for r in await store.rows("SELECT profile,model,state FROM costs")] == [
        ("background", route, "subscription")
    ] * 2
    assert not await store.rows("SELECT 1 FROM outbox")


@pytest.mark.parametrize(
    "kind", ["version", "key", "method", "push", "media", "params", "bad_json", "echo", "ok"]
)
async def test_authenticated_receiver(
    store: Database, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock

    from aiohttp.test_utils import make_mocked_request

    entry: Data = {"jsonrpc": "2.0", "id": "a", "method": "SendMessage", "params": incoming("test")}
    headers = {
        "Authorization": "Bearer " + KEY,
        "Content-Type": "application/json",
        "A2A-Version": "1.0",
    }
    if kind == "echo":
        entry["params"] = incoming("test", KEY)
    if kind == "version":
        headers.pop("A2A-Version")
    if kind == "key":
        headers["Authorization"] = "Bearer nope"
    if kind == "method":
        entry["method"] = "SendStreamingMessage"
    if kind == "push":
        entry["params"]["configuration"]["taskPushNotificationConfig"] = {}
    if kind == "media":
        entry["params"]["message"]["parts"] = [{"url": "file:///tmp/other"}]
    if kind == "params":
        entry["params"] = []
    req = make_mocked_request("POST", "/rpc", headers=headers)
    raw = b"{" if kind == "bad_json" else json.dumps(entry).encode()
    monkeypatch.setattr(req, "read", AsyncMock(return_value=raw))
    reply = await server.handle(req, store, {("Bearer " + KEY).encode(): AGENT})
    rows = await store.rows("SELECT source,actor,payload FROM inbox")
    if kind == "key":
        assert reply.status == 401
    elif kind == "ok":
        assert (
            json.loads(reply.text or "")["result"]["task"]["status"]["state"]
            == "TASK_STATE_SUBMITTED"
        )
        assert len(rows) == 1 and rows[0][0] == AGENT and rows[0][1] == "peer"
        assert KEY not in rows[0][2]
        return
    else:
        body = json.loads(reply.text or "")
        assert "error" in body and KEY not in str(body)
    assert not rows


@pytest.mark.parametrize(
    "url",
    [
        "http://lab.example/rpc",
        "http://127.0.0.1:20/rpc",
        "https://127.0.0.1/path",
        "https://user@lab.example/rpc",
        URL + "?a=b",
        URL + "#a",
    ],
)
def test_profile_boundaries(url: str) -> None:
    with pytest.raises(ValidationError):
        peer(url)


async def test_a2a_setup_is_opt_in(settings: Settings) -> None:
    assert not a2a.tools(settings) and settings.a2a_server is None
    with pytest.raises(ValidationError):
        AgentServer(url=URL, clients={"one": SecretStr(KEY), "two": SecretStr(KEY)})
    local = "http://127.0.0.1:8766/rpc"
    screen = Mock()
    screen.field.side_effect = [
        json.dumps({"lab": {"url": URL, "token": KEY}}),
        json.dumps({"url": local, "clients": {"one": KEY + "2"}}),
        "-",
        "-",
    ]
    wizard = Wizard(screen, Installation.load(settings.home))
    wizard.agent_profile("a2a_peers")
    wizard.agent_profile("a2a_server")
    assert all(c.kwargs["secret"] for c in screen.field.call_args_list)
    assert KEY not in repr(wizard.settings) and KEY not in repr(wizard.summary())
    await install(wizard.config, wizard.choices, wizard.changes, {})
    wizard.open(Installation.load(settings.home))
    assert wizard.settings.a2a_peers["lab"] == peer()
    assert wizard.settings.a2a_server == AgentServer(
        url=local, clients={"one": SecretStr(KEY + "2")}
    )
    wizard.agent_profile("a2a_server")
    wizard.agent_profile("a2a_peers")
    assert not wizard.settings.a2a_peers and wizard.settings.a2a_server is None


async def test_local_erasure_of_peer_task(store: Database) -> None:
    script = Script(final("ASK\nНазови цвет"), final("BLUE"))
    initial = incoming("one", "PRIVATE PEER TASK")
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        run = group.create_task(server.worker(store, script.direct, {AGENT}))
        first = await send(store, initial, wait=True)
        await send(store, incoming("two", "BLUE", taskId=first["id"]), wait=True)
        run.cancel()
    preview = await store.run(lambda c: forget(c, store.path, "event:2", None))
    assert "event:1" in preview
    await store.run(lambda c: forget(c, store.path, "event:2", preview.split()[-1]))
    with pytest.raises(server.Fault):
        await server.request(store, AGENT, "GetTask", {"id": first["id"]})
    with pytest.raises(server.Fault):
        await send(store, initial)
    assert not await store.rows("SELECT * FROM peer_inputs")
    assert not await store.rows(
        "SELECT 1 FROM inbox WHERE status!='forgotten' OR answer IS NOT NULL"
    )


async def test_profile_is_frozen_at_telegram_ingress(settings: Settings, remote: Remote) -> None:
    from zoneinfo import ZoneInfo

    from ganesha.telegram_sessions import receive
    from ganesha.turns import record

    item = Input(actor="owner", external_id="42", route="telegram:321:42:0", text=SOURCE)
    async with Database(settings.database, create=True) as db:
        await db.run(
            lambda c: receive(
                c,
                "telegram:321",
                item,
                ZoneInfo("UTC"),
                is_reply=False,
                to_menu=False,
                settings=settings,
            )
        )
        assert await db.run(lambda c: claim(c, 1))
        await db.run(
            lambda c: record(c, 1, "synthetic:one", ACTION, {"a2a_action": a2a.Delegate}, None)
        )
    async with Database(settings.database) as db:
        await db.run(recover)
        settings.a2a_peers = {"lab": Peer(url=URL, token=SecretStr("new-profile"))}
        script = Script(final())
        await Engine(settings, db, script.direct, a2a.tools(settings)).run(1)
        assert not remote.commands
        assert tuple((await db.rows("SELECT state,action FROM calls"))[0]) == ("rejected", None)
        assert "профил" in str(script.requests)


async def test_unknown_followup_keeps_erasure_link(
    settings: Settings, store: Database, remote: Remote
) -> None:
    from ganesha.work import resolve

    await run(settings, store, "1", SOURCE)
    remote.fault = "send_lost"
    await run(settings, store, "2", "Ответь A2A 1: SECRET-ALPHA")
    assert (await store.rows("SELECT status FROM inbox WHERE id=2"))[0][0] == "uncertain"
    with pytest.raises(RuntimeError, match="сверьте"):
        await store.run(lambda c: forget(c, store.path, "event:1", None))
    await store.run(lambda c: resolve(c, 2, "applied"))
    preview = await store.run(lambda c: forget(c, store.path, "event:1", None))
    assert "SECRET-ALPHA" in preview
    await store.run(lambda c: forget(c, store.path, "event:1", preview.split()[-1]))
    assert not await store.rows("SELECT 1 FROM inbox WHERE status!='forgotten'")


async def test_inspect_names_uncertain_attempt(
    settings: Settings, remote: Remote, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    from ganesha.cli import run as cli

    async with Database(settings.database, create=True) as db:
        remote.fault = "lost"
        await run(settings, db, "1", SOURCE)
        message = remote.commands[0]["params"]["message"]["messageId"]
    await cli(Namespace(command="inspect", job=1), settings)
    output = capsys.readouterr().out
    assert KEY not in output and all(
        x in output for x in ("lab", "SendMessage", message, "Проверь цвет")
    )


@pytest.mark.parametrize("configured", [True, False])
async def test_terminal_request_never_goes_to_replacement(
    settings: Settings, remote: Remote, configured: bool
) -> None:
    settings.a2a_peers = {"lab": peer(URL + "2")} if configured else {}
    async with Database(settings.database, create=True) as db:
        job = await admit(settings, db)
    settings.a2a_peers = {"lab": peer()}
    async with Database(settings.database) as db:
        await db.run(recover)
        script = Script(ACTION, final())
        await Engine(settings, db, script.direct, a2a.tools(settings)).run(job)
        assert not remote.commands
        assert tuple((await db.rows("SELECT state,action FROM calls"))[0]) == ("rejected", None)


@pytest.mark.parametrize("configured", [True, False])
@pytest.mark.parametrize("words", ["Ответь A2A 1: TEST_OFFLINE", "Отмени A2A 1"])
async def test_restored_peer_cannot_authorize_earlier_followup(
    settings: Settings, remote: Remote, configured: bool, words: str
) -> None:
    async with Database(settings.database, create=True) as db:
        await run(settings, db, "1", SOURCE)
        settings.a2a_peers = {"lab": peer(URL + "2")} if configured else {}
        job = await admit(settings, db, "2", words=words)
    settings.a2a_peers = {"lab": peer()}
    async with Database(settings.database) as db:
        await db.run(recover)
        script = Script(ACTION, final())
        await Engine(settings, db, script.direct, a2a.tools(settings)).run(job)
        assert [x["method"] for x in remote.commands] == ["SendMessage"]
        assert "профил" in str(script.requests)
        preview = await db.run(lambda c: forget(c, db.path, "event:1", None))
        assert words in preview

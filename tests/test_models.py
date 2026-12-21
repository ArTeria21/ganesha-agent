import asyncio
import json
from decimal import Decimal
from functools import partial
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from test_telegram import Wire, bind, running, update

from ganesha.config import Settings, Tariff
from ganesha.costs import Unavailable, account, describe, price, reconcile, reserve
from ganesha.db import Database
from ganesha.direct import Direct, Router, probe
from ganesha.engine import Engine
from ganesha.inbox import Input, accept
from ganesha.routing import selected
from ganesha.work import recover

HOSTS = {
    "openai": "api.openai.com",
    "google": "generativelanguage.googleapis.com",
    "openrouter": "openrouter.ai",
    "anthropic": "api.anthropic.com",
}
QUERY: list[ModelMessage] = [ModelRequest([UserPromptPart("проверочный вопрос")])]


def fixture(host: str, tool: bool, cut: bool) -> dict[str, Any]:
    args = {"path": "source"}
    name = "read_file"
    text = "Готово"
    mid = "new-model"
    key = "first" if tool else "last"
    usage = {"input_tokens": 42, "output_tokens": 25, "total_tokens": 67}
    if host == HOSTS["openai"]:
        item: dict[str, Any] = (
            {
                "type": "function_call",
                "id": "fc_tool",
                "name": name,
                "arguments": json.dumps(args),
                "call_id": "call_1",
                "status": "completed",
            }
            if tool
            else {
                "type": "message",
                "id": "msg",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
                "status": "completed",
            }
        )
        return {
            "id": key,
            "object": "response",
            "model": mid,
            "created_at": 1797854348,
            "status": "incomplete" if cut else "completed",
            "output": [item],
            "usage": usage,
            "incomplete_details": {"reason": "max_output_tokens"} if cut else None,
        }
    if host == HOSTS["openrouter"]:
        content: dict[str, Any] = {"role": "assistant"}
        if tool:
            content["tool_calls"] = [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ]
        else:
            content["content"] = text
        return {
            "id": key,
            "created": 1797854348,
            "object": "chat.completion",
            "model": mid,
            "provider": "example",
            "choices": [
                {
                    "index": 0,
                    "message": content,
                    "finish_reason": "length" if cut else "tool_calls" if tool else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 42,
                "completion_tokens": 25,
                "total_tokens": 67,
                "cost": 0.001,
            },
        }
    if host == HOSTS["anthropic"]:
        content = (
            {"type": "tool_use", "id": "toolu_1", "name": name, "input": args}
            if tool
            else {"type": "text", "text": text}
        )
        return {
            "id": key,
            "type": "message",
            "role": "assistant",
            "model": mid,
            "content": [content],
            "stop_reason": "max_tokens" if cut else "tool_use" if tool else "end_turn",
            "usage": usage,
        }
    assert host == HOSTS["google"]
    part = {"functionCall": {"name": name, "args": args}} if tool else {"text": text}
    return {
        "responseId": key,
        "modelVersion": mid,
        "candidates": [
            {
                "content": {"role": "model", "parts": [part]},
                "finishReason": "MAX_TOKENS" if cut else "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 42,
            "candidatesTokenCount": 25,
            "totalTokenCount": 67,
        },
    }


@pytest.mark.parametrize("provider", HOSTS)
@pytest.mark.parametrize("outcome", ["ok", "length", "limited", "timeout"])
async def test_real_adapters(
    settings: Settings, store: Database, provider: str, outcome: str
) -> None:
    setattr(settings, provider + "_api_key", SecretStr("test-" + provider))
    settings.model = (
        "openrouter:example/new-model" if provider == "openrouter" else provider + ":new-model"
    )
    settings.max_tokens = 256
    (settings.workspace / "source").write_text("only-a-test")
    seen: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if outcome == "timeout":
            raise httpx2.ReadTimeout("private-error")
        if outcome == "limited":
            return httpx2.Response(
                429,
                json={
                    "error": {"code": 429, "message": "private-error", "type": "rate_limit_error"}
                },
            )
        return httpx2.Response(
            200, json=fixture(request.url.host, len(seen) == 1, outcome == "length")
        )

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(reply), timeout=120) as client,
        Router(settings, store) as router,
    ):
        router.clients[provider] = client
        (job,) = await accept(
            store, "test", [Input(external_id="1", route="local", actor="owner", text="прочти")]
        )
        await Engine(settings, store, router).run(job)
    assert len(seen) == (2 if outcome == "ok" else 1)
    assert all(r.url.host == HOSTS[provider] for r in seen)
    for r in seen:
        req = json.loads(r.content)
        assert (
            req.get("max_tokens")
            or req.get("max_output_tokens")
            or req["generationConfig"]["maxOutputTokens"]
        ) == 256
        assert ("test-" + provider) in str(dict(r.headers))
        if provider == "openai":
            assert req["store"] is False
    result = (await store.rows("SELECT status,answer FROM inbox"))[0]
    costs = await store.rows("SELECT * FROM costs")
    assert len(seen) == len(costs)
    assert "private-error" not in result["answer"] and "private-error" not in repr(
        [dict(c) for c in costs]
    )
    states = [r[0] for r in await store.rows("SELECT state FROM calls")]
    if outcome == "ok":
        assert states == ["done"] and result["answer"] == "Готово"
        assert b"only-a-test" in seen[-1].content
        assert [(r["input_tokens"], r["output_tokens"]) for r in costs] == [(42, 25)] * 2
        if provider == "openrouter":
            assert costs[0]["amount"] == 1000
    else:
        assert result["status"] == "failed" and states == (
            ["denied"] if outcome == "length" else []
        )
        if outcome == "timeout":
            assert costs[0]["state"] == "unknown"


async def test_switch_during_request_survives_restart(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def skip_catalogs(store: Database, settings: Settings) -> None:
        return

    monkeypatch.setattr("ganesha.service.catalogs", skip_catalogs)
    settings.openai_api_key = SecretStr("synthetic")
    settings.anthropic_api_key = SecretStr("synthetic")
    settings.google_api_key = SecretStr("synthetic")
    settings.model = "openai:one"
    (settings.workspace / "source").write_text("test text")
    wire = Wire()
    arrived = asyncio.Event()
    release = asyncio.Event()

    async def initial(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        arrived.set()
        await release.wait()
        return ModelResponse(
            [ToolCallPart("read_file", {"path": "source"}, "id")], finish_reason="tool_call"
        )

    async def next_one(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert (
            "test text" in repr(messages)
            and "read_file" in repr(messages)
            and "/model" not in repr(messages)
        )
        return ModelResponse([TextPart("новый ответ")], finish_reason="stop")

    async with Database(settings.database, create=True) as db, Router(settings, db) as router:
        await bind(db)
        router.models = {
            "openai:one": Direct("openai:one", FunctionModel(initial)),
            "anthropic:new": Direct("anthropic:new", FunctionModel(next_one)),
        }
        async with running(Engine(settings, db, router), wire):
            wire.input.put_nowait([update(2, "первый", 17)])
            await arrived.wait()
            wire.input.put_nowait(
                [update(3, "/model anthropic:new", 17), update(4, "/model фон google:test", 17)]
            )
            assert "anthropic:new" in (await wire.sent.get()).text
            assert "заблокирован" in (await wire.sent.get()).text
            release.set()
            assert (await wire.sent.get()).text == "новый ответ"
        assert [r["model"] for r in await db.rows("SELECT model FROM turns ORDER BY id")] == [
            "openai:one",
            "anthropic:new",
        ]
    async with Database(settings.database) as db:
        assert await db.run(lambda c: selected(c, settings, "chat")) == "anthropic:new"
        assert await db.run(lambda c: selected(c, settings, "background")) == "google:test"


async def test_budget_and_reconciliation(settings: Settings, store: Database) -> None:
    name = "google:new"
    tariff = Tariff(context=1000, input=Decimal(2), output=Decimal(10))
    settings.max_tokens = 500
    settings.tariffs = {name: tariff}
    assert price(tariff, 1000, 500) == 7000
    request = partial(reserve, settings=settings, job=None, profile="background", model=name)
    with pytest.raises(Unavailable):
        await store.run(request)
    settings.background_budget_usd = Decimal("0.007")
    receipts = await asyncio.gather(store.run(request), store.run(request), return_exceptions=True)
    assert sum(isinstance(r, Unavailable) for r in receipts) == 1
    await store.run(recover)
    assert "резерв" in await store.run(describe)
    await store.execute("UPDATE costs SET started=started-90000")
    with pytest.raises(Unavailable):
        await store.run(request)
    await store.run(lambda c: reconcile(c, 1, Decimal(0)))
    number = await store.run(request)
    result = ModelResponse(
        [TextPart("готово")], usage=RequestUsage(input_tokens=42, output_tokens=25)
    )
    await store.run(lambda c: account(c, settings, number, name, result))
    assert (await store.rows("SELECT amount FROM costs WHERE id=?", number))[0][0] == 334
    with pytest.raises(Unavailable):
        await store.run(lambda c: reserve(c, settings, None, "background", "google:unknown"))
    with pytest.raises(Unavailable):
        await store.run(lambda c: reserve(c, settings, None, "live", name))
    await store.run(lambda c: reserve(c, settings, None, "background", "openai-codex:test"))


async def test_live_probe_requires_consent_and_real_return(
    settings: Settings, store: Database
) -> None:
    route = "openai:test"
    settings.openai_api_key = SecretStr("synthetic")
    settings.tariffs = {route: Tariff(context=8192, input=Decimal(1), output=Decimal(1))}
    settings.live_budget_usd = Decimal(1)

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert "secret-previous" not in repr(messages)
        if len(messages) == 1:
            return ModelResponse(
                [ToolCallPart("read_sample", {}, "sample")], finish_reason="tool_call"
            )
        word = str(getattr(messages[-1].parts[0], "content", None))
        return ModelResponse([TextPart(word)], finish_reason="stop")

    await accept(
        store,
        "test",
        [Input(external_id="x", route="local", actor="owner", text="secret-previous")],
    )
    async with Router(settings, store) as router:
        router.models[route] = Direct(route, FunctionModel(reply))
        with pytest.raises(Unavailable):
            await probe(router, route)
        settings.live_tests = route
        assert "проверены" in await probe(router, route)
    assert len(await store.rows("SELECT * FROM costs WHERE profile='live'")) == 2
    assert (await store.rows("SELECT model FROM probes"))[0][0] == route
    assert not await store.rows("SELECT * FROM turns")


@pytest.mark.parametrize("provider", ["openai", "openrouter", "anthropic"])
async def test_profile_headers_are_isolated(
    settings: Settings, store: Database, provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("OPENAI_CUSTOM_HEADERS", "ANTHROPIC_CUSTOM_HEADERS"):
        monkeypatch.setenv(name, "Authorization: other\nX-API-Key: other\nX-Secret: other")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "other")
    monkeypatch.setenv("OPENAI_ORG_ID", "other")
    setattr(settings, provider + "_api_key", SecretStr("isolated"))
    seen = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers)
        return httpx2.Response(200, json=fixture(request.url.host, False, False))

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http,
        Router(settings, store) as router,
    ):
        router.clients[provider] = http
        model = await router.select(
            None, route=provider + (":vendor/test" if provider == "openrouter" else ":test")
        )
        await model.request(QUERY, [])
    assert len(seen) == 1 and "other" not in str(dict(seen[0]))
    assert seen[0].get("authorization") == "Bearer isolated"


@pytest.mark.parametrize("provider", ["openrouter", "google"])
async def test_no_implicit_continuation_or_partial_action(
    settings: Settings, store: Database, provider: str
) -> None:
    setattr(settings, provider + "_api_key", SecretStr("test"))
    settings.model = "openrouter:org/one" if provider == "openrouter" else "google:one"
    seen = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.host)
        obj = fixture(request.url.host, len(seen) == 1, False)
        if provider == "openrouter":
            obj["choices"][0]["native_finish_reason"] = "MAX_TOKENS"
        elif len(seen) == 1:
            obj["candidates"][0].update(finishReason="CONTINUATION", continuationToken="cHJvYmU=")
        return httpx2.Response(200, json=obj)

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(reply), timeout=120) as client,
        Router(settings, store) as router,
    ):
        router.clients[provider] = client
        (job,) = await accept(
            store, "test", [Input(external_id="1", route="cli", actor="owner", text="прочти")]
        )
        await Engine(settings, store, router).run(job)
    assert len(seen) == 1
    assert not await store.rows("SELECT 1 FROM calls WHERE state!='denied'")
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "failed"


@pytest.mark.parametrize("upstream", [None, 0.01])
async def test_byok_counts_upstream_or_keeps_ceiling(
    settings: Settings, store: Database, upstream: float | None
) -> None:
    settings.openrouter_api_key = SecretStr("synthetic")
    route = "openrouter:org/test"
    settings.live_tests = route
    settings.live_budget_usd = Decimal("0.012")
    settings.max_tokens = 500
    settings.tariffs = {
        route: Tariff(context=1000, input=Decimal(1), output=Decimal(1), request=Decimal("0.01"))
    }

    def reply(request: httpx2.Request) -> httpx2.Response:
        obj = fixture(request.url.host, False, False)
        obj["usage"].update(
            cost=0.0003, is_byok=True, cost_details={"upstream_inference_cost": upstream}
        )
        return httpx2.Response(200, json=obj)

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(reply)) as client,
        Router(settings, store) as router,
    ):
        router.clients["openrouter"] = client
        model = await router.select(None, "live", route)
        await model.request(QUERY, [])
        row = (await store.rows("SELECT * FROM costs"))[0]
        if upstream is None:
            assert row["amount"] is None and row["ceiling"] == 11500
        else:
            assert row["amount"] == 10300 and row["state"] == "billed"
        with pytest.raises(Unavailable, match="лимита"):
            await model.request(QUERY, [])


async def test_switch_does_not_repeat_command(settings: Settings, store: Database) -> None:
    settings.openai_api_key = settings.anthropic_api_key = SecretStr("test")
    settings.model = "openai:one"
    seen = []

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(repr(messages))
        if len(seen) == 1:
            await store.execute("INSERT INTO preferences VALUES ('chat','anthropic:two')")
        if len(seen) <= 2:
            return ModelResponse(
                [ToolCallPart("shell", {"command": "printf x >> count"}, f"call-{len(seen)}")],
                finish_reason="tool_call",
            )
        return ModelResponse([TextPart("готово")], finish_reason="stop")

    async with Router(settings, store) as router:
        for route in ["openai:one", "anthropic:two"]:
            router.models[route] = Direct(route, FunctionModel(reply))
        (job,) = await accept(
            store, "test", [Input(external_id="1", route="cli", actor="owner", text="запиши")]
        )
        await Engine(settings, store, router).run(job)
    assert (settings.workspace / "count").read_text() == "x"
    assert len(seen) == 3 and "Вызов не повторялся" in seen[-1]
    assert [r[0] for r in await store.rows("SELECT reused FROM calls ORDER BY turn")] == [0, 1]

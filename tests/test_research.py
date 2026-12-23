import asyncio
import json
import sqlite3
from decimal import Decimal
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr, ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_telegram import Wire, bind, running, update

from ganesha import parallel, public_web
from ganesha.config import Settings
from ganesha.costs import Unavailable
from ganesha.db import Database
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.inbox import Input, accept
from ganesha.research import (
    Extract,
    ReadPage,
    ResearchPython,
    Search,
    probe_parallel,
    tools,
)
from ganesha.sources import OpenSource
from ganesha.tools import Context, Tool, ToolFailure
from ganesha.work import claim, recover

A, B, C, D = [f"https://museum.example.org/{key}" for key in "abcd"]
ASK: dict[str, Any] = {
    "objective": "Адрес музея с сайта организатора",
    "search_queries": ["Museum Wien Adresse"],
}


class Provider:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.hosts: list[str] = []
        self.status = 200
        self.wait = False
        self.ready = asyncio.Event()
        self.pending = 0
        self.peak = 0

    async def dispatch(self, req: httpx2.Request) -> httpx2.Response:
        args = json.loads(req.content)
        assert req.headers["x-api-key"] == "synthetic" and "authorization" not in req.headers
        self.bodies.append(args)
        self.hosts.append(req.url.host)
        self.pending += 1
        self.peak = max(self.peak, self.pending)
        try:
            self.ready.set()
            if self.wait:
                await asyncio.Future[None]()
            await asyncio.sleep(0.01)
        finally:
            self.pending -= 1
        if self.status != 200:
            return httpx2.Response(self.status, json={"message": "sensitive"})
        if req.url.path == "/v1/search":
            return httpx2.Response(
                200,
                json={
                    "search_id": "one",
                    "results": [
                        {
                            "title": "Музей",
                            "url": B,
                            "excerpts": ["Официальный адрес — Hauptplatz 7"],
                            "publish_date": "2026-03-19",
                        }
                    ],
                    "usage": [{"name": "sku_search", "count": 1}],
                },
            )
        assert req.url.path == "/v1/extract"
        urls = args["urls"]
        pages = [
            {
                "title": "Музей",
                "url": url,
                "excerpts": ["Выставка"],
                "full_content": "a" * 15020 + "с 15:00",
                "acquired_at": "2026-12-01T00:00:00Z",
                "final_url": url + "/target",
            }
            for url in reversed(urls)
            if url in (B, C)
        ]
        return httpx2.Response(
            200,
            json={
                "extract_id": "two",
                "results": pages,
                "errors": [{"url": A, "error_type": "fetch_failed", "http_status_code": 404}]
                if A in urls
                else [],
            },
        )


@pytest.fixture
def provider(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Provider:
    settings.parallel_api_key = SecretStr("synthetic")
    settings.parallel_rates = {"search:fast": Decimal("0.01"), "extract:fast": Decimal("0.001")}
    host = Provider()
    monkeypatch.setattr(
        parallel,
        "transport",
        lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(host.dispatch)),
    )
    return host


async def context(
    settings: Settings, db: Database, route: str = "local", *, background: bool = False
) -> Context:
    item = Input(
        external_id=route,
        route=route,
        actor="background" if background else "owner",
        text="Проверь",
    )
    (job,) = await accept(db, "test", [item])
    await db.run(lambda c: claim(c, job))
    return Context(settings, db, job, item)


async def test_single_search_and_source(
    settings: Settings, store: Database, provider: Provider
) -> None:
    wire = Wire()
    await bind(store)
    answer = f"Адрес музея — Hauptplatz 7. [Музей]({B})"
    requests = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(messages)
        if len(requests) == 1:
            return ModelResponse([ToolCallPart("search", ASK)], finish_reason="tool_call")
        return ModelResponse([TextPart(answer)], finish_reason="stop")

    settings.parallel_region = "eu"
    async with running(
        Engine(settings, store, Direct("test", FunctionModel(model)), tools(settings)), wire
    ):
        wire.input.put_nowait([update(2, "Где музей?", 12)])
        sent = await wire.sent.get()
        assert sent.message_thread_id == 12 and "Hauptplatz 7" in sent.text
        assert sent.entities and sent.entities[0].url == B
    assert len(requests) == 2
    result = requests[1][-1].parts[0]
    assert isinstance(result, ToolReturnPart) and isinstance(result.content, str)
    hit = json.loads(result.content)["items"][0]
    assert hit["url"] == B and hit["format"] == "excerpts" and "Hauptplatz 7" in hit["excerpt"]
    assert provider.hosts == ["eu.parallel.ai"]
    assert provider.bodies == [
        {**ASK, "mode": "fast", "max_chars_total": 12000, "advanced_settings": {"max_results": 10}}
    ]
    assert (await store.rows("SELECT amount FROM costs"))[0][0] == 10000
    assert (await store.rows("SELECT answer FROM inbox WHERE id=1"))[0][0] == answer
    assert (await store.rows("SELECT name FROM web JOIN calls USING(turn,ordinal)"))[0][
        0
    ] == "search"


async def test_extract_cache_match_and_session(
    settings: Settings, store: Database, provider: Provider
) -> None:
    ctx = await context(settings, store)
    first = json.loads(await Extract(urls=[B]).execute(ctx))["items"][0]
    batch = json.loads(await Extract(urls=[A, B, C, B, D]).execute(ctx))
    entries = batch["items"]
    assert [r["url"] for r in entries] == [A, B, C, B, D]
    assert entries[0]["error"] == "fetch_failed" and entries[0]["status"] == 404
    assert entries[1]["cached"] and entries[3]["duplicate"]
    assert batch["found"] == 2
    assert entries[1]["source"] == first["source"] == entries[3]["source"]
    assert entries[2]["final_url"] == C + "/target" and "Нет результата" in entries[4]["error"]
    assert provider.bodies[1]["urls"] == [A, C, D]
    assert [r[0] for r in await store.rows("SELECT amount FROM costs ORDER BY id")] == [1000, 3000]
    read = OpenSource(source=first["source"], offset=15000)
    excerpt = json.loads(await read.execute(ctx))
    assert "с 15:00" in excerpt["text"] and excerpt["sha256"] == first["sha256"]
    other = await context(settings, store, "other")
    with pytest.raises(ToolFailure):
        await read.execute(other)
    await Extract(urls=[B], fresh=True).execute(ctx)
    assert provider.bodies[-1]["advanced_settings"]["fetch_policy"] == {
        "max_age_seconds": 600,
        "disable_cache_fallback": True,
    }
    assert provider.bodies[-1]["mode"] == "fast"
    await store.execute("UPDATE web SET started=started-1000")
    await Extract(urls=[B, C]).execute(ctx)
    assert provider.bodies[-1]["urls"] == [B, C]


async def test_program_resume_and_cache(settings: Settings, provider: Provider) -> None:
    settings.prepare()
    async with Database(settings.database, create=True) as db:
        ctx = await context(settings, db)
        script = ResearchPython(
            code="""import asyncio
de,en=await asyncio.gather(search('Zeiten',['Museum Wien']),search('Times',['Vienna museum']))
urls=list(dict.fromkeys([p['url'] for p in de['items']+en['items']]))
save('urls',urls)
print(len(urls))
urls"""
        )
        result = json.loads(await script.execute(ctx))
        assert result["stdout"].strip() == "1" and B in result["result"]
        assert provider.peak == 2
        await Search(objective="Zeiten", search_queries=["Museum Wien"]).execute(ctx)
        assert len(provider.bodies) == 2
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.run(lambda c: claim(c, ctx.job))
        ctx = Context(settings, db, ctx.job, ctx.message)
        result = json.loads(
            await ResearchPython(
                code="""pages=await extract(load('urls'))
p=pages['items'][0]
s=await read_source(p['source'],15000)
[p['url'],p['source'],s['text']]"""
            ).execute(ctx)
        )
        assert "с 15:00" in result["result"] and B in result["result"]
        assert len(provider.bodies) == 3
        assert len(await db.rows("SELECT id FROM web")) == 4
        with pytest.raises(ToolFailure):
            await ResearchPython(code="de").execute(ctx)
        other = await context(settings, db, "second")
        with pytest.raises(ToolFailure):
            await ResearchPython(code="load('urls')").execute(other)
        assert "Нет доступа" in await ResearchPython(code="await read_source(1)").execute(other)


async def test_program_limits_and_cancel(
    settings: Settings, store: Database, provider: Provider
) -> None:
    ctx = await context(settings, store)
    for code in (
        "import socket",
        "import os;os.getenv('PARALLEL_API_KEY')",
        "open('/etc/hosts').read()",
        "[0]*9000000",
    ):
        with pytest.raises(ToolFailure):
            await ResearchPython(code=code).execute(ctx)
    assert json.loads(await ResearchPython(code="print('a'*90000)").execute(ctx))["truncated"]
    assert not json.loads(await ResearchPython(code="pass").execute(ctx))["stdout"]
    provider.wait = True
    code = "import asyncio\nawait asyncio.gather(*[search('Test',[str(i)]) for i in range(10)])"
    task = asyncio.create_task(ResearchPython(code=code).execute(ctx))
    async with asyncio.timeout(6):
        await provider.ready.wait()
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert provider.pending == 0 and 1 <= provider.peak <= 4
    assert not await store.rows("SELECT 1 FROM costs WHERE state='reserved'")
    assert not await store.rows("SELECT 1 FROM web WHERE state='started'")


async def test_read_budget_and_no_implicit_retry(
    settings: Settings, store: Database, provider: Provider
) -> None:
    settings.background_model = "openai:night"
    ctx = await context(settings, store, background=True)
    with pytest.raises(ToolFailure):
        await Search(**ASK).execute(ctx)
    settings.background_budget_usd = Decimal("0.011")
    provider.status = 504
    result = await ResearchPython(code="await search('Ort',['Museum'])").execute(ctx)
    assert "504" in result and "sensitive" not in result
    assert (await store.rows("SELECT state FROM costs"))[0][0] == "unknown"
    with pytest.raises(ToolFailure):
        await Search(**ASK).execute(ctx)
    assert len(provider.bodies) == 1
    settings.background_budget_usd = Decimal(2)
    with pytest.raises(ToolFailure):
        await Search(objective="Ort", search_queries=["Museum"]).execute(ctx)
    settings.parallel_region = "eu"
    with pytest.raises(ToolFailure):
        await Search(**ASK, mode="advanced").execute(ctx)
    assert len(provider.bodies) == 1
    settings.live_budget_usd = Decimal("0.01")
    with pytest.raises(Unavailable):
        await probe_parallel(settings, store)
    settings.live_tests = "parallel"
    provider.status = 200
    assert "1" in await probe_parallel(settings, store)
    with pytest.raises(Unavailable):
        await probe_parallel(settings, store)


@pytest.mark.parametrize(
    "value",
    [
        "http://127.0.0.1/x",
        "https://[::1]/",
        "telnet://example.org",
        "file:///tmp/no",
        "https://user:pw@example.org",
        "http://169.254.169.254",
        "http://10.1.1.1",
        "http://2130706433",
        "https://test.local/",
        "https://ha.example.org?token=abc",
    ],
)
def test_public_only(value: str) -> None:
    with pytest.raises(ValueError):
        public_web.public_url(value)
    with pytest.raises(ValidationError):
        Extract(urls=[value])


@pytest.mark.parametrize("outcome", ["success", "private", "large", "loop"])
async def test_direct_page_boundaries(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    ctx = await context(settings, store)

    async def pin(url: httpx2.URL) -> str:
        return "1.1.1.1"

    monkeypatch.setattr(public_web, "destination", pin)
    seen: list[httpx2.Request] = []

    def serve(req: httpx2.Request) -> httpx2.Response:
        seen.append(req)
        assert req.url.host == "1.1.1.1" and req.extensions["sni_hostname"] == "museum.example.org"
        assert req.headers["host"] == "museum.example.org" and "authorization" not in req.headers
        if len(seen) == 1 or outcome == "loop":
            return httpx2.Response(
                302, headers={"location": "http://127.0.0.1/" if outcome == "private" else B}
            )
        html = b"<script>x()</script><p>Open until 15:00</p><a href='/more'>More</a>"
        return httpx2.Response(
            200,
            headers={
                "content-type": "text/html",
                "content-length": str(9000000 if outcome == "large" else len(html)),
            },
            stream=httpx2.ByteStream(html),
        )

    original = httpx2.AsyncClient
    monkeypatch.setattr(
        httpx2,
        "AsyncClient",
        lambda **opts: original(transport=httpx2.MockTransport(serve), **opts),
    )
    if outcome == "success":
        result = json.loads(await ReadPage(url=A).execute(ctx))["items"][0]
        assert result["url"] == A and result["final_url"] == B and "15:00" in result["excerpt"]
        assert (
            "x()" not in result["excerpt"]
            and "https://museum.example.org/more" in result["excerpt"]
        )
    else:
        with pytest.raises(ToolFailure):
            await ReadPage(url=A).execute(ctx)
        assert len(seen) == {"private": 1, "large": 2, "loop": 6}[outcome]


@pytest.mark.parametrize("crash", ["during", "after"])
async def test_resume_paid_step(settings: Settings, provider: Provider, crash: str) -> None:
    from ganesha import sources
    from ganesha.engine import begin
    from ganesha.turns import record

    settings.prepare()
    ask = {**ASK, "fresh": True}
    async with Database(settings.database, create=True) as db:
        ctx = await context(settings, db)
        response = ModelResponse([ToolCallPart("search", ask)], finish_reason="tool_call")
        await db.run(lambda c: record(c, ctx.job, "test", response, {"search": Search}, None))
        assert await db.run(lambda c: begin(c, ctx.job, 1, 0, None))
        step = Context(settings, db, ctx.job, ctx.message, 1, 0)
        query = Search(**ask)
        if crash == "during":
            await db.run(lambda c: sources.begin(c, step, "search", query.body(), True))
        else:
            await query.execute(step)
        await db.execute("UPDATE web SET started=started-1200")

    async with Database(settings.database) as db:
        await db.run(recover)
        outputs = []

        async def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returned = messages[-1].parts[0]
            assert isinstance(returned, ToolReturnPart)
            outputs.append(returned.content)
            return ModelResponse([TextPart("OK")], finish_reason="stop")

        await Engine(settings, db, Direct("test", FunctionModel(answer)), tools(settings)).run(
            ctx.job
        )
        assert len(outputs) == 1 and isinstance(outputs[0], str)
        assert len(await db.rows("SELECT id FROM costs")) == 1
        if crash == "during":
            assert "без подтверждения" in outputs[0] and not provider.bodies
            assert (await db.rows("SELECT state FROM costs"))[0][0] == "unknown"
        else:
            assert json.loads(outputs[0])["items"][0]["cached"]
            assert len(provider.bodies) == 1


async def test_browser_and_visual_reference(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    from pydantic_ai.messages import BinaryContent, UserPromptPart
    from test_media import sample
    from test_memory import remember

    from ganesha import progress, research, sources

    picture = sample(
        "color=orange:s=80x80:d=0.1", "-frames:v", "1", "-c:v", "mjpeg", "-f", "image2pipe"
    )
    visits = []

    async def browser(ctx: Context, body: dict[str, Any]) -> dict[str, Any]:
        visits.append(body)
        return {
            "url": A,
            "final_url": B,
            "title": "Заказ",
            "controls": ["Показать"],
            "full_content": "Вход свободный",
            "screenshot": base64.b64encode(picture).decode(),
        }

    monkeypatch.setattr(research, "browser", browser)
    images = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        images.append(
            [
                obj.data
                for msg in messages
                for part in msg.parts
                if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
                for obj in part.content
                if isinstance(obj, BinaryContent)
            ]
        )
        if len(images) == 1:
            return ModelResponse(
                [ToolCallPart("browse", {"url": A, "visual": True, "clicks": ["Показать"]})],
                finish_reason="tool_call",
            )
        if len(images) == 2:
            text, _ = await store.run(lambda c: progress.line(c, 1))
            assert "1 из 1" in text
            return ModelResponse(
                [ToolCallPart("open_source", {"source": 1, "visual": True})],
                finish_reason="tool_call",
            )
        return ModelResponse([TextPart("Проверено")], finish_reason="stop")

    message = Input(external_id="a", route="a", actor="owner", text="Проверь сайт")
    (job,) = await accept(store, "test", [message])
    await Engine(settings, store, Direct("test", FunctionModel(model)), tools(settings)).run(job)
    assert (await store.rows("SELECT status FROM inbox WHERE id=1"))[0][0] == "done"
    assert images == [[], [picture], [picture]]
    assert visits == [{"url": A, "scroll": 0, "clicks": ["Показать"]}]
    ctx = Context(settings, store, job, message)
    item = OpenSource(source=1)
    assert "Вход свободный" in await item.execute(ctx)
    await remember(ctx, "knowledge/venue", "Приглашение", ["source:1"])
    other = await context(settings, store, "another")
    shared = json.loads(await OpenSource(source=1, visual=True).execute(other))
    assert shared["text"] == "Вход свободный" and shared["visual"] is None
    record, path = await sources.source(ctx, 1)
    filename = path / "objects" / record["version"]["digest"]
    filename.write_bytes(b"changed")
    with pytest.raises(ToolFailure):
        await item.execute(ctx)
    with pytest.raises(ToolFailure):
        await item.execute(other)
    old = path.with_name("1000")
    path.rename(old)
    sources.expire(settings.home, 30)
    assert not old.exists()


async def test_unknown_search_is_not_rebilled_on_next_model_step(
    settings: Settings, store: Database, provider: Provider
) -> None:
    from ganesha.engine import invoke
    from ganesha.turns import record

    ctx = await context(settings, store)
    provider.status = 504

    def save(c: sqlite3.Connection) -> ModelResponse:
        response = ModelResponse([ToolCallPart("search", ASK)], finish_reason="tool_call")
        record(c, ctx.job, "test", response, {"search": Search}, None)
        return response

    for turn in (1, 2):
        response = await store.run(save)
        await invoke(ctx, {"search": Search}, turn, 0, "read", response.tool_calls)
    assert len(provider.bodies) == 1
    assert "без подтверждения" in (await store.rows("SELECT result FROM calls WHERE turn=2"))[0][0]


async def test_duplicate_pages_do_not_inflate_progress(
    settings: Settings, store: Database, provider: Provider
) -> None:
    from ganesha.engine import invoke
    from ganesha.progress import line
    from ganesha.turns import record

    ctx = await context(settings, store)
    response = ModelResponse(
        [ToolCallPart("extract", {"urls": [A, B, C, B]})], finish_reason="tool_call"
    )
    await store.run(lambda c: record(c, ctx.job, "test", response, {"extract": Extract}, None))
    await invoke(ctx, {"extract": Extract}, 1, 0, "read", response.tool_calls)
    text, _ = await store.run(lambda c: line(c, ctx.job))
    assert "2 из 3" in text
    assert provider.bodies[0]["urls"] == [A, B, C]


async def test_uncertain_batches_overlap(
    settings: Settings, store: Database, provider: Provider
) -> None:
    ctx = await context(settings, store)
    await Extract(urls=[B]).execute(ctx)
    provider.status = 504
    with pytest.raises(ToolFailure, match="504"):
        await Extract(urls=[B, C]).execute(ctx)
    provider.status = 200
    output = await ResearchPython(code=f"await extract(['{C}'])").execute(ctx)
    assert "без подтверждения" in output
    with pytest.raises(ToolFailure, match="без подтверждения"):
        await Extract(urls=[D, C]).execute(ctx)
    assert [r["urls"] for r in provider.bodies] == [[B], [C]]
    assert len(await store.rows("SELECT id FROM costs")) == 2


async def test_program_state_committed_with_its_result(
    settings: Settings, provider: Provider
) -> None:
    from ganesha.engine import invoke
    from ganesha.turns import record

    settings.prepare()
    code = f"""pos=load('cursor')
page=await extract([['{B}','{C}'][pos]])
save('cursor',pos+1)
page['items'][0]['url']"""
    async with Database(settings.database, create=True) as db:
        ctx = await context(settings, db)
        await db.execute("INSERT INTO research VALUES(1,'cursor','0')")
        response = ModelResponse(
            [ToolCallPart("research_python", {"code": code})], finish_reason="tool_call"
        )
        implementations: dict[str, type[Tool]] = {"research_python": ResearchPython}
        await db.run(lambda c: record(c, ctx.job, "test", response, implementations, None))
        await db.execute("""CREATE TEMP TRIGGER halt BEFORE UPDATE OF result ON calls
          WHEN NEW.state='done' BEGIN SELECT RAISE(ABORT,'crash');END""")
        with pytest.raises(sqlite3.IntegrityError, match="crash"):
            await invoke(ctx, implementations, 1, 0, "read", response.tool_calls)
        assert (await db.rows("SELECT data FROM research"))[0][0] == "0"

    async with Database(settings.database) as db:
        await db.run(recover)
        assert await db.run(lambda c: claim(c, ctx.job))
        await invoke(
            Context(settings, db, ctx.job, ctx.message),
            implementations,
            1,
            0,
            "read",
            response.tool_calls,
        )
        assert (await db.rows("SELECT data FROM research"))[0][0] == "1"
        assert B in (await db.rows("SELECT result FROM calls"))[0][0]
        assert [r["urls"] for r in provider.bodies] == [[B]]


async def test_program_diagnostics(settings: Settings, store: Database) -> None:
    ctx = await context(settings, store)
    with pytest.raises(ToolFailure, match="IndexError") as error:
        await ResearchPython(code='print("Две записи")\n[1,2][3]').execute(ctx)
    assert "Две записи" in str(error.value)
    with pytest.raises(ToolFailure, match="SyntaxError"):
        await ResearchPython(code="if :").execute(ctx)


@pytest.mark.parametrize("operation", ["search", "extract"])
async def test_partial_warnings_survive_cache(
    settings: Settings,
    store: Database,
    provider: Provider,
    operation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send = provider.dispatch

    async def warn(req: httpx2.Request) -> httpx2.Response:
        results = (await send(req)).json()
        results["warnings"] = ["partial"]
        if operation == "search":
            results["results"].append({"url": A, "excerpts": []})
        return httpx2.Response(200, json=results)

    monkeypatch.setattr(provider, "dispatch", warn)
    ctx = await context(settings, store)
    tool = Search(**ASK) if operation == "search" else Extract(urls=[B])
    first = json.loads(await tool.execute(ctx))
    second = json.loads(await tool.execute(ctx))
    assert first["warnings"] == second["warnings"] == ["partial"]
    assert [p["source"] for p in first["items"]] == [p["source"] for p in second["items"]]
    assert len(provider.bodies) == 1


async def test_program_keeps_host_errors_private(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await context(settings, store)

    async def unsafe(*args: object) -> None:
        raise sqlite3.DatabaseError("private_marker")

    monkeypatch.setattr(store, "rows", unsafe)
    for param in ("1", '{"source": 1}'):
        script = ResearchPython(
            code=f"""try:
    print(await read_source({param}))
except Exception as exc:
    print(str(exc))"""
        )
        result = await script.execute(ctx)
        assert "private_marker" not in result and "SQLite" not in result
        assert "error" in result


async def test_warning_stays_on_original_request(
    settings: Settings, store: Database, provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = provider.dispatch

    async def warn(req: httpx2.Request) -> httpx2.Response:
        results = (await send(req)).json()
        if B in json.loads(req.content)["urls"]:
            results["warnings"] = ["stale B"]
        return httpx2.Response(200, json=results)

    monkeypatch.setattr(provider, "dispatch", warn)
    ctx = await context(settings, store)
    for urls in [[B], [B, C], [C], [B, C]]:
        result = json.loads(await Extract(urls=urls).execute(ctx))
        assert result["warnings"] == (["stale B"] if B in urls else [])
    assert [r["urls"] for r in provider.bodies] == [[B], [C]]

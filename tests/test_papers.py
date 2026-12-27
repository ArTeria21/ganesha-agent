"""Оба пути исследования на одинаковых синтетических ответах, без внешнего доступа."""

import asyncio
import json
from decimal import Decimal
from typing import Any, Literal

import httpx2
import pytest
from pydantic import SecretStr, ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_research import ASK, context

from ganesha import background, papers, parallel, tracing
from ganesha.compact import EnableTools
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.inbox import Input, accept
from ganesha.research import ResearchPython, Search, SearchPapers, tools
from ganesha.routing import model_menu
from ganesha.sources import OpenSource
from ganesha.tools import Context, ToolFailure
from ganesha.work import claim, recover


def feed(*numbers: str) -> bytes:
    entries = "".join(
        f"""<entry>
        <id>http://arxiv.org/abs/{number}</id>
        <title>Тестовая
          работа</title><author><name>Test Author</name></author>
        <published>2025-01-02T00:00:00Z</published><updated>2025-03-01T10:00:00Z</updated>
        <arxiv:doi>10.1234/Example</arxiv:doi>
        <summary>Аннотация {"x" * 2000} конец</summary>
        <link href="http://127.0.0.1/"/>
        </entry>"""
        for number in numbers
    )
    return f'<feed xmlns="{papers.ATOM[1:-1]}" xmlns:arxiv="{papers.ARXIV[1:-1]}">{entries}</feed>'.encode()


def work(doi: str = "10.1234/Example") -> dict[str, Any]:
    return {
        "title": ["Статья"],
        "author": [{"given": "S.", "family": "Example"}, {"name": "Test Lab"}],
        "published": {"date-parts": [[2026, 2]]},
        "DOI": doi,
        "URL": "http://127.0.0.1/x",
        "container-title": ["Test Journal"],
    }


class Catalog:
    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.reply = feed("2501.12345v2", "2501.12345v2", "2501.12345v1", "invalid")
        self.status = 200

    async def dispatch(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        assert request.method == "GET" and request.url.scheme == "https"
        assert not {"authorization", "cookie", "x-api-key"} & request.headers.keys()
        assert "mailto" not in request.url.params and "@" not in request.headers["user-agent"]
        return httpx2.Response(self.status, content=self.reply)


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> Catalog:
    host = Catalog()
    monkeypatch.setattr(
        papers,
        "transport",
        lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(host.dispatch)),
    )
    # Без ожидания в тестах. Рабочие интервалы проверяются отдельно.
    monkeypatch.setattr(papers, "INTERVAL", {"arxiv": 0, "crossref": 0})
    return host


@pytest.mark.parametrize("nano", [False, True])
async def test_no_parallel_key_on_model_and_program_paths(
    settings: Settings, store: Database, catalog: Catalog, nano: bool
) -> None:
    assert not settings.parallel_api_key
    answer: list[dict[str, Any]] = []
    enable = nano
    if nano:
        await store.run(lambda c: model_menu(c, settings, "context nano"))

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal enable
        names = {t.name for t in info.function_tools}
        if enable:
            assert "search_papers" not in names and "search_papers" in repr(messages)
            enable = False
            return ModelResponse(
                [ToolCallPart("enable_tools", {"names": ["search_papers", "research_python"]})],
                finish_reason="tool_call",
            )
        assert {"search_papers", "research_python"} <= names
        assert not {"search", "extract"} & names
        if not answer:
            answer.append({})
            return ModelResponse(
                [ToolCallPart("search_papers", {"query": "ti:example"})], finish_reason="tool_call"
            )
        result = messages[-1].parts[0]
        assert isinstance(result, ToolReturnPart) and isinstance(result.content, str)
        response = json.loads(result.content)
        answer.append(response)
        if len(answer) == 2:
            code = """rows = await search_papers('ti:example')
item = rows['items'][0]
source = await read_source(item['source'])
[item['cached'],item['source'],source['format'],source['text'][-5:]]"""
            return ModelResponse(
                [ToolCallPart("research_python", {"code": code})], finish_reason="tool_call"
            )
        return ModelResponse([TextPart("Проверено")], finish_reason="stop")

    (job,) = await accept(
        store, "test", [Input(route="local", actor="owner", text="Найди работу", external_id="1")]
    )
    await Engine(
        settings, store, Direct("test", FunctionModel(model)), (*tools(settings), EnableTools)
    ).run(job)
    first, second = answer[1:]
    assert first["found"] == 2 and first["warnings"] and first["provider"] == "arxiv"
    assert first["operation"] == "papers"
    hit, previous = first["items"]
    assert hit["url"] == "https://arxiv.org/abs/2501.12345v2"
    assert previous["arxiv_id"] == "2501.12345v1"
    assert hit["publish_date"] < hit["updated_at"] and hit["doi"] == "10.1234/Example"
    assert hit["format"] == "abstract" and hit["title"] == "Тестовая работа"
    assert hit["read_at"] and hit["sha256"] and hit["preview_only"]
    assert len(hit["excerpt"]) == 450
    assert json.loads(second["result"]) == [True, hit["source"], "abstract", "конец"]
    (request,) = catalog.requests
    assert request.url.host == "export.arxiv.org" and request.url.path == "/api/query"
    assert request.url.params["search_query"] == "ti:example"
    assert not await store.rows("SELECT * FROM costs WHERE model LIKE 'parallel:%'")
    preview = await store.run(lambda c: forget(c, store.path, "source:1", None))
    await store.run(lambda c: forget(c, store.path, "source:1", preview.split()[-1]))
    after = await context(settings, store, "after")
    with pytest.raises(ToolFailure):
        await OpenSource(source=1).execute(after)
    assert not await store.rows("SELECT 1 FROM sources WHERE data LIKE '%Аннотация%'")


async def test_background_with_no_paid_route(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    allowed = background.tools(tools(settings))
    names = {"search_papers", "research_python"}
    assert names.issubset(allowed) and not {"search", "extract"}.intersection(allowed)
    assert SearchPapers.name in tracing.RETRIEVERS
    ctx = await context(settings, store, background=True)
    response = await allowed["search_papers"].model_validate({"query": "test"}).execute(ctx)
    assert json.loads(response)["found"] == 2 and len(catalog.requests) == 1
    assert not await store.rows("SELECT * FROM costs")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "Test: pre-training of models",
            "all:Test AND all:pre AND all:training AND all:models",
        ),
        ("Code-19 ('long') trials", "all:Code AND all:19 AND all:long AND all:trials"),
        ('"case-control study" results', 'all:"case-control study" AND all:results'),
        ('"sample study"', 'all:"sample study"'),
        (
            '"graph neural networks" AND "drug discovery"',
            'all:"graph neural networks" AND all:"drug discovery"',
        ),
        ("transformer OR mamba", "all:transformer OR all:mamba"),
        ("lab OR test-data OR site", "all:lab OR (all:test AND all:data) OR all:site"),
        ("lab AND data OR site", "(all:lab AND all:data) OR all:site"),
        ("site OR lab data", "all:site OR (all:lab AND all:data)"),
        (
            '"red OR blue" lab OR site-"open data"',
            '(all:"red OR blue" AND all:lab) OR (all:site AND all:"open data")',
        ),
        ("lab OR site ANDNOT test data", "all:lab OR all:site ANDNOT all:test AND all:data"),
        ("all:lab AND all:data OR all:site", "all:lab AND all:data OR all:site"),
        ("diffusion ANDNOT image", "all:diffusion ANDNOT all:image"),
        ("OR open data ANDNOT", "all:open AND all:data"),
        ("The effect of a sample on the result", "all:effect AND all:sample AND all:result"),
        ("to be OR the best", "all:be OR all:best"),
        ("in the", 'all:"in the"'),
        ('"in the" AND "OR"', 'all:"in the" AND all:"OR"'),
        ('"quoted (OR)" AND topic', 'all:"quoted (OR)" AND all:topic'),
        ("(all:x OR all:y) AND all:z", "(all:x OR all:y) AND all:z"),
        ("vitamin A", "all:vitamin AND all:A"),
        (
            'ti:"sample study" AND (au:test OR cat:cs.IR)',
            'ti:"sample study" AND (au:test OR cat:cs.IR)',
        ),
        ("id:2501.12345", "id:2501.12345"),
    ],
)
async def test_arxiv_search_expression(catalog: Catalog, query: str, expected: str) -> None:
    await papers.request(SearchPapers(query=query).body())
    assert catalog.requests[0].url.params["search_query"] == expected


async def test_arxiv_or_groups_on_both_paths(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    ctx = await context(settings, store)
    query = "code-19 OR demo-set-2"
    expected = "(all:code AND all:19) OR (all:demo AND all:set AND all:2)"
    first = json.loads(await SearchPapers(query=query).execute(ctx))
    result = await ResearchPython(
        code=f"""cached = await search_papers({query!r})
fresh = await search_papers({query!r}, fresh=True)
[cached['items'][0]['source'], cached['items'][0]['cached'], fresh['found']]"""
    ).execute(ctx)
    assert json.loads(json.loads(result)["result"]) == [first["items"][0]["source"], True, 2]
    assert [r.url.params["search_query"] for r in catalog.requests] == [expected, expected]
    rows = await store.rows("SELECT operation,state,found,sent_keys FROM web ORDER BY id")
    assert [tuple(row[:3]) for row in rows] == [("papers", "done", 2)] * 3
    assert [len(json.loads(row[3])) for row in rows] == [1, 0, 1]
    assert not await store.rows("SELECT * FROM costs")


async def test_arxiv_requires_fields_for_groups(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    ctx = await context(settings, store)
    hint = "Для групп в скобках укажите поля"
    for query in ("(diffusion OR flow) AND policy", "(diffusion OR flow AND policy"):
        with pytest.raises(ToolFailure, match=hint):
            await SearchPapers(query=query).execute(ctx)
    nested = await ResearchPython(
        code="""await search_papers('("sample study" OR sample) AND results')"""
    ).execute(ctx)
    assert hint in json.loads(json.loads(nested)["result"])["error"]
    assert not catalog.requests


async def test_arxiv_bad_query_hint(settings: Settings, store: Database, catalog: Catalog) -> None:
    ctx = await context(settings, store)
    hint = "Проверьте поисковое выражение или ID"
    catalog.status = 400
    catalog.reply = b"private_marker"
    with pytest.raises(ToolFailure, match=hint):
        await SearchPapers(query="ti:").execute(ctx)
    assert (await store.rows("SELECT state FROM web"))[0][0] == "rejected"
    nested = await ResearchPython(code="await search_papers('ti:')").execute(ctx)
    assert hint in nested and "private_marker" not in nested
    with pytest.raises(ToolFailure, match="HTTP 400"):
        await SearchPapers(query="test", provider="crossref").execute(ctx)
    catalog.status = 200
    catalog.reply = feed("invalid").replace(b"/abs/invalid", b"/api/errors#invalid")
    with pytest.raises(ToolFailure, match=hint):
        await SearchPapers(query="ti:").execute(ctx)
    with pytest.raises(ToolFailure, match=hint):
        await SearchPapers(query=":() -").execute(ctx)
    assert len(catalog.requests) == 4


async def test_crossref_retraction_notice(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    ctx = await context(settings, store)
    notices = [{"DOI": f"10.1234/erratum{i}", "type": "correction"} for i in range(5)]
    notices.append({"DOI": "10.1234/change", "type": "retraction"})
    message = {**work(), "updated-by": notices}
    catalog.reply = json.dumps({"status": "ok", "message": message}).encode()
    result = json.loads(
        await SearchPapers(query="10.1234/example", provider="crossref").execute(ctx)
    )
    (warning,) = result["warnings"]
    assert "отзыв" in warning and "10.1234/Example" in warning
    nested = await ResearchPython(
        code="await search_papers('10.1234/example',provider='crossref')"
    ).execute(ctx)
    assert json.loads(json.loads(nested)["result"])["warnings"] == [warning]
    assert len(catalog.requests) == 1


async def test_crossref_bibliography_doi_and_updates(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    settings.parallel_api_key = SecretStr("never-send")
    ctx = await context(settings, store)

    def respond(message: object) -> None:
        catalog.reply = json.dumps({"status": "ok", "message": message}).encode()

    respond({"items": [work(), work("10.1234/example"), {"DOI": "not-a-doi"}]})
    query = SearchPapers(provider="crossref", query="Title & metadata")
    answer = json.loads(await query.execute(ctx))
    (hit,) = answer["items"]
    assert answer["provider"] == "crossref" and answer["found"] == 1 and answer["warnings"]
    assert hit["url"] == "https://doi.org/10.1234/Example"
    assert hit["publish_date"] == "2026-02" and hit["authors"] == ["S. Example", "Test Lab"]
    source = json.loads(await OpenSource(source=hit["source"]).execute(ctx))
    assert source["format"] == "metadata" and source["sha256"] == hit["sha256"]
    assert "Test Journal" in source["text"] and "127.0.0.1" not in source["text"]
    assert catalog.requests[0].url.params["query.bibliographic"] == query.query

    respond(work())
    result = await ResearchPython(
        code="await search_papers('10.1234/example',provider='crossref')"
    ).execute(ctx)
    assert "10.1234/Example" in result
    assert str(catalog.requests[-1].url) == "https://api.crossref.org/works/10.1234/example"
    respond(
        {
            "items": [
                {
                    **work("10.1234/change"),
                    "update-to": [{"DOI": "10.1234/example", "type": "retraction"}],
                }
            ]
        }
    )
    correction = SearchPapers(query="10.1234/example", provider="crossref", updates=True)
    updates = json.loads(await correction.execute(ctx))
    assert updates["items"][0]["update-to"] == [{"doi": "10.1234/example", "type": "retraction"}]
    assert "отзыв" in updates["warnings"][0] and "10.1234/example" in updates["warnings"][0]
    assert catalog.requests[-1].url.params["filter"] == "updates:10.1234/example"
    assert len(catalog.requests) == 3 and not await store.rows("SELECT * FROM costs")


async def test_withdrawal_notice_survives_program_cache(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    ctx = await context(settings, store)
    catalog.reply = feed("2501.12345v2").replace(
        b"</entry>", b"<arxiv:comment>Withdrawn by the authors</arxiv:comment></entry>"
    )
    result = json.loads(await SearchPapers(query="test").execute(ctx))
    assert "2501.12345v2" in result["warnings"][0] and "отзыв" in result["warnings"][0]
    assert result["items"][0]["comment"] == "Withdrawn by the authors"
    nested = json.loads(await ResearchPython(code="await search_papers('test')").execute(ctx))
    assert json.loads(nested["result"])["warnings"] == result["warnings"]
    assert len(catalog.requests) == 1


async def test_exact_lookup_does_not_substitute_another_revision_or_work(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    ctx = await context(settings, store)
    catalog.reply = feed("2501.12345v2")
    with pytest.raises(ToolFailure):
        await SearchPapers(query="2501.12345v1").execute(ctx)
    catalog.reply = json.dumps({"status": "ok", "message": work()}).encode()
    with pytest.raises(ToolFailure):
        await SearchPapers(query="10.1234/other", provider="crossref").execute(ctx)
    assert not await store.rows("SELECT * FROM sources")


async def test_local_cache_scope_freshness_and_restart(
    settings: Settings, catalog: Catalog
) -> None:
    query = SearchPapers(query="arXiv:2501.12345v2")
    catalog.reply = feed("2501.12345v2")
    async with Database(settings.database, create=True) as db:
        ctx = await context(settings, db)
        first, again = await asyncio.gather(query.execute(ctx), query.execute(ctx))
        assert len(catalog.requests) == 1
        assert catalog.requests[0].url.params["id_list"] == "2501.12345v2"
        assert json.loads(first)["items"][0]["source"] == json.loads(again)["items"][0]["source"]
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.run(lambda c: claim(c, ctx.job))
        ctx = Context(settings, db, ctx.job, ctx.message)
        assert json.loads(await query.execute(ctx))["items"][0]["cached"]
        assert len(catalog.requests) == 1
        await db.execute("UPDATE web SET started=started-601 WHERE id=1")
        await query.execute(ctx)
        assert len(catalog.requests) == 2  # кэш не продлевается при попадании
        await SearchPapers(query=query.query, fresh=True).execute(ctx)
        await SearchPapers(query=query.query, max_results=1).execute(ctx)
        other = await context(settings, db, "other")
        with pytest.raises(ToolFailure):
            await OpenSource(source=1).execute(other)
        await query.execute(other)
        assert len(catalog.requests) == 5


@pytest.mark.parametrize(
    "bad",
    [
        {"query": " "},
        {"query": "x", "provider": "https://example.org"},
        {"query": "x", "max_results": 11},
        {"query": "x", "max_results": 0},
        {"query": "x", "updates": True},
        {"query": "x", "provider": "crossref", "updates": True},
    ],
)
def test_query_validation(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SearchPapers(**bad)


async def test_empty_failed_and_oversized_are_distinct(
    settings: Settings, store: Database, catalog: Catalog
) -> None:
    ctx = await context(settings, store)
    tool = SearchPapers(query="test", fresh=True)
    catalog.reply = feed()
    assert json.loads(await tool.execute(ctx))["found"] == 0
    assert catalog.requests[0].url.params["search_query"] == "all:test"
    for data in (b"<invalid/>", b"<!DOCTYPE a>" + feed(), feed("bad"), b"x" * 2_000_001):
        catalog.reply = data
        with pytest.raises(ToolFailure):
            await tool.execute(ctx)
    catalog.status = 429
    catalog.reply = b"private_marker"
    out = await ResearchPython(code="await search_papers('test')").execute(ctx)
    assert "429" in out and "private_marker" not in out
    assert len(catalog.requests) == 6 and not await store.rows("SELECT * FROM costs")


async def test_arxiv_one_queue_for_background_chat_and_program(
    settings: Settings, store: Database, catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = await context(settings, store)
    wake = await context(settings, store, "other", background=True)
    starts: list[float] = []
    send = catalog.dispatch

    async def timed(request: httpx2.Request) -> httpx2.Response:
        starts.append(asyncio.get_running_loop().time())
        await asyncio.sleep(0.01)
        return await send(request)

    monkeypatch.setattr(catalog, "dispatch", timed)
    monkeypatch.setitem(papers.INTERVAL, "arxiv", 0.05)
    await asyncio.gather(
        SearchPapers(query="one").execute(chat),
        SearchPapers(query="two").execute(wake),
        ResearchPython(code="await search_papers('three')").execute(chat),
    )
    a, b, c = starts
    assert min(b - a, c - b) >= 0.05
    assert len(catalog.requests) == 3


async def test_paper_cancellation_and_pacing(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = await context(settings, store)
    entered = asyncio.Event()
    calls = 0

    async def block(body: dict[str, Any]) -> None:
        nonlocal calls
        calls += 1
        entered.set()
        await asyncio.Future[None]()

    monkeypatch.setattr(papers, "request", block)
    tool = SearchPapers(query="cancel")
    first = asyncio.create_task(tool.execute(ctx))
    async with asyncio.timeout(3):
        await entered.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert store.paper_next["arxiv"] > asyncio.get_running_loop().time() + 2
        second = asyncio.create_task(tool.execute(ctx))
        await asyncio.sleep(0.05)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
    assert calls == 1 and not store.paper_locks["arxiv"].locked()
    assert papers.INTERVAL == {"crossref": 1, "arxiv": 3}
    assert not await store.rows("SELECT id FROM web WHERE state='started'")


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("fast", [1000, 2000, 11000]),
        ("basic", [5000, 6000, 15000]),
        ("advanced", [5000, 6000, 15000]),
    ],
)
def test_search_rates(
    settings: Settings, mode: Literal["fast", "basic", "advanced"], expected: list[int]
) -> None:
    key = "search:" + mode
    settings.parallel_rates = {key: Decimal("0.001" if mode == "fast" else "0.005")}
    bodies = [Search(**ASK, mode=mode, max_results=n).body() for n in (10, 11, 20)]
    assert [parallel.ceiling(settings, "search", b) for b in bodies] == expected
    settings.parallel_rates["search:extra"] = Decimal("0.002")
    assert parallel.ceiling(settings, "search", bodies[2]) == expected[2] + 10000
    settings.parallel_rates.pop(key)
    assert parallel.ceiling(settings, "search", bodies[2]) is None


async def test_reserve_then_estimate_before_dedup_and_reuse(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.parallel_api_key = SecretStr("synthetic")
    settings.parallel_rates = {"search:fast": Decimal("0.001")}
    settings.background_model = "openai:night"
    settings.background_budget_usd = Decimal("0.010999")
    ctx = await context(settings, store, background=True)
    requests: list[httpx2.Request] = []

    async def dispatch(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        reservation = (await store.rows("SELECT ceiling FROM costs WHERE state='reserved'"))[0][0]
        assert reservation == 11000
        rows = [{"url": f"https://example.org/{i}", "excerpts": ["x" * 500]} for i in range(12)]
        return httpx2.Response(200, json={"results": [*rows, rows[0]]})

    monkeypatch.setattr(
        parallel, "transport", lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(dispatch))
    )
    query = Search(**ASK, max_results=20, preview_chars=100)
    with pytest.raises(ToolFailure, match="лимита"):
        await query.execute(ctx)
    assert not requests
    settings.background_budget_usd = Decimal("0.011")
    first = json.loads(await query.execute(ctx))
    assert first["found"] == len(first["items"]) == 12
    assert len({i["url"] for i in first["items"]}) == 12
    assert "preview_chars" not in json.loads(requests[0].content)
    assert all(len(i["excerpt"]) == 100 and i["preview_only"] for i in first["items"])
    (row,) = await store.rows("SELECT state,ceiling,amount FROM costs")
    assert tuple(row) == ("estimated", 11000, 4000)
    cached = await ResearchPython(
        code=f"await search({ASK['objective']!r},{ASK['search_queries']!r},max_results=20)"
    ).execute(ctx)
    restored = json.loads(json.loads(cached)["result"])["items"]
    hit = restored[0]
    assert hit["cached"] and hit["source"] == first["items"][0]["source"] and len(requests) == 1
    assert [i["url"] for i in restored] == [i["url"] for i in first["items"]]
    assert sum(len(i["excerpt"]) for i in restored) == 6000
    assert len(json.loads(await OpenSource(source=hit["source"]).execute(ctx))["text"]) == 500
    assert len(await store.rows("SELECT * FROM costs")) == 1


async def test_unknown_search_keeps_full_reservation_after_restart(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.parallel_api_key = SecretStr("synthetic")
    settings.parallel_rates = {"search:fast": Decimal("0.001")}
    attempts: list[str] = []

    async def timeout(request: httpx2.Request) -> httpx2.Response:
        attempts.append(request.url.host)
        return httpx2.Response(504)

    monkeypatch.setattr(
        parallel, "transport", lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(timeout))
    )
    async with Database(settings.database, create=True) as db:
        ctx = await context(settings, db)
        with pytest.raises(ToolFailure, match="504"):
            await Search(**ASK, max_results=20).execute(ctx)
    async with Database(settings.database) as db:
        await db.run(recover)
        await db.run(lambda c: claim(c, ctx.job))
        ctx = Context(settings, db, ctx.job, ctx.message)
        retry = await ResearchPython(
            code=f"await search({ASK['objective']!r},{ASK['search_queries']!r},max_results=20,preview_chars=150)"
        ).execute(ctx)
        assert "без подтверждения" in retry and len(attempts) == 1
        (row,) = await db.rows("SELECT state,ceiling,amount FROM costs")
        assert tuple(row) == ("unknown", 11000, None)

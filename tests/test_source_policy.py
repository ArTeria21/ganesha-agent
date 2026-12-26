import json

import pytest
import test_papers
import test_research
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from test_engine import Script, enqueue, final
from test_research import ASK, Provider, context

from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.research import ResearchPython, Search
from ganesha.work import claim, recover

catalog = test_papers.catalog
provider = test_research.provider


@pytest.mark.parametrize("field", ["include_domains", "exclude_domains", "after_date"])
@pytest.mark.parametrize("nested", [False, True])
async def test_bad_filter_stops_before_reservation(
    settings: Settings, store: Database, provider: Provider, field: str, nested: bool
) -> None:
    provider.status = 422
    domains = [f"site{i}.example.org" for i in range(6)]
    domains.insert(3, "invalidword")
    value = "2026-02-29" if field == "after_date" else domains
    if nested:
        code = f"await search('Музей', ['адрес'], {field}={value!r})"
        call = ToolCallPart("research_python", {"code": code})
    else:
        call = ToolCallPart("search", {**ASK, field: value})
    script = Script(ModelResponse([call], finish_reason="tool_call"), final())
    await Engine(settings, store, script.direct, (Search, ResearchPython)).run(await enqueue(store))
    assert not provider.bodies
    assert not await store.rows("SELECT 1 FROM web")
    assert not await store.rows("SELECT 1 FROM costs WHERE model LIKE 'parallel:%'")
    reply = script.requests[-1][-1].parts[0]
    assert isinstance(reply, ToolReturnPart) and field in str(reply.content)
    assert "invalidword" not in str(reply.content)
    schema = Search.definition().parameters_json_schema
    expected = "YYYY-MM-DD" if field == "after_date" else "*.example.org"
    if field == "after_date":
        assert expected in schema["properties"][field]["description"]
    else:
        assert field in schema["description"] and expected in schema["description"]
    if nested:
        assert expected in str(reply.content)


@pytest.mark.parametrize("field", ["include_domains", "exclude_domains"])
@pytest.mark.parametrize(
    "bad",
    [
        "",
        "invalidword/file.pdf",
        "https://example.org",
        "example.org:443",
        "user@example.org",
        "example.org/page?x=1",
        "example.org/#a",
        "*.org",
        "www.*.example.org",
        "a..example.org",
        "bad name.org",
        "bad-.example.org",
        ".",
        "*..org",
        "example.org/path\\name",
        ".org/docs",
    ],
)
def test_invalid_filter(field: str, bad: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Search.model_validate({**ASK, field: [bad]})


@pytest.mark.parametrize("bad", ["2026-02-30", "2026-13-01", "1900-02-29", "20260228", ""])
def test_invalid_date(bad: str) -> None:
    with pytest.raises(ValidationError, match="after_date"):
        Search(**ASK, after_date=bad)


def test_optional_date() -> None:
    assert "source_policy" not in Search(**ASK, after_date=None).body()["advanced_settings"]
    assert Search(**ASK, after_date="2999-12-31").after_date == "2999-12-31"


@pytest.mark.parametrize("nested", [False, True])
async def test_policy_reaches_parallel_unchanged(
    settings: Settings, store: Database, provider: Provider, nested: bool
) -> None:
    policy = {
        "after_date": "2024-02-29",
        "include_domains": [
            "example.org",
            "docs.example.org/API/*/v2",
            ".co.uk",
            ".edu",
            "пример.рф",
        ],
        "exclude_domains": ["*.example.org", "example.org/archive/*", "example.net/a%20b/"],
    }
    ctx = await context(settings, store)
    if nested:
        await ResearchPython(code=f"await search('Музей', ['адрес'], **{policy!r})").execute(ctx)
    else:
        await Search.model_validate({**ASK, **policy}).execute(ctx)
    (body,) = provider.bodies
    assert body["advanced_settings"]["source_policy"] == policy


@pytest.mark.parametrize("bad_index", [0, 1])
@pytest.mark.parametrize(
    ("invalid", "field", "hint"),
    [
        ("search('x', ['x'], include_domains=['privateword'])", "include_domains", ".org"),
        ("search('x', ['x'], exclude_domains=['privateword'])", "exclude_domains", ".org"),
        ("search('x', ['x'], after_date='2100-02-29')", "after_date", "YYYY-MM-DD"),
        ("search_papers('x', provider='privateword')", "provider", "crossref"),
        ("search_papers('privateword', updates=True)", "updates", "DOI"),
        ("extract(['https://user:privateword@example.org'])", "urls", "https://"),
    ],
)
async def test_invalid_branch_keeps_paid_result(
    settings: Settings,
    store: Database,
    provider: Provider,
    catalog: test_papers.Catalog,
    invalid: str,
    field: str,
    hint: str,
    bad_index: int,
) -> None:
    ctx = await context(settings, store)
    calls = ["search('Музей', ['адрес'], preview_chars=100)"]
    calls.insert(bad_index, invalid)
    program = ResearchPython(code=f"import asyncio\nawait asyncio.gather({', '.join(calls)})")
    response = json.loads(await program.execute(ctx))
    assert response["requests"] == 1
    results = json.loads(response["result"])
    bad, good = results[bad_index], results[1 - bad_index]
    assert bad["items"] == [] and bad["found"] == 0
    assert field in bad["error"] and hint in bad["error"]
    assert "privateword" not in bad["error"] and "2100-02-29" not in bad["error"]
    assert good["found"] == 1 and good["items"][0]["url"] == test_research.B
    assert not good["items"][0]["cached"]

    await store.run(recover)
    (visit,) = await store.rows("SELECT state,charge,usage FROM web")
    assert visit["state"] == "done" and json.loads(visit["usage"])["search_id"] == "one"
    await store.run(lambda db: claim(db, ctx.job))
    again = json.loads(await program.execute(ctx))
    hit = json.loads(again["result"])[1 - bad_index]["items"][0]
    assert hit["cached"] and hit["source"] == good["items"][0]["source"]
    assert len(provider.bodies) == 1 and not catalog.requests
    (charge,) = await store.rows("SELECT id,state,amount FROM costs")
    assert tuple(charge) == (visit["charge"], "estimated", 10000)


async def test_unknown_option_is_not_echoed(
    settings: Settings, store: Database, provider: Provider
) -> None:
    ctx = await context(settings, store)
    code = "await search('x', ['x'], private_key='private_value')"
    result = json.loads(await ResearchPython(code=code).execute(ctx))
    assert result["requests"] == 0 and not provider.bodies
    error = json.loads(result["result"])["error"]
    assert error and "private_key" not in error and "private_value" not in error

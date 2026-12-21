from functools import partial
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr

from ganesha.catalog import Entry, api_models, codex_models, publish, refresh
from ganesha.config import Settings
from ganesha.costs import Unavailable
from ganesha.db import Database
from ganesha.routing import available, catalog_text, model_menu, selected


async def test_catalogs_use_correct_key_and_all_pages(settings: Settings, store: Database) -> None:
    def respond(r: httpx2.Request) -> httpx2.Response:
        host = r.url.host
        params = r.url.params
        key = "example"
        if host == "api.openai.com":
            assert r.headers["authorization"] == "Bearer " + key
            return httpx2.Response(200, json={"data": [{"id": "future"}]})
        if host == "generativelanguage.googleapis.com":
            assert r.headers["x-goog-api-key"] == key
            name = "future2" if params.get("pageToken") else "future1"
            data: dict[str, Any] = {
                "models": [
                    {
                        "name": "models/" + name,
                        "supportedGenerationMethods": ["generateContent"],
                        "inputTokenLimit": 130000,
                    }
                ]
            }
            if name == "future1":
                data["nextPageToken"] = "next"
            return httpx2.Response(200, json=data)
        if host == "api.anthropic.com":
            assert r.headers["x-api-key"] == key
            name = "future2" if params.get("after_id") else "future1"
            return httpx2.Response(
                200, json={"data": [{"id": name}], "has_more": name == "future1", "last_id": name}
            )
        assert host == "openrouter.ai"
        model = {
            "id": "~org/alpha",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0.001"},
            "supported_parameters": ["tools"],
        }
        if r.url.path.endswith("/models/user"):
            assert r.headers["authorization"] == "Bearer " + key
            return httpx2.Response(200, json={"data": [model]})
        assert "authorization" not in r.headers
        if r.url.path.endswith("images/models"):
            return httpx2.Response(200, json={"data": [{**model, "supported_parameters": {}}]})
        if not params:
            return httpx2.Response(
                200, json={"data": [model], "total_count": 2, "links": {"next": "?cursor=q"}}
            )
        return httpx2.Response(
            200, json={"data": [{**model, "id": "org/excluded"}], "total_count": 2}
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http:
        for provider, count in (("google", 2), ("openai", 1), ("openrouter", 3), ("anthropic", 2)):
            entries = await api_models(http, provider, "example")
            assert len(entries) == count
            await store.run(partial(publish, provider=provider, entries=entries))
    settings.openai_api_key = SecretStr("synthetic")
    assert "назначение неизвестно" in await store.run(lambda c: catalog_text(c, "openai:future"))
    assert await store.run(lambda c: available(c, settings, "openai:future")) == (
        "openai",
        "future",
    )
    await store.execute("INSERT INTO probes(model,operation) VALUES ('openai:future','chat')")
    assert "chat · платный API · проба прошла" in await store.run(
        lambda c: catalog_text(c, "openai:future")
    )
    settings.openrouter_api_key = SecretStr("synthetic")
    out = await store.run(lambda c: catalog_text(c, "openrouter"))
    assert out.count("~org/alpha") == 2 and "image" in out and "нет доступа" in out
    with pytest.raises(Unavailable):
        await store.run(lambda c: available(c, settings, "openrouter:org/excluded"))
    assert "платный" in await store.run(lambda c: model_menu(c, settings, "openrouter:~org/alpha"))
    assert "полный ID" in await store.run(lambda c: model_menu(c, settings, "openrouter:absent"))
    assert await store.run(lambda c: selected(c, settings, "chat")) == "openrouter:~org/alpha"


@pytest.mark.parametrize("error", ["partial", "redirect", "empty", "unauthorized", "cycle"])
async def test_failed_refresh_keeps_snapshot(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    settings.openai_api_key = SecretStr("synthetic")
    entries = [Entry(model="old")]
    await store.run(lambda db: publish(db, "openai", entries))
    seen = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.host)
        if error == "unauthorized":
            return httpx2.Response(401)
        if error == "empty":
            return httpx2.Response(200, json={"data": []})
        if error == "partial":
            return httpx2.Response(200, json={"data": [{"id": "new"}], "total_count": 2})
        next_url = "https://other.invalid" if error == "redirect" else str(request.url)
        return httpx2.Response(200, json={"data": [{"id": "new"}], "links": {"next": next_url}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kw: client)
    await refresh(store, settings, "openai")
    assert seen == ["api.openai.com"]
    assert [r["model"] for r in await store.rows("SELECT model FROM models")] == ["old"]
    state = (await store.rows("SELECT * FROM catalogs"))[0]
    assert state["error"] and state["updated"]
    assert bool(state["denied"]) == (error == "unauthorized")
    if state["denied"]:
        with pytest.raises(Unavailable):
            await store.run(lambda c: available(c, settings, "openai:old"))
        await store.run(lambda db: publish(db, "openai", entries))
    assert await store.run(lambda c: available(c, settings, "openai:manual")) == (
        "openai",
        "manual",
    )


async def test_codex_cli_own_profile_paged(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    program = tmp_path / "codex"
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "unrelated"))
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    program.write_text("""#!/usr/bin/env python3
import sys, json, os
assert os.environ["CODEX_HOME"].endswith("codex-cli")
assert "OPENAI_API_KEY" not in os.environ
for line in sys.stdin:
    call=json.loads(line)
    name=call["method"]
    if name=="initialized":
        continue
    if name=="initialize":
        result={}
    elif name=="account/read":
        assert not call["params"]["refreshToken"]
        result={"account":None}
    else:
        assert name=="model/list"
        second=call["params"]["cursor"]=="next"
        result={"data":[{"id":"new-cli" if second else "first","inputModalities":["text","audio"],"supportedReasoningEfforts":[{"reasoningEffort":"high"}]},{"hidden":True,"id":"concealed"}],"nextCursor":None if second else "next"}
    print(json.dumps({"id":call["id"],"result":result}),flush=True)
""")
    program.chmod(0o700)
    settings.codex_cli = str(program)
    entries = await codex_models(settings)
    assert [r.model for r in entries] == ["first", "new-cli"]
    assert entries[1].efforts == ["high"] and entries[1].inputs == ["text", "audio"]
    assert not (tmp_path / "unrelated").exists()


def test_settings_are_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GANESHA_LIVE_TESTS", "GANESHA_TARIFFS"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".env").write_text(
        'OPENAI_API_KEY=synthetic-secret\nGANESHA_TARIFFS={"openai:future":{"context":100000,"input":10,"output":15}}\n'
    )
    settings = Settings()
    assert settings.api_key("openai") == "synthetic-secret" and "synthetic-secret" not in repr(
        settings
    )
    assert settings.tariffs["openai:future"].output == 15
    with pytest.raises(ValueError):
        settings.api_key("anthropic")

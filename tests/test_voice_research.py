"""Синтетический звук. Действия заданы, выбор модели по смыслу оценивается отдельно."""

import json

import pytest
import test_media
import test_research
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_engine import Script, enqueue, final
from test_skills import call
from test_telegram import bind, packet, update

from ganesha import research, skills
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.forget import whole
from ganesha.media import RememberVoice
from ganesha.sources import OpenSource
from ganesha.tools import Context
from ganesha.work import recover

voice = test_media.voice
provider = test_research.provider


@pytest.mark.parametrize(
    "plan", ["simple", "deep", "dependent", "disabled", "correction", "length"]
)
async def test_voice_and_skill(
    settings: Settings,
    store: Database,
    voice: bytes,
    provider: test_research.Provider,
    monkeypatch: pytest.MonkeyPatch,
    plan: str,
) -> None:
    settings.voice_mode = "native"
    settings.native_audio_models = test_media.MODEL
    await bind(store, update(2, "", 17, voice=test_media.VOICE))
    media = test_media.Conversation(settings, {"secret-handle": voice})
    if plan == "disabled":
        await store.run(skills.seed_research)
        await store.execute("UPDATE skills SET enabled=0 WHERE skill='research'")
    if plan == "correction":
        save = RememberVoice.execute

        async def amend(self: RememberVoice, ctx: Context) -> str:
            result = await save(self, ctx)
            await packet(store, update(3, "Отмени проверку адреса", 17))
            return result

        monkeypatch.setattr(RememberVoice, "execute", amend)

    note = "Где музей?" if plan == "simple" else "Проверь спорный адрес музея."
    first = [ToolCallPart("remember_voice", {"number": 1, "note": note + " CANARY"}, "voice")]
    if plan != "simple":
        first.append(ToolCallPart("read_skill", {"skill": "research"}, "method"))
    search = ToolCallPart("search", test_research.ASK, "address")
    if plan not in ("dependent", "disabled"):
        first.append(search)

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        media.requests.append(messages)
        if len(media.requests) == 1:
            return ModelResponse(first, finish_reason="length" if plan == "length" else "tool_call")
        # Номер источника известен только из ответа поиска.
        for part in messages[-1].parts:
            if not isinstance(part, ToolReturnPart):
                continue
            if part.tool_call_id == "method" and plan == "dependent":
                return ModelResponse([search], finish_reason="tool_call")
            if part.tool_call_id == "address" and plan in ("deep", "dependent"):
                hit = json.loads(str(part.content))["items"][0]
                return call("open_source", "detail", source=hit["source"])
        return final()

    engine = Engine(
        settings,
        store,
        Direct(test_media.MODEL, FunctionModel(model)),
        (RememberVoice, skills.ReadSkill, research.Search, OpenSource),
        media.read,
    )
    await engine.run(1)
    assert repr(research.GUIDE)[1:-1] in repr(media.requests[0])
    calls = await store.rows("SELECT name,state,result FROM calls ORDER BY turn,ordinal")
    assert not await store.rows("SELECT 1 FROM outbox WHERE kind='transcript'")
    assert not await store.rows("SELECT 1 FROM media WHERE charge IS NOT NULL")
    if plan == "length":
        assert [c["state"] for c in calls] == ["denied"] * 3
        assert not await store.rows("SELECT 1 FROM media WHERE note")
        assert not provider.bodies
        return
    assert await store.rows("SELECT 1 FROM media WHERE note LIKE '%CANARY' AND heard IS NOT NULL")
    if plan == "correction":
        assert [c["state"] for c in calls[1:]] == ["cancelled", "cancelled"]
        assert not provider.bodies
        assert not await store.rows("SELECT 1 FROM skill_bindings WHERE opened=1")
        [(job,)] = await store.rows("SELECT id FROM inbox WHERE actor='owner' AND id!=1")
        await engine.run(job)
        assert "Отмени проверку адреса" in repr(media.requests[-1])
        return
    if plan == "disabled":
        assert [(c["name"], c["state"]) for c in calls] == [
            ("remember_voice", "done"),
            ("read_skill", "rejected"),
        ]
        assert not provider.bodies
        return

    assert media.inputs(0) == [voice] and not any(map(media.inputs, range(1, len(media.requests))))
    assert len(provider.bodies) == 1 and "CANARY" not in str(provider.bodies)
    assert all(c["state"] == "done" for c in calls)
    results = [
        [p.tool_call_id for p in req[-1].parts if isinstance(p, ToolReturnPart)]
        for req in media.requests[1:]
    ]
    expected = {
        "simple": [["voice", "address"]],
        "deep": [["voice", "method", "address"], ["detail"]],
        "dependent": [["voice", "method"], ["address"], ["detail"]],
    }[plan]
    assert results == expected
    if plan == "simple":
        assert not await store.rows("SELECT 1 FROM skill_bindings WHERE opened=1")
    else:
        assert "name: research" in repr(media.requests[1])
        hit = json.loads(calls[-2]["result"])["items"][0]
        detail = json.loads(calls[-1]["result"])
        assert hit["source"] == detail["source"] and "Hauptplatz 7" in detail["text"]


async def test_next_release_keeps_installed_text(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = (skills.ReadSkill, OpenSource)
    original = skills.research_files()["SKILL.md"]
    async with Database(settings.database, create=True) as db:
        before = await enqueue(db, "before")
        model = Script(call("read_skill", "first", skill="research"), final())
        await Engine(settings, db, model.direct, tools).run(before)
        assert f"event:{before}" not in await db.run(whole)
    newer = original + "\nСверь схему зала."
    monkeypatch.setattr(skills, "research_files", lambda: {"SKILL.md": newer})
    async with Database(settings.database) as db:
        await db.run(recover)
        after = await enqueue(db, "after")
        model = Script(call("read_skill", "second", skill="research"), final())
        await Engine(settings, db, model.direct, tools).run(after)
        [(result,)] = await db.rows("SELECT result FROM calls WHERE call_id='second'")
        assert json.loads(result)["text"] == original
        assert len(await db.rows("SELECT 1 FROM skill_versions")) == 1
        # Обе работы читали версию, отличающуюся от новой поставки.
        assert {f"event:{before}", f"event:{after}"} <= await db.run(whole)

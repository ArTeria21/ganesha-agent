"""Контракт с моделью на подменах. Естественный выбор оцениваем отдельно на живой модели."""

import json
from decimal import Decimal

import httpx2
import pytest
import test_background as bg
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_engine import Script, enqueue, final
from test_memory import constitutions
from test_research import ASK, B, C, Provider
from test_schedule import TOPIC
from test_skills import CHECK, TRIAL, call, opinion, pinned
from test_telegram import bind, update

from ganesha import office, research, skill_check, skills
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.forget import KEPT, forget, whole
from ganesha.memory import MEMORY_TOOLS
from ganesha.public_web import Page
from ganesha.recall import ReadMemory
from ganesha.sources import OpenSource
from ganesha.tools import Rejected, ToolFailure
from ganesha.work import finish, recover

provider = bg.provider
route = bg.route


def engine(settings: Settings, db: Database, script: Script) -> Engine:
    return Engine(
        settings,
        db,
        script.direct,
        (*skills.SKILL_TOOLS, *research.tools(settings), *MEMORY_TOOLS, *office.owner_tools()),
    )


@pytest.mark.parametrize(
    ("question", "deep"),
    [
        ("Где музей? Дай адрес со ссылкой.", False),
        ("Сверь адрес и проверь, правда ли на выставку можно с полудня. Найди опровержение.", True),
        ("Примени навык research. Уточни адрес и проверь, можно ли на выставку в полдень.", True),
    ],
)
async def test_pair(
    settings: Settings, store: Database, provider: Provider, question: str, deep: bool
) -> None:
    # Решение о вызове задано. Проверяем настоящие привязку, журнал и доступные доказательства.
    steps = [call("search", "address", **ASK)]
    if deep:
        steps = [
            call("read_skill", "method", skill="research"),
            *steps,
            call("extract", "program", urls=[B]),
            call("open_source", "hours", source=2, offset=15000),
        ]
    answer = f"Hauptplatz 7. {'Вход с 15:00. ' if deep else ''}[Музей]({B})"
    script = Script(*steps, final(answer))
    job = await enqueue(store, text=question)
    await engine(settings, store, script).run(job)
    calls = await store.rows("SELECT call_id,state,result FROM calls ORDER BY turn,ordinal")
    assert [(r["call_id"], r["state"]) for r in calls] == [
        (key, "done")
        for key in (["method", "address", "program", "hours"] if deep else ["address"])
    ]
    assert all(constitutions(request) == 1 for request in script.requests)
    assert len(provider.bodies) == (2 if deep else 1)
    result = {r["call_id"]: json.loads(r["result"]) for r in calls}
    hit = result["address"]["items"][0]
    assert hit["url"] == B and "Hauptplatz 7" in hit["excerpt"] and "15:00" not in hit["excerpt"]
    assert (await store.rows("SELECT answer FROM inbox WHERE id=?", job))[0][0] == answer
    if deep:
        assert result["hours"]["url"] == B and "с 15:00" in result["hours"]["text"]
        method = result["method"]
        assert method["path"] == "SKILL.md" and method["length"] == len(method["text"])
        first = repr(script.requests[0])
        assert '"skill":"research"' in first and "name: research" not in first
        assert "name: research" in repr(script.requests[1])
        assert (
            method["version"]
            == (
                await store.rows("SELECT version FROM skill_bindings WHERE job=? AND opened=1", job)
            )[0][0]
        )
    else:
        assert len(script.requests) == 2
        assert not await store.rows("SELECT 1 FROM skill_bindings WHERE opened=1")


@pytest.mark.parametrize("available", [B, C, None])
async def test_requested_event_link(
    settings: Settings,
    store: Database,
    provider: Provider,
    monkeypatch: pytest.MonkeyPatch,
    available: str | None,
) -> None:
    # Даже свежая выдача с верным фактом может содержать мёртвые адреса.
    fact = "Выставка открылась 7 мая."
    dispatch = provider.dispatch

    async def search(request: httpx2.Request) -> httpx2.Response:
        body = (await dispatch(request)).json()
        body["results"] = [
            {"url": url, "title": "Сообщение музея", "excerpts": [fact]} for url in (B, C)
        ]
        return httpx2.Response(200, json=body)

    reads = []

    async def fetch(url: str) -> Page:
        reads.append(url)
        if url != available:
            httpx2.Response(404, request=httpx2.Request("GET", url)).raise_for_status()
        return Page(url, "text/plain", fact.encode(), "utf-8")

    monkeypatch.setattr(provider, "dispatch", search)
    monkeypatch.setattr(research, "fetch", fetch)
    candidates: list[str] = []
    requests = []
    limit = "По выдержке выставка открылась 7 мая. Страницу музея открыть не удалось."

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(messages)
        if len(requests) == 1:
            return call(
                "search",
                "news",
                objective="Сообщение музея об открытии выставки",
                search_queries=["музей открытие выставки"],
                fresh=True,
            )
        part = messages[-1].parts[0]
        assert isinstance(part, ToolReturnPart) and isinstance(part.content, str)
        if part.tool_name == "search":
            candidates.extend(hit["url"] for hit in json.loads(part.content)["items"])
        elif "HTTP 404" not in part.content:
            item = json.loads(part.content)["items"][0]
            assert fact in item["excerpt"]
            return final(f"{fact} [Музей]({item['url']})")
        if candidates:
            return call("read_page", f"check-{len(candidates)}", url=candidates.pop(0))
        return final(limit)

    job = await enqueue(store, text="Когда открылась выставка? Дай ссылку на сообщение музея.")
    model = Direct("synthetic:one", FunctionModel(reply))
    await Engine(settings, store, model, research.tools(settings)).run(job)
    assert len(provider.bodies) == 1
    assert provider.bodies[0]["advanced_settings"]["fetch_policy"] == {
        "max_age_seconds": 600,
        "disable_cache_fallback": True,
    }
    assert reads == ([B] if available == B else [B, C])
    [(answer,)] = await store.rows("SELECT answer FROM inbox WHERE id=?", job)
    assert answer == (f"{fact} [Музей]({available})" if available else limit)
    assert repr(research.GUIDE)[1:-1] in repr(requests[0])


async def test_retry_quote_in_same_version(
    settings: Settings, store: Database, provider: Provider
) -> None:
    claim = "Вход с 15:00."
    evidence = {"source": 1, "kind": "fact", "claim": claim, "conditions": "На выставку"}
    script = Script(
        call("read_skill", "skill", skill="research"),
        call("extract", "program", urls=[B]),
        call("open_source", "long", quote="a" * 1001 + "с 15:00", **evidence),
        call("open_source", "short", quote="с 15:00", **evidence),
        final(f"{claim} [Программа]({B})"),
    )
    await engine(settings, store, script).run(await enqueue(store, text="Проверь время входа."))
    long, short = await store.rows(
        "SELECT state,result FROM calls WHERE name='open_source' ORDER BY turn"
    )
    assert long["state"] == "failed" and short["state"] == "done"
    assert json.loads(short["result"]).items() >= {**evidence, "quote": "с 15:00"}.items()
    assert len(provider.bodies) == 1


async def test_quiet_experiment_used_in_chat_then_forgotten(
    settings: Settings, provider: Provider
) -> None:
    key = "knowledge/research-opening"
    cue = "Проверка времени выставки"
    observation = "Указатель дал только название. Время нашлось в конце программы."
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, bg.MAIL, TOPIC))
        await db.run(lambda c: finish(c, 1, "done", "Обсудили"))
        await bg.start(db, settings)
        wake = Script(
            call("read_skill", "open", skill="research"),
            call("extract", "list", urls=[B, C]),
            call("open_source", "detail", source=1, offset=15000),
            call(
                "write_memory",
                "note",
                key=key,
                previous=0,
                body=f"{cue}\n{observation}",
                cue=cue,
                refs=["source:1"],
            ),
            final("Оставлю себе"),
        )
        first = await bg.launch(engine(settings, db, wake))
        request = repr(wake.requests[0])
        assert all(t in request for t in (bg.MAIL, "Не работай с почтой", "own_time"))
        assert not {"gmail", "install_skill", "change_skill"}.intersection(wake.schemas)
        assert "с 15:00" in repr(wake.requests[-2])
        assert all(constitutions(r) == 1 for r in wake.requests)
        assert not await db.rows("SELECT 1 FROM outbox WHERE job=?", first)
        assert not await db.rows("SELECT 1 FROM costs WHERE profile!='background'")
        assert not await db.rows("SELECT 1 FROM memories WHERE kind='rule'")
        assert (await db.rows("SELECT outcome FROM runs WHERE job=?", first))[0][0] == "quiet"
        [(memo,)] = await db.rows(
            "SELECT id FROM current_memory WHERE name=? AND job=?", key, first
        )
    async with Database(settings.database) as db:
        await db.run(recover)
        owner = await enqueue(db, text="Проверь, когда начнётся выставка.")
        chat = Script(
            call("read_skill", "method", skill="research"),
            call("read_memory", "lesson", address=f"memo:{memo}"),
            call("open_source", "check", source=1, offset=15000),
            final(f"[В программе]({B}) указано 15:00."),
        )
        await engine(settings, db, chat).run(owner)
        assert cue in repr(chat.requests[0]) and observation not in repr(chat.requests[0])
        assert observation in repr(chat.requests[2]) and "с 15:00" in repr(chat.requests[3])
        assert len(provider.bodies) == 1
        assert len(await db.rows("SELECT 1 FROM skill_bindings WHERE opened=1")) == 2
        question = "Что у тебя сработало при проверке программы?"
        reader = await enqueue(db, "reader", "reader", question)
        address = f"memo:{memo}"
        lesson = Script(
            call("read_skill", "open", skill="research"),
            call("read_memory", "recall", address=address),
            final(observation),
        )
        await engine(settings, db, lesson).run(reader)
        assert observation in repr(lesson.requests[-1])
        other = await enqueue(db, "other", "other", "Изучи другую площадку")
        independent = Script(call("read_skill", "more", skill="research"), final())
        await engine(settings, db, independent).run(other)
        preview = await db.run(lambda c: forget(c, db.path, address, None))
        await db.run(lambda c: forget(c, db.path, address, preview.split()[-1]))
        # У первого задания есть жёсткая связь через open_source. Второе читало только заметку.
        assert (await db.rows("SELECT status FROM inbox WHERE id=?", owner))[0][0] == "forgotten"
        [(status, payload, answer)] = await db.rows(
            "SELECT status,payload,answer FROM inbox WHERE id=?", reader
        )
        assert status == "resolved" and json.loads(payload)["text"] == question and answer == KEPT
        assert not await db.rows(
            "SELECT 1 FROM calls c JOIN turns t ON c.turn=t.id WHERE job=? AND c.result!=''", reader
        )
        assert (await db.rows("SELECT status FROM inbox WHERE id=?", other))[0][0] == "done"
        after = await pinned(settings, db, "after")
        assert json.loads(await skills.ReadSkill(skill="research").execute(after))["version"] == 1
        with pytest.raises(ToolFailure):
            await ReadMemory(address=address).execute(after)
        with pytest.raises(ToolFailure):
            await OpenSource(source=1).execute(after)


async def test_budget_still_applies_in_wake(
    settings: Settings, store: Database, provider: Provider
) -> None:
    await bind(store)
    await bg.start(store, settings)
    settings.background_budget_usd = Decimal("0.001")
    wake = Script(call("read_skill", "method", skill="research"), call("search", "s", **ASK))
    job = await bg.launch(engine(settings, store, wake))
    assert (await store.rows("SELECT outcome FROM runs WHERE job=?", job))[0][0] == "budget"
    assert not provider.bodies


async def test_edits_pin_and_revoke_bundled_version(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(skill_check, "randbelow", lambda _: 0)
    reader = skills.ReadSkill(skill="research")

    async def change(db: Database, action: str, command: str, base: int = 1) -> None:
        request = await enqueue(db, action, text=command + " навык research")
        model = Script(
            call("change_skill", action, action=action, skill="research", base=base), final()
        )
        await engine(settings, db, model).run(request)

    async with Database(settings.database, create=True) as db:
        # Установка без ключа поиска. Один перевод не открывает методику.
        first = await enqueue(db, text="Переведи на английский «исследуй два источника».")
        translation = Script(final("Research two sources."))
        await engine(settings, db, translation).run(first)
        assert {"install_skill", "change_skill"}.issubset(translation.schemas)
        assert not await db.rows("SELECT 1 FROM skill_bindings WHERE opened=1")
        old = await pinned(settings, db, "pinned")
        original = json.loads(await reader.execute(old))["text"]
        [info] = json.loads(await skills.SkillInfo(skill="research").execute(old))
        assert info["origin"] == "bundled" and info["opened_jobs"] == 1
        with pytest.raises(ToolFailure):
            await ReadMemory(address=f"event:{info['skill_source_job']}").execute(old)
        updated = original + "\nПри запросе кода выставки укажи K7."
        edit = Script(
            call("read_skill", "method", skill="research"),
            call(
                "install_skill",
                "edit",
                skill="research",
                purpose="Добавить код",
                skill_md=updated,
                base=1,
            ),
            opinion(CHECK),
            opinion(TRIAL),
            final(),
        )
        await engine(settings, db, edit).run(
            await enqueue(db, "edit", text="Измени навык research, добавь код выставки K7.")
        )
        assert json.loads(await reader.execute(old))["text"] == original
        fresh = await pinned(settings, db, "fresh")
        assert json.loads(await reader.execute(fresh))["text"] == updated
        heavy = await db.run(whole)
        assert f"event:{old.job}" not in heavy and f"event:{fresh.job}" in heavy

        await change(db, "rollback", "Откати", 2)
        with pytest.raises(Rejected):
            await reader.execute(fresh)
        await change(db, "disable", "Отключи")
        with pytest.raises(Rejected):
            await reader.execute(old)
    async with Database(settings.database) as db:
        await db.run(recover)
        await engine(settings, db, Script(final())).run(await enqueue(db, "again"))
        assert [tuple(r) for r in await db.rows("SELECT version,enabled FROM skills")] == [(1, 0)]
        await change(db, "enable", "Включи")
        assert (
            json.loads(await reader.execute(await pinned(settings, db, "new")))["text"] == original
        )
        await change(db, "delete", "Удали")
        await engine(settings, db, Script(final())).run(await enqueue(db, "last"))
        assert not await db.rows("SELECT 1 FROM skill_versions")
        assert f"event:{old.job}" in await db.run(whole)
        [(actor, state, sent)] = await db.rows(
            """SELECT actor,status,EXISTS(SELECT 1 FROM outbox WHERE job=i.id)
               FROM inbox i WHERE source='bundled-skill'"""
        )
        assert (actor, state, sent) == ("control", "done", 0)
        assert not await db.rows("PRAGMA foreign_key_check")


@pytest.mark.parametrize("existing", ["enabled", "disabled", "absent"])
async def test_upgrade_preserves_owner_choices(settings: Settings, existing: str) -> None:
    instructions = "Бери источники на португальском."
    custom = settings.home / "research.md"
    custom.write_text(instructions)
    async with Database(settings.database, create=True) as db:
        prior = await enqueue(db, "prior")
        await db.run(lambda c: finish(c, prior, "done", "Обсудили"))
        if existing != "absent":
            files = {"SKILL.md": "---\nname: research\ndescription: Личная проверка\n---\nПравка"}
            package = skills.Package("research", "author", "prior", files, files, "{}")
            await db.run(lambda c: package.activate(c, prior, None))
            if existing == "disabled":
                await db.execute("UPDATE skills SET enabled=0")
    async with Database(settings.database) as db:
        model = Script(final())
        job = await enqueue(db, "upgrade", text="Что помнишь?")
        await engine(settings, db, model).run(job)
        assert custom.read_text() == instructions and instructions in repr(model.requests[0])
        [(origin, enabled, source)] = await db.rows(
            """SELECT v.origin,s.enabled,i.source FROM skills s
               JOIN skill_versions v ON v.id=s.version JOIN inbox i ON i.id=v.job"""
        )
        if existing == "enabled":
            assert (origin, enabled, source) == ("author", 1, "test")
            active = await pinned(settings, db, "other")
            content = await skills.ReadSkill(skill="research").execute(active)
            assert "Личная проверка" in content
            assert f"event:{active.job}" in await db.run(whole)
        elif existing == "disabled":
            assert (origin, enabled, source) == ("author", 0, "test")
            assert not await db.rows("SELECT 1 FROM skill_bindings WHERE job=?", job)
        else:
            assert (origin, enabled, source) == ("bundled", 1, "bundled-skill")
            [(opened,)] = await db.rows("SELECT opened FROM skill_bindings WHERE job=?", job)
            assert not opened

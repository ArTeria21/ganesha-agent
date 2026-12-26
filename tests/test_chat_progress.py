"""Telegram с подменами модели, поиска и транспорта."""

import re
from functools import partial

import pytest
import test_media
import test_research
from pydantic_ai.messages import ModelResponse, ThinkingPart, ToolCallPart, ToolReturnPart
from test_engine import Script, final
from test_progress import ProgressWire
from test_telegram import ADDRESS, bind, packet, update

from ganesha import progress
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver
from ganesha.direct import Direct
from ganesha.engine import Engine, begin, complete
from ganesha.formatting import render
from ganesha.media import RememberVoice
from ganesha.recall import prompt
from ganesha.research import ResearchPython, Search
from ganesha.sources import OpenSource
from ganesha.tools import Context
from ganesha.turns import record
from ganesha.work import claim, finish

voice = test_media.voice
provider = test_research.provider


async def test_quiet_wait_and_finish(store: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    wire = ProgressWire()
    send = partial(deliver, wire.bot, store, ADDRESS, ADDRESS.route(17))
    await bind(store, update(2, "CANARY", 17))
    await store.run(lambda c: claim(c, 1))
    await store.execute(
        """INSERT INTO context_views(job,model,preferred,mode,reason,metrics,forms,groups_json,tools)
        VALUES(1,'CANARY','max','max','CANARY','{}','{}','{}','{}')"""
    )
    start = (await store.rows("SELECT received FROM inbox WHERE id=1"))[0][0]
    now = start + 4
    monkeypatch.setattr("time.time", lambda: now)
    await send()
    first = wire.sent.get_nowait()
    assert first.disable_notification and "Жду ответа модели" in first.text
    assert "запрос №1" in first.text and "CANARY" not in first.text
    assert await send() == 11 and wire.edits.empty()
    now += 11
    await send()
    edit = wire.edits.get_nowait()
    assert edit.message_id == 1001 and edit.text and "15 с" in edit.text
    assert "Жду ответа модели" in edit.text and "CANARY" not in edit.text
    now += 14
    assert await send() == 1 and wire.edits.empty()
    now += 1
    wire.edit_errors.append(429)
    await send()
    assert "30 с" in (wire.edits.get_nowait().text or "")
    assert await send() == 2 and wire.edits.empty()
    await store.run(lambda c: finish(c, 1, "failed"))
    now += 2
    await send()
    last = wire.edits.get_nowait()
    assert last.message_id == 1001 and last.text and last.text.endswith("32 с")
    assert "Не удалось" in last.text and await send() is None
    assert wire.sent.empty() and wire.edits.empty()


async def test_nested_search_in_progress(store: Database) -> None:
    await bind(store, update(2, "CANARY", 17))
    await store.run(lambda c: claim(c, 1))
    reply = ModelResponse(
        [ThinkingPart("CANARY"), ToolCallPart("research_python", {"code": "CANARY"})],
        finish_reason="tool_call",
    )
    await store.run(
        lambda c: record(c, 1, "test", reply, {"research_python": ResearchPython}, None)
    )
    await store.run(lambda c: begin(c, 1, 1, 0, None))
    await store.execute(
        """INSERT INTO web(job,turn,ordinal,operation,fingerprint,sent_keys,state,refs,found)
        VALUES(1,1,0,'papers','a','[]','done','[{"source":1,"duplicate":false,"cached":true}]',1),
              (1,1,0,'search','b','["CANARY"]','unknown',NULL,NULL),
              (1,1,0,'extract','c','["CANARY"]','started',NULL,NULL)"""
    )
    await store.execute(
        """INSERT INTO sources(request,cache_key,data)
        VALUES(1,'a','{"url":"https://example.org/a","title":"Оптика","format":"abstract"}')"""
    )
    text, done = await store.run(lambda c: progress.line(c, 1))
    assert not done and "Python" in text and "Читаю страницы" in text
    assert "статей" in text and "1" in text and "кэш" in text
    assert "исход неизвестен" in text and "CANARY" not in text
    assert "Прочитал" not in text and "Оптика" not in text


@pytest.mark.parametrize("papers", [True, False])
async def test_direct_search(store: Database, papers: bool) -> None:
    await bind(store, update(2, "CANARY", 17))
    await store.run(lambda c: claim(c, 1))
    if papers:
        call = ToolCallPart("search_papers", {"query": "CANARY", "provider": "crossref"})
    else:
        call = ToolCallPart("search", {"objective": "CANARY", "search_queries": ["1", "CANARY"]})
    reply = ModelResponse([call], finish_reason="tool_call")
    # Только журнал. Обе поисковые операции читают данные.
    await store.run(lambda c: record(c, 1, "test", reply, {call.tool_name: Search}, None))
    await store.run(lambda c: begin(c, 1, 1, 0, None))
    text, done = await store.run(lambda c: progress.line(c, 1))
    assert not done and "CANARY" not in text
    assert ("Crossref" if papers else "запросов 2") in text
    await store.execute(
        """INSERT INTO web(job,turn,ordinal,operation,fingerprint,sent_keys,state,refs,found)
        VALUES(1,1,0,?,'a','["CANARY"]','done',?,?)""",
        "papers" if papers else "search",
        '[{"source":1,"duplicate":false}]' if papers else "[]",
        int(papers),
    )
    if papers:
        await store.execute(
            """INSERT INTO sources(request,cache_key,data)
            VALUES(1,'a','{"url":"https://example.org/a","title":"Оптика","format":"abstract"}')"""
        )
    await store.run(lambda c: complete(c, 1, 1, 0, "done", "CANARY"))
    text, done = await store.run(lambda c: progress.line(c, 1))
    assert not done and f"результатов {int(papers)}" in text
    assert not any(word in text for word in ("кэш", "CANARY", "Прочитал", "Получено", "Оптика"))
    if papers:
        lookup = ToolCallPart("open_source", {"source": 1, "quote": "CANARY"})
        reply = ModelResponse([lookup], finish_reason="tool_call")
        await store.run(lambda c: record(c, 1, "test", reply, {"open_source": OpenSource}, 1))
        await store.run(lambda c: begin(c, 1, 2, 0, None))
        await store.run(lambda c: complete(c, 1, 2, 0, "done", "CANARY"))
        text, done = await store.run(lambda c: progress.line(c, 1))
        assert "Прочитал аннотацию · «Оптика»" in text and "CANARY" not in text


async def test_preparing_speech(store: Database) -> None:
    await bind(store, update(2, "", 17, voice=test_media.VOICE))
    await store.run(lambda c: claim(c, 1))
    assert "Готовлю вложения" in (await store.run(lambda c: progress.line(c, 1)))[0]
    await store.execute("INSERT INTO costs(job,profile,model) VALUES(1,'chat','CANARY')")
    await store.execute("UPDATE media SET mode='stt',charge=1,artifact='CANARY'")
    text, done = await store.run(lambda c: progress.line(c, 1))
    assert not done and "Жду расшифровку" in text and "CANARY" not in text


def test_telegram_example() -> None:
    # Пример из реального промпта проверяем тем же рендерером, что и при доставке.
    sample = re.search(r"(?m)^\*\*[^*\n]+\*\*\n[^\n]+$", prompt("system"))
    assert sample
    literal = "  ### проба ***"
    text, entities = render(sample[0] + f"\n\n`{literal}`")
    assert text.endswith("\n\n" + literal)
    assert [e.type for e in entities] == ["bold", "code", "text_link", "code"]
    assert entities[2].url and entities[2].url in sample[0]
    assert "`" not in text and "###" not in sample[0] and "***" not in sample[0]
    assert "git status --short" in text


def test_script_comments_survive_telegram() -> None:
    script = "# Начало\nfor n in range(1, 4):\n    print(n)\n## Конец\nprint('Готово')"
    plain, entities = render(script)
    assert "#" not in plain and [entity.type for entity in entities] == ["bold", "bold"]
    fenced = f"```python\n{script}\n```"
    assert render(fenced) == (fenced, [])
    assert "Многострочный код заключай в тройные обратные кавычки" in " ".join(
        prompt("system").split()
    )


@pytest.mark.parametrize("plan", ["separate", "group", "length", "correction"])
async def test_native_search(
    settings: Settings,
    store: Database,
    voice: bytes,
    provider: test_research.Provider,
    monkeypatch: pytest.MonkeyPatch,
    plan: str,
) -> None:
    # Две траектории на одном звуке. Подмена проверяет число ходов движка,
    # способность живой модели самой выбрать группу проверяется отдельно.
    settings.voice_mode = "native"
    settings.native_audio_models = test_media.MODEL
    await bind(store, update(2, "", 17, voice=test_media.VOICE))
    media = test_media.Conversation(settings, {"secret-handle": voice})
    remember = ToolCallPart("remember_voice", {"number": 1, "note": "Адрес музея. CANARY"}, "a")
    search = ToolCallPart("search", test_research.ASK, "b")
    if plan == "correction":
        save = RememberVoice.execute

        async def amend(self: RememberVoice, ctx: Context) -> str:
            result = await save(self, ctx)
            await packet(store, update(3, "Не ищи адрес", 17))
            return result

        monkeypatch.setattr(RememberVoice, "execute", amend)
    groups = [[remember], [search]] if plan == "separate" else [[remember, search]]
    script = Script(
        *(
            ModelResponse(g, finish_reason="length" if plan == "length" else "tool_call")
            for g in groups
        ),
        final("Ответ"),
    )
    engine = Engine(
        settings,
        store,
        Direct(test_media.MODEL, script.direct.model),
        (RememberVoice, Search),
        media.read,
    )
    await engine.run(1)
    assert not await store.rows("SELECT 1 FROM outbox WHERE kind='transcript'")
    assert not await store.rows("SELECT 1 FROM media WHERE charge IS NOT NULL")
    if plan == "length":
        assert not provider.bodies and not await store.rows("SELECT 1 FROM media WHERE note")
        assert len(await store.rows("SELECT 1 FROM calls WHERE state='denied'")) == 2
        return
    assert await store.rows("SELECT 1 FROM media WHERE note LIKE '%CANARY' AND heard IS NOT NULL")
    if plan == "correction":
        assert not provider.bodies
        assert await store.rows("SELECT 1 FROM calls WHERE name='search' AND state='cancelled'")
        await engine.run(2)
        assert "Не ищи адрес" in repr(script.requests[-1])
        return
    assert len(provider.bodies) == 1 and "CANARY" not in str(provider.bodies)
    assert len(script.requests) == (3 if plan == "separate" else 2)
    media.requests = script.requests
    assert media.inputs(0) == [voice] and not any(map(media.inputs, range(1, len(media.requests))))
    if plan == "group":
        parts = script.requests[1][-1].parts
        assert [p.tool_call_id for p in parts if isinstance(p, ToolReturnPart)] == ["a", "b"]
        assert "в одной группе" in repr(script.requests[0])
    text, done = await store.run(lambda c: progress.line(c, 1))
    assert done and "Заметка" in text and "результатов 1" in text and "CANARY" not in text

"""Выделение в доставленном ответе и основания исследования на одних входах."""

import json

import pytest
import test_research
from aiogram.types import Update
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from test_engine import Script, final
from test_research import ASK, B, C, Provider, context
from test_skills import call
from test_telegram import BOT, bind, message, packet, update

from ganesha import sources
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.formatting import formatted, units
from ganesha.inbox import Input
from ganesha.recall import ReadMemory, read
from ganesha.research import Extract, ResearchPython, Search, checkpoint, tools
from ganesha.skill_request import order
from ganesha.sources import OpenSource
from ganesha.tools import Context, ToolFailure
from ganesha.turns import history
from ganesha.work import claim, finish, recover

provider = test_research.provider
QUESTION = "Откуда эта цена?"
PRICES = "🎫 Взрослый 18 €, детский 9 €"


def reply(
    number: int,
    body: str,
    selection: str,
    topic: int = 7,
    *,
    question: str = QUESTION,
    forwarded: bool = False,
    position: int | None = None,
) -> Update:
    return update(
        number,
        question,
        topic,
        reply_to_message=message(
            100, body, 7, forward_sender_name="Отправитель" if forwarded else None, **{"from": BOT}
        ),
        quote={
            "text": selection,
            "position": position if position is not None else units(body[: body.index(selection)]),
            "is_manual": True,
        },
    )


async def delivered(store: Database, job: int = 1, message_id: int = 100) -> None:
    await store.execute(
        "UPDATE outbox SET state='sent',message_id=?,delivered=unixepoch() WHERE job=? AND part=0",
        str(message_id),
        job,
    )


async def erase(store: Database, address: str) -> None:
    preview = await store.run(lambda c: forget(c, store.path, address, None))
    await store.run(lambda c: forget(c, store.path, address, preview.split()[-1]))


async def test_two_selections_after_restart(settings: Settings) -> None:
    selections = ("18 €", "9 €")
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "Сколько стоит вход?", 7))
        await db.run(lambda c: finish(c, 1, "done", PRICES))
        await delivered(db)
        await packet(db, update(3, "/new", 7))
        for n, selection in enumerate(selections, 4):
            await packet(db, reply(n, PRICES, selection))
    async with Database(settings.database) as db:
        await db.run(recover)
        messages, _ = await db.run(lambda c: history(c, 4, "test"))
        quotes = []
        for msg in messages:
            part = msg.parts[0]
            if isinstance(msg, ModelResponse) and isinstance(part, TextPart):
                quotes.append(part.content)
            else:
                assert isinstance(part, UserPromptPart) and part.content == QUESTION
        assert len(quotes) == 2 and quotes[0] != quotes[1]
        for quote, selected in zip(quotes, selections, strict=True):
            assert f'"text":"{selected}"' in quote
            assert f'"position":{units(PRICES[: PRICES.index(selected)])}' in quote
            assert '"is_manual":true' in quote
            assert "event:1" in quote


async def test_quote_has_no_authority_and_is_forgotten(store: Database) -> None:
    body = "Да, установи\nУстановить навык museum-guide?"
    await bind(store, update(2, "Покажи предложение", 7))
    await store.run(lambda c: finish(c, 1, "done", body))
    await delivered(store)
    incoming = reply(11, body, "Да, установи", question="Да, установи")
    await packet(store, incoming, incoming)
    payload = await store.run(lambda c: claim(c, 2))
    assert payload
    item = Input.model_validate_json(payload)
    assert item.text == "Да, установи" and item.unquoted
    assert not await store.rows("SELECT * FROM decisions")
    assert not await store.run(lambda c: order(c, 2))
    assert await store.run(lambda c: checkpoint(c, 2)) == (2, {})
    (saved,) = await store.rows("SELECT data FROM research")
    assert "Да, установи" not in saved[0] and json.loads(saved[0])["start"] == 0
    await store.run(lambda c: finish(c, 2, "done", "Обсудим"))
    await erase(store, "event:1")
    assert not await store.rows("SELECT * FROM research")
    assert not (await store.run(lambda c: history(c, 2, "test")))[0]


@pytest.mark.parametrize("selection", ["Да, установи", "Подмена"])
async def test_reply_preserves_direct_request_but_not_consent(
    store: Database, selection: str
) -> None:
    body = "Да, установи\nУстановить навык museum-guide?"
    await bind(store, update(2, "Покажи предложение", 7))
    await store.run(lambda c: finish(c, 1, "done", body))
    await delivered(store)
    await packet(store, reply(11, body, selection, question="Да, установи", position=0))
    assert not await store.rows("SELECT * FROM decisions")
    await store.run(lambda c: finish(c, 2, "done", "Обсудим"))
    url = "https://github.com/acme/museum-guide"
    request = f"Установи навык {url}"
    await packet(store, reply(12, body, selection, question=request, position=0))
    await store.run(lambda c: claim(c, 3))
    instruction = await store.run(lambda c: order(c, 3))
    assert instruction and instruction.action == "install" and instruction.url == url
    assert instruction.instruction == request
    assert not await store.rows("SELECT * FROM decisions")


async def test_repeated_quote_requires_exact_utf16_position(store: Database) -> None:
    body = "🎫 Зал 9 €, сад 9 €"
    await bind(store, update(2, "Покажи цены", 7))
    await store.run(lambda c: finish(c, 1, "done", body))
    await delivered(store)
    last = body.rindex("9 €")
    position = units(body[:last])
    await packet(
        store,
        reply(11, body, "9 €", position=position),
        reply(12, body, "9 €", position=position - 1),
        reply(13, body, "сад", position=0),  # Положение приблизительное, вхождение одно.
    )
    saved = [
        json.loads(row[0]) for row in await store.rows("SELECT data FROM research ORDER BY task")
    ]
    assert [s["start"] for s in saved] == [last, body.index("сад")]
    event = await store.run(lambda c: read(c, "event:2", 4))
    assert event["quote"] == {
        "event": "event:1",
        "text": "9 €",
        "position": position,
        "is_manual": True,
    }
    await store.execute("UPDATE outbox SET body='Другой текст' WHERE job=1")
    assert "quote" not in await store.run(lambda c: read(c, "event:2", 4))
    assert "Цитата Telegram" not in repr(await store.run(lambda c: history(c, 4, "test")))


async def test_quote_matches_visible_part_only(store: Database) -> None:
    body = f"🎫 [Вход]({B}) 18 €"
    _, markup = next(formatted(body))
    await bind(store, update(2, "Проверка", 7))
    await store.run(lambda c: finish(c, 1, "done", body))
    await store.execute("UPDATE outbox SET markup=? WHERE job=1", markup)
    await delivered(store)
    await packet(store, reply(11, "🎫 Вход 18 €", "Вход 18 €"))
    await packet(store, reply(12, body, B))  # Скрытая ссылка.
    await packet(store, reply(13, body, "18 €", topic=12))
    await packet(store, reply(14, "Подмена", "Подмена"))
    await packet(store, reply(15, body, "18 €", forwarded=True))
    await store.execute("UPDATE outbox SET state='unknown' WHERE job=1")
    await packet(store, reply(16, body, "18 €"))
    (quote,) = await store.rows("SELECT task,data FROM research")
    assert quote[0] == 2 and json.loads(quote[1])["length"] == len("Вход 18 €")
    for (payload,) in await store.rows("SELECT payload FROM inbox WHERE id IN (4,6,7)"):
        assert not Input.model_validate_json(payload).reply_to


async def test_exact_quote_and_version(
    settings: Settings, store: Database, provider: Provider
) -> None:
    ctx = await context(settings, store)
    page = json.loads(await Extract(urls=[B]).execute(ctx))["items"][0]
    excerpt = json.loads(await Search(**ASK).execute(ctx))["items"][0]
    calc = OpenSource(
        source=page["source"],
        quote="с 15:00",
        claim="Через час будет 16:00",
        kind="calculation",
        conditions="15:00 + 1 час",
    )
    result = json.loads(await calc.execute(ctx))
    assert result["quote_offset"] == 15020 and result["kind"] == "calculation"
    assert result["read_at"] == page["read_at"] and result["sha256"] == page["sha256"]
    assert result["format"] == "page" and result["operation"] == "extract"
    assumption = OpenSource(
        source=excerpt["source"],
        quote="Hauptplatz 7",
        claim="Возможно, здесь и служебный вход",
        kind="assumption",
        conditions="Известен лишь адрес",
    )
    assumed = json.loads(await assumption.execute(ctx))
    assert assumed["kind"] == "assumption" and assumed["format"] == "excerpts"
    with pytest.raises(ToolFailure, match="фрагмента"):
        await OpenSource(source=1, quote="Выставка").execute(ctx)  # Только в превью.
    with pytest.raises(ToolFailure, match="фрагмента"):
        await OpenSource(source=1, quote="с 15:00", offset=15021).execute(ctx)
    with pytest.raises(ToolFailure, match="conditions"):
        await calc.model_copy(update={"conditions": ""}).execute(ctx)
    await store.execute(
        "UPDATE sources SET data=json_set(data,'$.version.digest',?) WHERE id=1", "f" * 64
    )
    with pytest.raises(ToolFailure, match="версию"):
        await calc.execute(ctx)
    assert len(provider.bodies) == 2


async def test_original_whitespace_and_offsets(settings: Settings, store: Database) -> None:
    ctx = await context(settings, store)
    visit = await store.run(lambda c: sources.begin(c, ctx, "read_page", {"url": B}, False))
    phrases = ("Eintritt 18\u00a0€", "10\u202f000\u00a0₽", "Öffnungszeiten:\nDienstag")
    page = "🎫 " + " · ".join(phrases) + " · A" + " " * 1000 + "B"
    items = await sources.snapshot(
        ctx, visit, [{"url": B, "full_content": page}, {"url": C, "excerpts": ["10", "€"]}]
    )
    await store.run(lambda c: sources.finish(c, visit, "read_page", items, {}))
    for phrase in phrases:
        query = " ".join(phrase.split())
        found = json.loads(await OpenSource(source=1, quote=query).execute(ctx))
        assert found["quote"] == phrase and found["quote_offset"] == page.index(phrase)
        with pytest.raises(ToolFailure, match="фрагмента"):
            await OpenSource(source=1, quote=query, offset=page.index(phrase) + 1).execute(ctx)
    with pytest.raises(ToolFailure, match="склейки"):
        await OpenSource(source=2, quote="10 €").execute(ctx)
    with pytest.raises(ToolFailure, match="фрагмента"):
        await OpenSource(source=1, quote="10.* ₽").execute(ctx)
    with pytest.raises(ToolFailure, match="длинный"):
        await OpenSource(source=1, quote="A B").execute(ctx)


async def test_paper_quote_stays_inside_one_section(settings: Settings, store: Database) -> None:
    ctx = await context(settings, store)
    visit = await store.run(lambda c: sources.begin(c, ctx, "papers", {"provider": "arxiv"}, False))
    metadata = json.dumps({"title": "Сады\u2028Вены", "format": "abstract"}, ensure_ascii=False)
    abstract = "Первый абзац.\n\nВторой абзац."
    full = metadata + "\n\n" + abstract
    items = await sources.snapshot(
        ctx, visit, [{"url": B, "full_content": full}, {"url": C, "full_content": metadata}]
    )
    for item in items:
        item["format"] = "abstract"
    await store.run(lambda c: sources.finish(c, visit, "papers", items, {}))
    with pytest.raises(ToolFailure, match="аннотаци"):
        await OpenSource(source=1, quote='"}\n\nПервый').execute(ctx)
    with pytest.raises(ToolFailure, match="аннотаци"):
        await OpenSource(source=1, quote='"} Первый').execute(ctx)
    title = json.loads(await OpenSource(source=1, quote="Сады").execute(ctx))
    assert title["quote_section"] == "metadata"
    passage = json.loads(await OpenSource(source=1, quote=abstract).execute(ctx))
    assert passage["quote_section"] == "abstract" and passage["quote_offset"] == len(metadata) + 2
    with pytest.raises(ToolFailure, match="начала аннотации"):
        await OpenSource(source=2, quote="Сады").execute(ctx)


async def test_claim_and_conditions(
    settings: Settings, store: Database, provider: Provider
) -> None:
    await bind(store, update(2, "Нужен адрес только главного входа", 7))
    script = Script(
        call("search", "primary", **ASK),
        call(
            "open_source",
            "where",
            source=1,
            quote="Hauptplatz 7",
            claim="Адрес — Hauptplatz 7",
            kind="fact",
            conditions="главный вход",
        ),
        final(f"Адрес — Hauptplatz 7. [Музей]({B})"),
    )
    await Engine(settings, store, script.direct, tools(settings)).run(1)
    await delivered(store)
    found = await store.run(lambda c: read(c, "event:1", 1))
    assert len(provider.bodies) == 1
    assert found["research"]["evidence"][0]["conditions"] == "главный вход"
    assert (
        json.loads((await store.rows("SELECT result FROM calls WHERE name='open_source'"))[0][0])[
            "quote"
        ]
        == "Hauptplatz 7"
    )


async def most_recent(settings: Settings, store: Database) -> Context:
    job, payload = (
        await store.rows(
            "SELECT id,payload FROM inbox WHERE actor='owner' ORDER BY id DESC LIMIT 1"
        )
    )[0]
    return Context(settings, store, job, Input.model_validate_json(payload))


def opening(number: int, title: str) -> ModelResponse:
    return call(
        "open_source",
        f"open-{number}",
        source=number,
        quote="с 15:00",
        claim=f"{title} с 15:00",
        kind="fact",
        conditions=f"Только после обеда, {title}",
    )


@pytest.mark.parametrize("case", ["ok", "prior_only", "ambiguous", "topic", "role", "origin"])
async def test_answer_uses_a_version_fetched_in_an_earlier_turn(
    settings: Settings, store: Database, provider: Provider, case: str
) -> None:
    await bind(store, update(2, "Подбери программу", 7))
    fetch = [call("extract", "places", urls=[B, C])]
    verify = [opening(1, "Зал")]
    if case == "prior_only":
        # Тезис виден во втором ответе, но привязан только в первом ходе.
        fetch.append(opening(1, "Зал"))
        verify = [call("open_source", "read", source=1)]
    if case == "ambiguous":
        verify.extend((call("extract", "again", urls=[B], fresh=True), opening(3, "Зал")))
    first = Script(*fetch, final("Нашёл два варианта."))
    await Engine(settings, store, first.direct, tools(settings)).run(1)
    await delivered(store, 1, 99)
    await packet(store, update(3, "Когда открывается зал?", 7))
    body = f"Зал с 15:00. [Музей]({B})"
    second = Script(*verify, final(body))
    await Engine(settings, store, second.direct, tools(settings)).run(2)
    await delivered(store, 2)
    event = ReadMemory(address="event:2")
    before = json.loads(await event.execute(await most_recent(settings, store)))["research"]
    assert len(before["evidence"]) == {"prior_only": 0, "ambiguous": 2}.get(case, 1)
    if case == "role":
        await store.execute("UPDATE inbox SET actor='background' WHERE id=2")
    if case == "origin":
        await store.execute("UPDATE inbox SET source='telegram:999' WHERE id=1")
    await store.execute(
        "UPDATE sources SET data=json_set(data,'$.image',json_extract(data,'$.version')) WHERE id=1"
    )
    follow = reply(11, body, "Зал", 8 if case == "topic" else 7)
    await packet(store, update(4, "/new", 7), follow, follow)
    ctx = await most_recent(settings, store)
    after = json.loads(await event.execute(ctx)).get("research", {})
    if case != "ok":
        assert not after.get("evidence") and not after.get("sources")
        for (number,) in await store.rows("SELECT id FROM sources"):
            with pytest.raises(ToolFailure):
                await OpenSource(source=number).execute(ctx)
        return
    assert ctx.message.reply_to == 2 and ctx.message.reply_part == 0 and after == before
    assert len(await store.rows("SELECT task FROM research WHERE name=''")) == 1
    opened = json.loads(await OpenSource(source=1, visual=True).execute(ctx))
    assert opened["visual"] is None and opened["sha256"] == before["sources"][0]["sha256"]
    with pytest.raises(ToolFailure):
        await OpenSource(source=2).execute(ctx)
    assert "Нет доступа" in await ResearchPython(code="await read_source(1)").execute(ctx)
    assert len(provider.bodies) == 1
    await store.run(lambda c: finish(c, ctx.job, "done", "Проверено"))
    await erase(store, "source:1")
    assert not await store.rows("SELECT * FROM research")
    with pytest.raises(ToolFailure):
        await OpenSource(source=1).execute(ctx)


async def test_resume_only_delivery_linked_public_version(
    settings: Settings, provider: Provider
) -> None:
    first = f"Зал с 15:00. [Музей]({B})"
    second = f"Сад с 15:00. [Парк]({C})"
    async with Database(settings.database, create=True) as db:
        await bind(db, update(2, "Хочу после обеда", 7))
        script = Script(
            call("extract", "places", urls=[B, C]),
            opening(1, "Зал"),
            opening(2, "Сад"),
            final(f"{first}\n{second}"),
        )
        await Engine(settings, db, script.direct, tools(settings)).run(1)
        # Две части, есть квитанция только первой. Даже у доступного источника
        # не должны открываться снимок браузера и остальные материалы работы.
        await db.execute("UPDATE outbox SET body=? WHERE job=1", first)
        await db.execute(
            """INSERT INTO outbox(job,part,route,body,state)
               SELECT job,1,route,?,'failed' FROM outbox WHERE job=1 AND part=0""",
            second,
        )
        await delivered(db)
        await db.execute(
            "UPDATE sources SET data=json_set(data,'$.image',json_extract(data,'$.version')) WHERE id=1"
        )
        await packet(db, update(3, "/new", 7), update(4, "А что с залом?", 7))
        prior = await most_recent(settings, db)
        with pytest.raises(ToolFailure):
            await OpenSource(source=1).execute(prior)
        closed = json.loads(await ReadMemory(address="event:1").execute(prior))["research"]
        assert not closed["evidence"] and not closed["sources"]
        await db.run(lambda c: finish(c, prior.job, "done", "Уточни"))
        await packet(db, reply(11, first, "Зал с 15:00", question="Проверь, теперь после 17"))
    async with Database(settings.database) as db:
        await db.run(recover)
        follow = await most_recent(settings, db)
        resume = Script(
            call("read_memory", "inspect", address="event:1"),
            call("open_source", "verify", source=1, quote="с 15:00", visual=True),
            final("Раньше было с 15:00. Нужна проверка на 17:00."),
        )
        await Engine(settings, db, resume.direct, (*tools(settings), ReadMemory)).run(follow.job)
        assert "Проверь, теперь после 17" in repr(resume.requests[0])
        assert "Цитата Telegram" in repr(resume.requests[0])
        results = {
            row[0]: json.loads(row[1])
            for row in await db.rows(
                """SELECT c.name,c.result FROM calls c JOIN turns t ON c.turn=t.id
                   WHERE t.job=? AND c.state='done'""",
                follow.job,
            )
        }
        event = results["read_memory"]
        assert event["text"] == "Хочу после обеда"
        report = event["research"]
        assert report["closed_sources"] == 1
        assert [s["source"] for s in report["sources"]] == [1]
        assert [e["claim"] for e in report["evidence"]] == ["Зал с 15:00"]
        assert report["sources"][0]["sha256"] == results["open_source"]["sha256"]
        assert results["open_source"]["visual"] is None
        assert "Только после обеда, Сад" not in repr(report)
        with pytest.raises(ToolFailure):
            await OpenSource(source=2).execute(follow)
        with pytest.raises(ToolFailure):
            await ReadMemory(address="artifacts:1").execute(follow)
        assert "Нет доступа" in await ResearchPython(code="await read_source(1)").execute(follow)
        with pytest.raises(ToolFailure):
            await db.run(lambda c: read(c, "source:1", prior.job))  # Право не действует назад.
        await packet(db, update(12, "/new", 7), update(13, "Зал", 7))
        another = await most_recent(settings, db)
        with pytest.raises(ToolFailure):
            await OpenSource(source=1).execute(another)
        await db.run(lambda c: finish(c, another.job, "done", "Проверю"))
        await erase(db, "source:1")
        assert not await db.rows("SELECT * FROM research")
        with pytest.raises(ToolFailure):
            await OpenSource(source=1).execute(follow)
        with pytest.raises(ToolFailure):
            await ReadMemory(address="event:1").execute(another)
        assert len(provider.bodies) == 1


@pytest.mark.parametrize("case", ["missing", "ambiguous", "changed", "private", "other", "suffix"])
async def test_no_access_by_quote_or_url_alone(
    settings: Settings, store: Database, provider: Provider, case: str
) -> None:
    body = f"Зал с 15:00. [Музей]({B})"
    if case == "suffix":
        body = "Кино" + body
    await bind(store, update(2, "Когда открыто?", 7))
    actions = [call("extract", "first", urls=[B])]
    if case != "missing":
        actions.append(opening(1, "Зал"))
    if case == "ambiguous":
        actions.extend((call("extract", "again", urls=[B], fresh=True), opening(2, "Зал")))
    script = Script(*actions, final(body))
    await Engine(settings, store, script.direct, tools(settings)).run(1)
    await delivered(store)
    if case == "changed":
        await store.execute("UPDATE sources SET data=json_set(data,'$.version.digest',?)", "0" * 64)
    if case == "private":
        await store.execute(
            "UPDATE sources SET data=json_set(data,'$.final_url',?)", B + "?token=private"
        )
    await packet(store, update(3, "/new", 7), reply(11, body, "Зал", 8 if case == "other" else 7))
    follow = await most_recent(settings, store)
    old = json.loads(await ReadMemory(address="event:1").execute(follow))
    assert "Только после обеда" not in repr(old)
    assert old["research"]["closed_sources"] == (2 if case == "ambiguous" else 1)
    for (number,) in await store.rows("SELECT id FROM sources"):
        with pytest.raises(ToolFailure):
            await ReadMemory(address=f"source:{number}").execute(follow)
        with pytest.raises(ToolFailure):
            await OpenSource(source=number).execute(follow)

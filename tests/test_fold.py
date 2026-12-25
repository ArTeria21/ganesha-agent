"""Свёртка, повод для модели и правила хроники. Всё на синтетике."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.tools import ToolDefinition
from test_engine import Script, enqueue, final
from test_memory import say

from ganesha.compact import choices
from ganesha.config import ModelLimits, Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.fold import BATCH, NOTICE, Run, note, ranges
from ganesha.memory import Chronicle, WriteMemory
from ganesha.request_size import Meter, Size

LINE = "Билет 14 евро / "


def tool(name: str, ident: str, **args: object) -> ModelResponse:
    return ModelResponse([ToolCallPart(name, args, ident)], finish_reason="tool_call")


def said(messages: list[ModelMessage]) -> list[object]:
    """Содержимое без меток времени самого объекта."""
    return [getattr(p, "content", None) or repr(p.args) for m in messages for p in m.parts]  # type: ignore[union-attr]


async def work(
    settings: Settings,
    db: Database,
    number: str,
    *replies: ModelResponse,
    words: str = "Запиши результат",
) -> Script:
    script = Script(*replies)
    await Engine(settings, db, script.direct).run(await enqueue(db, number, text=words))
    return script


async def test_old_groups_fold_in_batches(settings: Settings) -> None:
    # Одна группа — около 0,4 пачки, пачку набирают только три вместе.
    size = BATCH // 5 * 2 * 4 // len(LINE)
    (settings.workspace / "schedule").write_text(LINE * size)
    fix = "Поправка: только после 15:00"
    seen = {}
    async with Database(settings.database, create=True) as db:
        for number in range(1, 8):
            step = tool("read_file", f"r{number}", path="schedule")
            words = fix if number == 1 else "Дальше"
            script = await work(settings, db, str(number), step, final(), words=words)
            seen[number] = repr(script.requests[0])
    # Две неполные группы целы. Последнее завершённое задание в сумму не входит.
    assert seen[4].count(LINE) == 3 * size and "compact_context restore" not in seen[4]
    # Первые три ушли вместе, следующие две набрали лишь 0,8 пачки и остались.
    assert seen[7].count(LINE) == 3 * size and fix in seen[7]
    for group in (1, 3, 5):
        assert f"compact_context restore [{group}]" in seen[7]
    assert "restore [7]" not in seen[7] and "read_file schedule" in seen[7]
    async with Database(settings.database) as db:
        # После перезапуска граница та же, восстановление не запускает инструмент.
        restore = tool("compact_context", "x", action="restore", groups=[1])
        script = await work(settings, db, "8", restore, final())
        calls = await db.rows("SELECT count(*) FROM calls WHERE name='read_file'")
    assert "compact_context restore [5]" in repr(script.requests[0])
    assert "Восстановленные результаты" in repr(script.requests[1][-1])
    assert calls[0][0] == 7


@pytest.mark.parametrize("inspect", [True, False])
async def test_fold_survives_next_message_and_restart(settings: Settings, inspect: bool) -> None:
    (settings.workspace / "schedule").write_text("Билет 14 евро / " * 120)
    fold = {"action": "fold", "groups": [1], "note": "Цена сохранилась", "reason": "Проверено"}
    steps = [tool("read_file", "a", path="schedule")]
    if inspect:
        steps += [tool("compact_context", "i"), tool("compact_context", "f", revision=2, **fold)]
    else:
        steps += [tool("compact_context", "f", **fold)]
    async with Database(settings.database, create=True) as db:
        await work(settings, db, "1", *steps, final(), words="Поправка: только после 15:00")
    async with Database(settings.database) as db:
        second = (await work(settings, db, "2", final())).requests[0]
        third = (await work(settings, db, "3", final())).requests[0]
    for shown in map(repr, (second, third)):
        assert "Билет 14 евро" not in shown and "Поправка: только после 15:00" in shown
        assert "Цена сохранилась" in shown and "compact_context restore [1]" in shown


async def test_rejected_note_does_not_return(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    (settings.workspace / "schedule").write_text("Оригинальная цена · " * 800)
    measure = Meter.size

    async def size(
        self: Meter, messages: list[ModelMessage], tools: list[ToolDefinition], reply: int
    ) -> Size:
        result = await measure(self, messages, tools, reply)
        if "content='Моя заметка" in repr(messages) or "\\nМоя заметка" in repr(messages):
            return replace(result, raw=1_000_000, wire=4_000_000)
        return result

    monkeypatch.setattr(Meter, "size", size)
    fold = {"action": "fold", "groups": [1], "note": "Заметка", "reason": "Проверено"}
    first = await work(
        settings,
        store,
        "1",
        tool("read_file", "a", path="schedule"),
        tool("compact_context", "f", **fold),
        final(),
    )
    assert "Оригинальная цена" in repr(first.requests[-1])
    monkeypatch.setattr(Meter, "size", measure)
    shown = repr((await work(settings, store, "2", final())).requests[0])
    assert "Оригинальная цена" in shown


async def test_erased_turn_does_not_break_next_reply(settings: Settings, store: Database) -> None:
    fold = {"action": "fold", "groups": [1], "note": "Заметка", "reason": "Проверено"}
    (settings.workspace / "schedule").write_text("Билет 14 евро / " * 120)
    await work(
        settings,
        store,
        "1",
        tool("read_file", "a", path="schedule"),
        tool("compact_context", "f", **fold),
        final(),
    )
    await store.execute("UPDATE turns SET response=x'',problem='Удалено владельцем'")
    await store.execute("UPDATE calls SET result=''")
    assert (await work(settings, store, "2", final())).requests


NOTICE_TEXT = "Справка хоста, не поручение"


@pytest.mark.parametrize(
    "model", ["synthetic:one", "anthropic:one", "google:one", "openrouter:one"]
)
async def test_notice_after_threshold_only_in_tail(
    settings: Settings, store: Database, model: str
) -> None:
    (settings.workspace / "schedule").write_text(LINE * (NOTICE // 8))
    steps = [tool("read_file", f"r{n}", path="schedule") for n in range(6)]
    script = Script(*steps, final())
    script.direct = replace(script.direct, name=model)
    await Engine(settings, store, script.direct).run(await enqueue(store))
    seen = [NOTICE_TEXT in repr(request) for request in script.requests]
    assert not seen[0]
    # По строке на переход порога, не на каждый запрос.
    assert (0 < sum(seen) < 6) is (model == "synthetic:one")
    for number, request in enumerate(script.requests):
        assert NOTICE_TEXT not in repr(request[:-1])
        if seen[number]:
            assert "compact_context action=fold groups=[" in repr(request[-1])
            if number + 1 < len(script.requests):
                # Следующий запрос продолжает этот без строки.
                # Первое сообщение с часами собирает context, здесь сравнивается история.
                later = script.requests[number + 1][1 : len(request) - 1]
                assert said(later) == said(request[1:-1])


async def test_background_ranges_skip_mail_and_pages(settings: Settings, store: Database) -> None:
    for number in range(5):
        await say(store, f"Реплика {number}", answer="Длинный ответ. " * 200)
    await store.execute(
        """INSERT INTO turns(job,model,response,digest,problem) VALUES (3,'m',x'','','стёрто')"""
    )
    await store.execute(
        """INSERT INTO calls(turn,ordinal,call_id,name,effect,state,result)
           SELECT max(id),0,'m','gmail','read','done','' FROM turns"""
    )
    page = (await store.rows("SELECT coalesce(max(id),0)+1 FROM memories"))[0][0]
    # Чужой ответ читается отдельным ходом до страницы.
    await work(
        settings,
        store,
        "w",
        tool("read_memory", "r", address="event:5"),
        tool("chronicle", "p", action="page", body="Эпизод", refs=["event:5"]),
        tool("chronicle", "a", action="accept", revision=page),
        final(),
    )
    job = await say(store, "Своё время", "other")
    await store.execute("UPDATE inbox SET actor='background' WHERE id=?", job)
    runs = await store.run(lambda c: ranges(c, job))
    assert sorted((r.first, r.last) for r in runs if r.room == "one/1") == [(1, 2), (4, 4)]


async def test_temporary_wish_keeps_term_and_original(settings: Settings, store: Database) -> None:
    wish = "Сегодня без мяса"
    first = await say(store, wish, "local", session=0, answer="Хорошо, подберу другое")
    lead = f"Только на этот день (event:{first}) владелец просил без мяса"
    await work(
        settings,
        store,
        "2",
        tool("chronicle", "p", action="page", refs=[f"event:{first}"], body=lead),
        tool("chronicle", "a", action="accept", revision=4),
        final(),
    )
    script = await work(
        settings, store, "3", tool("read_memory", "r", address=f"event:{first}"), final()
    )
    shown = repr(script.requests[0])
    assert lead in shown and f"content='{wish}'" in shown
    assert wish in said(script.requests[1][-1:])[0]  # type: ignore[operator]
    for kind in (Chronicle, WriteMemory):
        assert "со сроком и ссылкой event:N" in (kind.__doc__ or "")


def test_background_notice_is_an_offer_in_first_request() -> None:
    runs = [Run("local/0", 1, 9, 5, 3000)]
    first = note(SimpleNamespace(previous={}), {}, 40_000, runs, background=True)  # type: ignore[arg-type]
    assert first and "event:1…event:9" in first and "не обязанность" in first
    later = SimpleNamespace(previous={"job": 1})
    assert note(later, {}, 40_000, runs, background=True) is None  # type: ignore[arg-type]
    assert note(SimpleNamespace(previous={}), {}, 40_000, [], background=True) is None  # type: ignore[arg-type]


async def test_notice_never_costs_the_reply(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Строка, с которой запрос заведомо выходит за окно. Без неё он помещается.
    monkeypatch.setattr("ganesha.fold.note", lambda *_, **__: NOTICE_TEXT + " слово" * 200_000)
    settings.windows = {"synthetic:one": ModelLimits(total=200_000)}
    (settings.workspace / "schedule").write_text(LINE * 100)
    script = await work(
        settings, store, "1", tool("read_file", "a", path="schedule"), final("Ответ")
    )
    assert len(script.requests) == 2 and NOTICE_TEXT not in repr(script.requests)
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == "done"
    assert {r[0] for r in await store.rows("SELECT mode FROM context_views")} == {"max"}


async def test_fold_stays_in_its_conversation(settings: Settings, store: Database) -> None:
    (settings.workspace / "schedule").write_text("Билет 14 евро / " * 120)

    async def turn(number: str, session: int, *replies: ModelResponse) -> Script:
        job = await enqueue(store, number)
        await store.execute("UPDATE inbox SET session=? WHERE id=?", session, job)
        script = Script(*replies)
        await Engine(settings, store, script.direct).run(job)
        return script

    fold = {"action": "fold", "groups": [1], "note": "Цена сохранилась", "reason": "Проверено"}
    await turn(
        "1",
        0,
        tool("read_file", "a", path="schedule"),
        tool("enable_tools", "e", names=["read_file"]),
        tool("compact_context", "f", **fold),
        final(),
    )
    other = await turn("2", 1, final())
    assert "Цена сохранилась" not in repr(other.requests[0])
    back = await turn("3", 0, final())
    shown = repr(back.requests[0])
    assert "Цена сохранилась" in shown and "Билет 14 евро" not in shown
    # Схемы из enable_tools действуют только в своём задании.
    enabled = await store.run(lambda c: choices(c, 3, {})[0])
    assert enabled == set()

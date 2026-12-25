"""Свёртка, повод для модели и правила хроники. Всё на синтетике."""

from dataclasses import replace

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.tools import ToolDefinition
from test_engine import Script, enqueue, final

from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.fold import BATCH
from ganesha.request_size import Meter, Size

# Около половины пачки. Два чтения в группе дают пачку с запасом.
LINE = "Билет 14 евро / "
REPEAT = BATCH // 4


def read_twice(number: str) -> ModelResponse:
    return ModelResponse(
        [ToolCallPart("read_file", {"path": "schedule"}, number + side) for side in "ab"],
        finish_reason="tool_call",
    )


async def work(settings: Settings, db: Database, number: str, *replies: ModelResponse) -> Script:
    script = Script(*replies)
    await Engine(settings, db, script.direct).run(await enqueue(db, number))
    return script


async def test_old_groups_fold_in_batches(settings: Settings) -> None:
    (settings.workspace / "schedule").write_text(LINE * REPEAT)
    async with Database(settings.database, create=True) as db:
        for number in "123":
            await work(settings, db, number, read_twice(number), final())
        shown = repr((await work(settings, db, "4", final())).requests[0])
    # Последнее завершённое задание цело, два более старых заменены указателями.
    assert shown.count("Билет 14 евро") == 2 * REPEAT
    for group in (1, 3):
        assert f"compact_context restore [{group}]" in shown
    assert "read_file schedule" in shown and "restore [5]" not in shown
    async with Database(settings.database) as db:
        again = (await work(settings, db, "5", final())).requests[0]
        # После перезапуска граница та же, восстановление не запускает инструмент.
        script = await work(
            settings,
            db,
            "6",
            ModelResponse(
                [ToolCallPart("compact_context", {"action": "restore", "groups": [1]}, "r")],
                finish_reason="tool_call",
            ),
            final(),
        )
        calls = await db.rows("SELECT count(*) FROM calls WHERE name='read_file'")
    assert "compact_context restore [1]" in repr(again)
    assert "Восстановленные результаты" in repr(script.requests[1][-1])
    assert calls[0][0] == 6


def tool(name: str, ident: str, **args: object) -> ModelResponse:
    return ModelResponse([ToolCallPart(name, args, ident)], finish_reason="tool_call")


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
        await work(settings, db, "1", *steps, final())
    async with Database(settings.database) as db:
        second = (await work(settings, db, "2", final())).requests[0]
        third = (await work(settings, db, "3", final())).requests[0]
    for shown in map(repr, (second, third)):
        assert "Билет 14 евро" not in shown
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

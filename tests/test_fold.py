"""Свёртка, повод для модели и правила хроники. Всё на синтетике."""

from pydantic_ai.messages import ModelResponse, ToolCallPart
from test_engine import Script, enqueue, final

from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.fold import BATCH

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

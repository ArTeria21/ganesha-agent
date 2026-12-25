"""Что свернуть без участия модели. Состояния нет, вид зависит только от журнала."""

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolReturnPart

from .context import Snapshot
from .recall import text

BATCH = 8_192


def cost(messages: list[ModelMessage]) -> int:
    """Цена оригинала одной группы. От принятых замен и режима она не зависит."""
    body: list[object] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            body.extend((message.text, [call.args for call in message.tool_calls]))
        elif isinstance(message, ModelRequest):
            body.extend(p.content for p in message.parts if isinstance(p, ToolReturnPart))
    return (len(text(body)) + 3) // 4


def batched(snap: Snapshot) -> set[int]:
    """Подтверждённые группы завершённых заданий целыми пачками от начала беседы.

    Последнее завершённое задание остаётся целым. Граница двигается только вперёд,
    поэтому префикс запроса меняется раз на пачку.
    """
    done = [s for s in snap.spans if s.job not in snap.memory.current]
    if not done:
        return set()
    last = max(s.job for s in done)
    closed: set[int] = set()
    pending: list[int] = []
    total = 0
    for span in done:
        if not span.digest or span.job == last:
            continue
        total += cost(snap.messages[span.start : span.end])
        if not span.protected:
            pending.append(span.turn)
        if total >= BATCH:
            closed.update(pending)
            pending.clear()
            total = 0
    return closed

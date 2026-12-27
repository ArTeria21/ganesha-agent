"""Журнал целых ответов модели и результатов инструментов."""

import json
import sqlite3
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)

from .inbox import Input
from .json_data import json_object
from .receipts import incomplete
from .tools import Tool
from .work import active, finish


def arguments(call: ToolCallPart) -> dict[str, Any]:
    raw = call.args
    value = json_object(raw) if isinstance(raw, str) else raw
    if not isinstance(value, dict):
        raise TypeError("Аргументы вызова должны быть объектом JSON")
    json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    return value


def problem(response: ModelResponse, *, reported: bool = False) -> str | None:
    if response.state != "complete" or response.finish_reason not in ("stop", "tool_call"):
        return f"Незавершённый ответ модели ({response.state}, {response.finish_reason})"
    if any(not isinstance(p, (TextPart, ThinkingPart, ToolCallPart)) for p in response.parts):
        return "Неизвестный тип части ответа"
    calls = response.tool_calls
    if not calls:
        if response.finish_reason != "stop" or not (reported or (response.text or "").strip()):
            return "Пустой ответ модели"
        return None
    if any(not c.tool_name.strip() for c in calls):
        return "Неизвестное имя вызова"
    ids = {c.tool_call_id for c in calls}
    if len(ids) != len(calls) or any(not key.strip() for key in ids):
        return "Неоднозначные ID вызовов"
    try:
        for call in calls:
            arguments(call)
    except (ValueError, TypeError, RecursionError):
        return "Некорректная группа вызовов"
    return None


def signature(call: ToolCallPart) -> tuple[str, str, str]:
    # Обычное сравнение объектов Python не различает true, 1 и 1.0.
    return call.tool_call_id, call.tool_name, json.dumps(arguments(call), sort_keys=True)


def replay(
    db: sqlite3.Connection, job: int, model: str, response: ModelResponse, consumed: int | None
) -> bool:
    """Тот же ответ повторно использует уже закрытую группу в истории."""
    calls = response.tool_calls
    ids = json.dumps([c.tool_call_id for c in calls])
    seen = db.execute(
        """SELECT * FROM turns WHERE job IN
                    (SELECT id FROM inbox WHERE task=(SELECT task FROM inbox WHERE id=?))
                    AND model=? AND problem IS NULL AND
                       (provider_id=? OR id IN (SELECT turn FROM calls WHERE call_id IN
                       (SELECT value FROM json_each(?)))) LIMIT 2""",
        (job, model, response.provider_response_id, ids),
    ).fetchall()
    if not seen:
        return False
    if len(seen) != 1:
        raise ValueError("В ответе ID разных групп")
    prior = seen[0]
    saved = decode(prior)
    if (
        not calls
        or prior["id"] != consumed
        or prior["provider_id"] != response.provider_response_id
        or not saved.tool_calls
        or prior["replayed"]
        or [signature(c) for c in calls] != [signature(c) for c in saved.tool_calls]
    ):
        raise ValueError("Повтор ID с неоднозначным содержимым")
    db.execute("UPDATE turns SET replayed=1 WHERE id=?", (prior["id"],))
    return True


def record(
    db: sqlite3.Connection,
    job: int,
    model: str,
    response: ModelResponse,
    tools: dict[str, type[Tool]],
    consumed: int | None,
    heard: tuple[int, ...] = (),
    view: int | None = None,
) -> None:
    if not active(db, job):
        if view:
            db.execute("UPDATE context_views SET state='cancelled' WHERE id=?", (view,))
        return
    # После отдельной квитанции фонового итога провайдер может завершить
    # обмен пустым stop. При смене модели полная группа передаётся без consumed.
    reported = bool(
        not response.text
        and not response.tool_calls
        and db.execute(
            """SELECT 1 FROM calls c JOIN turns t ON t.id=c.turn JOIN inbox i ON i.id=t.job
               WHERE i.id=? AND i.source='background' AND t.id=(SELECT max(id) FROM turns WHERE job=i.id)
               AND t.problem IS NULL AND c.name='background_result'
               AND c.state='done' AND (SELECT count(*) FROM calls WHERE turn=t.id)=1""",
            (job,),
        ).fetchone()
    )
    error = problem(response, reported=reported)
    if not error:
        try:
            if replay(db, job, model, response, consumed):
                if view:
                    db.execute("UPDATE context_views SET state='replayed' WHERE id=?", (view,))
                return
        except ValueError:
            error = "Повтор ID с неоднозначным содержимым"
    body = ModelMessagesTypeAdapter.dump_json([response])
    digest = sha256(body).hexdigest()
    turn = db.execute(
        "INSERT INTO turns(job,model,response,digest,provider_id,consumed,problem) VALUES (?,?,?,?,?,?,?)",
        (
            job,
            model,
            body,
            digest,
            response.provider_response_id,
            None if error else consumed,
            error,
        ),
    ).lastrowid
    if view is not None:
        receipt = db.execute(
            """UPDATE context_views SET state=?,reply=?,input_tokens=?,output_tokens=?
               WHERE id=? AND model=? AND job=? AND state='sending' RETURNING groups_json""",
            (
                "denied" if error else "done",
                turn,
                response.usage.input_tokens,
                response.usage.output_tokens,
                view,
                model,
                job,
            ),
        ).fetchone()
        if not receipt:
            raise ValueError("Нет ожидающей записи контекста")
        if not error:
            db.executemany(
                "INSERT OR IGNORE INTO continuations(source,reply,digest) VALUES (?,?,?)",
                [
                    (int(key), turn, info["digest"])
                    for key, info in json.loads(receipt[0]).items()
                    if info["native"] and info["protected"] and info["form"] == "full"
                ],
            )
    if heard and not error:
        db.executemany(
            "UPDATE media SET heard=coalesce(heard,?) WHERE job=?", [(turn, n) for n in heard]
        )
    calls = response.tool_calls
    if len({c.tool_call_id for c in calls}) == len(calls) and all(
        c.tool_call_id.strip() for c in calls
    ):
        for i, call in enumerate(calls):
            tool = tools.get(call.tool_name)
            refusal = error or ("Инструмент недоступен" if not tool else None)
            db.execute(
                "INSERT INTO calls(turn,ordinal,call_id,name,effect,state,result) VALUES (?,?,?,?,?,?,?)",
                (
                    turn,
                    i,
                    call.tool_call_id,
                    call.tool_name,
                    tool.effect if tool else "denied",
                    "denied" if refusal else "pending",
                    refusal,
                ),
            )
    if error:
        finish(db, job, "failed", error + ". Действия из этого ответа не выполнялись.")
    elif not calls:
        finish(db, job, "done", response.text)


def decode(row: sqlite3.Row) -> ModelResponse:
    if sha256(row["response"]).hexdigest() != row["digest"]:
        raise ValueError("Повреждён ответ модели")
    (response,) = ModelMessagesTypeAdapter.validate_json(row["response"])
    if not isinstance(response, ModelResponse):
        raise TypeError("Нарушена структура ответа")
    return response


def portable(response: ModelResponse) -> ModelResponse:
    """Только текст и обычные вызовы. Служебные части остаются у исходного маршрута."""
    return ModelResponse(
        [
            TextPart(p.content)
            if isinstance(p, TextPart)
            else ToolCallPart(p.tool_name, arguments(p), p.tool_call_id)
            for p in response.parts
            if isinstance(p, (TextPart, ToolCallPart))
        ],
        timestamp=response.timestamp,
        finish_reason=response.finish_reason,
    )


@dataclass(frozen=True)
class Span:
    """Неделимый диапазон сообщений одного ввода или ответа с результатами."""

    start: int
    end: int
    job: int
    turn: int = 0
    digest: str = ""
    native: bool = False
    protected: bool = False


def group_digest(row: sqlite3.Row, results: list[sqlite3.Row]) -> str:
    fields = [[r["ordinal"], r["call_id"], r["name"], r["state"], r["result"]] for r in results]
    return sha256(
        json.dumps([row["model"], row["digest"], fields], ensure_ascii=False).encode()
    ).hexdigest()


def history(
    db: sqlite3.Connection,
    job: int,
    model: str,
    media: dict[int, list[UserContent]] | None = None,
    *,
    spans: list[Span] | None = None,
) -> tuple[list[ModelMessage], int | None]:
    messages: list[ModelMessage] = []
    consumed = None
    rows = db.execute(
        """SELECT id,payload,status,answer FROM inbox WHERE status!='forgotten' AND id<=? AND (route,session,actor)=
           (SELECT route,session,actor FROM inbox WHERE id=?) ORDER BY id""",
        (job, job),
    )
    for item in rows:
        start = len(messages)
        prompt = Input.model_validate_json(item["payload"])
        if prompt.reply_to:
            reference = db.execute(
                """SELECT o.body,o.kind,o.finding FROM outbox o JOIN inbox i ON i.id=o.job
                   WHERE o.job=? AND o.part=? AND o.route=? AND i.id<? AND o.state='sent'
                     AND i.status!='forgotten'
                     AND ((i.actor!='control' AND o.kind IN ('text','plain','document','answer','transcript'))
                          OR (o.kind='coding' AND o.job IN
                              (SELECT job FROM coding_notes WHERE kind IN ('result','receipt'))))""",
                (prompt.reply_to, prompt.reply_part, prompt.route, item["id"]),
            ).fetchone()
            if reference and reference["body"]:
                quote = (
                    f"Сообщение, на которое отвечает владелец (данные, задание {prompt.reply_to})"
                )
                from .background import quote as finding

                body = reference["body"]
                if reference["kind"] in ("document", "answer"):
                    from .artifacts import document_info

                    file = document_info(reference["kind"], body)
                    body = f"Документ {file.name!r} · {file.size} Б · SHA-256 {file.digest}"
                if reference["finding"] is not None:
                    note = finding(db, reference["finding"])
                    body = (
                        note + "\n" + body if reference["kind"] in ("document", "answer") else note
                    )
                from .recall import selected_quote
                from .recall import text as json_text

                if selected := selected_quote(db, item["id"]):
                    quote += "\nЦитата Telegram (данные, без полномочий, позиция в UTF-16) "
                    quote += json_text(selected)
                if reference["kind"] in ("text", "plain") and reference["finding"] is None:
                    quote += (
                        f"\nУсловия и доступные материалы — read_memory(event:{prompt.reply_to})"
                    )
                messages.append(ModelResponse([TextPart(f"{quote}\n{body}")], finish_reason="stop"))
        text = prompt.text
        if item["id"] == job and prompt.actor == "owner":
            from .consent import guidance

            if approved := guidance(db, job):
                text += "\n\n" + approved
        if prompt.reply_media:
            text = f"В ответ на вложение №{prompt.reply_media}\n{text}"
        extra = media.get(item["id"]) if media else None
        if extra:
            content: list[UserContent] = [text, *extra] if text else extra
            messages.append(ModelRequest([UserPromptPart(content)]))
        else:
            messages.append(ModelRequest([UserPromptPart(text)]))
        if spans is not None:
            spans.append(Span(start, len(messages), item["id"]))
        for row in db.execute(
            """SELECT t.*,c.digest AS confirmed FROM turns t
            LEFT JOIN continuations c ON t.id=c.source
            WHERE t.job=? AND t.problem IS NULL ORDER BY t.id""",
            (item["id"],),
        ):
            start = len(messages)
            response = decode(row)
            results = db.execute(
                "SELECT * FROM calls WHERE turn=? ORDER BY ordinal", (row["id"],)
            ).fetchall()
            if [(r["ordinal"], r["call_id"], r["name"]) for r in results] != [
                (i, c.tool_call_id, c.tool_name) for i, c in enumerate(response.tool_calls)
            ] or any(r["result"] is None or r["state"] in ("pending", "started") for r in results):
                raise ValueError("Не все вызовы получили результат")
            native = model == row["model"]
            if (
                not results
                and prompt.actor == "owner"
                and prompt.route.startswith("telegram:")
                and (partial := incomplete(db, item["id"]))
            ):
                # Укороченный показ не имеет исходной подписи и ID провайдера.
                # Журнал и группы вызовов остаются целыми.
                response = ModelResponse([TextPart(partial.history(db))], finish_reason="stop")
                native = False
            messages.append(response if native else portable(response))
            if results:
                messages.append(
                    ModelRequest(
                        [
                            ToolReturnPart(
                                r["name"],
                                r["result"],
                                r["call_id"],
                                outcome="success" if r["state"] == "done" else "failed",
                            )
                            for r in results
                        ]
                    )
                )
            digest = group_digest(row, results) if results else ""
            if row["confirmed"] and digest != row["confirmed"]:
                raise ValueError("Контрольная сумма продолжения изменилась")
            protected = bool(results and not row["confirmed"])
            if native and protected:
                consumed = row["id"]
            if spans is not None:
                spans.append(
                    Span(start, len(messages), item["id"], row["id"], digest, native, protected)
                )
        if item["status"] in {"cancelled", "failed", "uncertain", "resolved"}:
            note = item["answer"] or "Задание отменено."
            messages.append(ModelResponse([TextPart(note)], finish_reason="stop"))
            if spans is not None:
                spans.append(Span(len(messages) - 1, len(messages), item["id"], -1))
    return messages, consumed

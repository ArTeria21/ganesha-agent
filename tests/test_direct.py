import json
from copy import deepcopy
from itertools import count
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider
from test_schedule import START, advance, issue
from test_telegram import bind

from ganesha import direct
from ganesha.config import Settings
from ganesha.costs import Unavailable
from ganesha.db import Database
from ganesha.direct import CodexProfile, Router
from ganesha.engine import Engine
from ganesha.inbox import Input, accept
from ganesha.tools import ReadFile

# Поля из записанного обмена Codex сверх схемы OpenAI SDK.
CODEX = {"store": False, "frequency_penalty": 0.0, "presence_penalty": 0.0}


def stream(request: httpx2.Request, *, compact: bool = False) -> httpx2.Response:
    body = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer synthetic"
    assert request.headers["chatgpt-account-id"] == "test"
    assert request.url.path.endswith("/codex/responses")
    assert body["stream"] is True and body["store"] is False
    assert body["tools"][0]["name"] == "read_file" and "max_output_tokens" not in body
    item = {
        "type": "message",
        "id": "msg_01",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Ответ", "annotations": []}],
    }
    response = {
        **CODEX,
        "id": "resp_1",
        "created_at": 1797854348,
        "model": body["model"],
        "output": [] if compact else [item],
        "status": "completed",
        "object": "response",
        "usage": {"input_tokens": 7, "output_tokens": 1, "total_tokens": 8},
    }
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "response": {**response, "status": "in_progress", "output": [], "usage": None},
        },
        {
            "type": "response.output_item.added",
            "item": {**item, "status": "in_progress", "content": []},
            "output_index": 0,
        },
        {
            "type": "response.output_text.delta",
            "item_id": item["id"],
            "output_index": 0,
            "content_index": 0,
            "delta": "Ответ",
            "safety_buffering": False,
            "logprobs": [],
        },
        {"type": "response.output_item.done", "item": item, "output_index": 0},
        {"type": "response.completed", "response": response},
    ]
    if compact:
        item["phase"] = "final_answer"
        events[1]["item"] = {**item, "status": "in_progress", "content": []}
        part = {"type": "output_text", "text": "Ответ", "annotations": []}
        slot = {"item_id": item["id"], "output_index": 0, "content_index": 0}
        events.insert(
            2, {**slot, "type": "response.content_part.added", "part": {**part, "text": ""}}
        )
        events.insert(
            4, {**slot, "type": "response.output_text.done", "text": "Ответ", "logprobs": []}
        )
        events.insert(5, {**slot, "type": "response.content_part.done", "part": part})
        events.insert(1, {**events[0], "type": "response.in_progress"})
    text = "".join(
        f"event: {e['type']}\ndata: {json.dumps(dict(e, sequence_number=i))}\n\n"
        for i, e in enumerate(events)
    )
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=text)


@pytest.mark.parametrize("compact", [False, True])
async def test_codex_sse_and_profile(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, compact: bool
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("CODEX_HOME", str(settings.home / "unrelated"))
    with pytest.raises(RuntimeError, match="ganesha login"):
        async with Router(settings, store) as router:
            await router.select(None)
            pytest.fail()

    path = settings.home / "codex.json"
    profile = CodexProfile(path)
    for token in ("first", "synthetic"):
        creds = OpenAICodexCredentials(
            access_token=token, refresh_token="refresh", account_id="test"
        )
        await profile.save(creds)
        assert path.stat().st_mode & 0o777 == 0o600
        assert await profile.load() == creds
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda req: stream(req, compact=compact))
    )

    def provider(credential_source: CodexProfile) -> OpenAICodexProvider:
        return OpenAICodexProvider(credential_source=credential_source, http_client=client)

    monkeypatch.setattr(direct, "OpenAICodexProvider", provider)
    async with Router(settings, store) as router:
        model = await router.select(None)
        result = await model.request(
            [ModelRequest([UserPromptPart("Вопрос")])], [ReadFile.definition()]
        )
        assert result.finish_reason == "stop" and result.text == "Ответ"
        assert result.usage.input_tokens == 7
    assert client.is_closed


async def test_codex_denies_shared_profile(tmp_path: Path) -> None:
    file = tmp_path / "test"
    file.write_text("invalid")
    file.chmod(0o644)
    with pytest.raises(PermissionError):
        await CodexProfile(file).load()


async def test_login_hides_provider_error(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Fake:
        async def start(self) -> None:
            raise RuntimeError("sensitive-example")

    monkeypatch.setattr(direct, "OpenAICodexDeviceOAuthFlow", Fake)
    with pytest.raises(RuntimeError, match="Вход в Codex") as exc:
        await direct.login(settings, print)
    assert "sensitive-example" not in str(exc.value)


type Event = dict[str, Any]


def call_events(slot: int, *, read: bool = False) -> list[Event]:
    path = "first" if slot == 0 else "last"
    args = {"path": "source"} if read else {"path": path, "text": "ok"}
    item = {
        "type": "function_call",
        "id": f"fc_{path}",
        "name": "read_file" if read else "write_file",
        "call_id": f"call_{path}",
        "status": "completed",
        "arguments": json.dumps(args),
    }
    fields = {"item_id": item["id"], "output_index": slot}
    return [
        {
            "type": "response.output_item.added",
            "output_index": slot,
            "item": dict(item, status="in_progress", arguments=""),
        },
        {"type": "response.function_call_arguments.delta", **fields, "delta": item["arguments"]},
        {"type": "response.function_call_arguments.done", **fields, "arguments": item["arguments"]},
        {"type": "response.output_item.done", "output_index": slot, "item": item},
    ]


def text_events(slot: int, kind: str) -> list[Event]:
    summary = kind == "summary_text"
    text = "ok"
    fields: Event = {"item_id": "msg" if kind == "output_text" else "rs", "output_index": slot}
    fields["summary_index" if summary else "content_index"] = 0
    prefix = "response.reasoning_summary" if summary else "response.content"
    action = "response.reasoning_summary_text" if summary else "response." + kind
    metadata: Event = {"logprobs": []} if kind == "output_text" else {}
    part: Event = {"type": kind, "text": text}
    if kind == "output_text":
        part["annotations"] = []
    return [
        {"type": prefix + "_part.added", **fields, "part": dict(part, text="")},
        {"type": action + ".delta", **fields, "delta": text, **metadata},
        {"type": action + ".done", **fields, "text": text, **metadata},
        {"type": prefix + "_part.done", **fields, "part": part},
    ]


def group_events(compact: bool, *, read: bool = False) -> list[Event]:
    info: Event = {
        **CODEX,
        "id": "resp_2",
        "created_at": 1797854348,
        "object": "response",
        "model": "test",
        "status": "in_progress",
        "output": [],
    }
    message: Event = {
        "type": "message",
        "id": "msg",
        "role": "assistant",
        "status": "in_progress",
        "content": [],
    }
    reason: Event = {"type": "reasoning", "id": "rs", "summary": []}
    content = text_events(2, "output_text")
    summary = text_events(3, "summary_text")
    events: list[Event] = [
        {"type": "response.created", "response": info.copy()},
        {"type": "response.in_progress", "response": info.copy()},
        *call_events(0, read=read),
        *call_events(1),
        {"type": "response.output_item.added", "output_index": 2, "item": message},
        *content,
        {
            "type": "response.output_item.done",
            "output_index": 2,
            "item": dict(message, status="completed", content=[deepcopy(content[-1]["part"])]),
        },
        {"type": "response.output_item.added", "output_index": 3, "item": reason},
        *summary,
        {
            "type": "response.output_item.done",
            "output_index": 3,
            "item": dict(reason, summary=[deepcopy(summary[-1]["part"])]),
        },
    ]
    output = (
        []
        if compact
        else [deepcopy(e["item"]) for e in events if e["type"] == "response.output_item.done"]
    )
    events.append(
        {"type": "response.completed", "response": dict(info, status="completed", output=output)}
    )
    return events


def event(events: list[Event], kind: str, slot: int | None = None) -> Event:
    return next(
        e
        for e in events
        if e["type"] == "response." + kind and (slot is None or e.get("output_index") == slot)
    )


def change_group(events: list[Event], defect: str) -> None:
    first = event(events, "output_item.added", 0)
    start = event(events, "output_item.added", 1)
    end = event(events, "output_item.done", 1)
    delta = event(events, "function_call_arguments.delta", 1)
    done = event(events, "function_call_arguments.done", 1)
    match defect:
        case "tail":
            delta["delta"] = delta["delta"][:4]
        case "delta":
            delta["delta"] = "bad"
        case "snapshot":
            done["arguments"] = "bad"
        case "name":
            start["item"]["name"] = "read_file"
        case "changed-id":
            start["item"]["call_id"] = "other"
        case "same_item":
            start["item"]["id"] = first["item"]["id"]
        case "same_slot":
            start["output_index"] = 0
        case "after-done":
            events.insert(events.index(end) + 1, delta.copy())
        case "incomplete":
            end["item"]["status"] = "incomplete"
        case "no_status":
            del end["item"]["status"]
        case "early_completed":
            start["item"]["status"] = "completed"
        case "obfuscation":
            delta["obfuscation"] = "test"
        case "nested_id":
            end["item"]["response_id"] = "other"
            if events[-1]["response"]["output"]:
                events[-1]["response"]["output"][1] = end["item"]
        case "external_args":
            end["arguments"] = "{}"
        case "background":
            events[0]["response"]["background"] = True
        case "reason_limit":
            events[-1]["response"]["finish_reason"] = "length"
        case "async":
            end["item"]["async"] = True
        case "error_in_item":
            start["item"]["error"] = {"message": "test"}
        case "response_id":
            done["response_id"] = "other"
        case "extra_item_id":
            end["item_id"] = "fc_first"
        case "model_change":
            events[-1]["response"]["model"] = "other"
        case "bool":
            delta["output_index"] = True
        case "call_id":
            done["call_id"] = "call_first"
        case "call_name":
            done["name"] = "read_file"
        case "extra_identifiers":
            done.update(name="write_file", call_id="call_last")
        case "no_done":
            events.remove(end)
        case "short":
            for e in list(events):
                if e["type"] in (
                    "response.content_part.added",
                    "response.output_text.done",
                    "response.content_part.done",
                    "response.function_call_arguments.done",
                ):
                    events.remove(e)


def ordered_text(events: list[Event], *, messages: bool, reverse: bool) -> None:
    first = event(events, "output_item.added", 2)
    last = event(events, "output_item.done", 2)
    output = events[-1]["response"]["output"]
    chunks = []
    for n, number in enumerate(("15", "00")):
        chunk = text_events(2 + n if messages else 2, "output_text")
        for entry in chunk:
            entry["content_index"] = 0 if messages else n
            entry["item_id"] = f"msg{n}" if messages else "msg"
        chunk[1]["delta"] = chunk[2]["text"] = chunk[3]["part"]["text"] = number
        chunks.append(chunk)
    prefix = [first]
    suffix = [last]
    if messages:
        prefix = [
            dict(first, output_index=2 + n, item=dict(first["item"], id=f"msg{n}"))
            for n in range(2)
        ]
        suffix = [
            dict(
                last,
                output_index=2 + n,
                item=dict(last["item"], id=f"msg{n}", content=[chunk[-1]["part"]]),
            )
            for n, chunk in enumerate(chunks)
        ]
    else:
        last["item"]["content"] = [chunk[-1]["part"] for chunk in chunks]
    if output:
        output[2:] = [e["item"] for e in suffix]
    body = [chunk[0] for chunk in chunks]
    for chunk in reversed(chunks) if reverse else chunks:
        body.extend(chunk[1:])
    events[events.index(first) : -1] = [*prefix, *body, *suffix]


def change_text(events: list[Event], defect: str) -> None:
    added = event(events, "output_item.added", 2)["item"]
    item = event(events, "output_item.done", 2)["item"]
    delta = event(events, "output_text.delta")
    closed = event(events, "content_part.done")
    summary = event(events, "reasoning_summary_part.done")
    match defect:
        case "wrong_delta":
            delta["content_index"] = 1
        case "text_conflict":
            delta["delta"] = "different"
        case "text_done":
            event(events, "output_text.done")["text"] = "different"
        case "part_done":
            closed["part"]["text"] = "different"
        case "delta_after_text":
            events.insert(events.index(closed), delta.copy())
        case "function_in_text":
            delta["type"] = "response.function_call_arguments.delta"
        case "unfinished":
            events.remove(closed)
        case "no_added_status":
            del added["status"]
        case "unknown_message":
            added["type"] = item["type"] = "future"
        case "different_type":
            item["content"][0]["type"] = "reasoning_text"
        case "between":
            reason = [e for e in events if e.get("output_index") == 3]
            ordered_text(events, messages=False, reverse=False)
            offset = events.index(event(events, "content_part.done")) + 1
            events[offset:offset] = reason
            if events[-1]["response"]["output"]:
                events[-1]["response"]["output"].append(reason[-1]["item"])
        case "encrypted" | "bare":
            reason = [e for e in events if e.get("output_index") == 3]
            for e in reason[1:-1]:
                events.remove(e)
            reason[-1]["item"]["summary"] = []
            if defect == "encrypted":
                reason[-1]["item"]["encrypted_content"] = "opaque"
            if events[-1]["response"]["output"]:
                events[-1]["response"]["output"][3] = reason[-1]["item"]
        case "refusal_type" | "refusal_extra":
            part = item["content"][0]
            part["refusal"] = "declined"
            if defect == "refusal_type":
                part["type"] = "refusal"
            if events[-1]["response"]["output"]:
                events[-1]["response"]["output"][2] = item
        case "ordered" | "reverse_parts" | "reverse_messages" | "ordered_messages":
            ordered_text(
                events, messages=defect.endswith("messages"), reverse=defect.startswith("reverse")
            )
        case "absent_type":
            del item["content"][0]["type"]
        case "unknown_type":
            item["content"][0]["type"] = "unknown"
        case "part_incomplete":
            closed["part"]["status"] = "incomplete"
        case "reason_incomplete":
            summary["status"] = "incomplete"
        case "reason_jump":
            summary["summary_index"] = 1
        case "reason_conflict":
            summary["part"]["text"] = "different"
        case "reason_unknown":
            summary["type"] = "response.reasoning_huh"
        case "reason_open":
            events.remove(summary)
        case "reason_text":
            raw = text_events(3, "reasoning_text")
            last = event(events, "output_item.done", 3)
            last["item"]["content"] = [raw[-1]["part"]]
            events[events.index(last) : events.index(last)] = raw
            if events[-1]["response"]["output"]:
                events[-1]["response"]["output"][3] = last["item"]
        case "annotation" | "negative_annotation" | "missing_annotation" | "skip_annotation":
            annotation = {
                "type": "url_citation",
                "start_index": 0,
                "end_index": 2,
                "url": "https://example.org",
                "title": "ok",
            }
            e = {**delta, "type": "response.output_text.annotation.added", "annotation": annotation}
            del e["delta"], e["logprobs"]
            if defect != "missing_annotation":
                e["annotation_index"] = {
                    "annotation": 0,
                    "negative_annotation": -1,
                    "skip_annotation": 5,
                }[defect]
            events.insert(events.index(delta) + 1, e)
            for part in [item["content"][0], closed["part"]]:
                part["annotations"] = [annotation]
            if events[-1]["response"]["output"]:
                events[-1]["response"]["output"][2] = item


def lifecycle(events: list[Event], defect: str) -> None:
    response = events[-1]["response"]
    output = response["output"]
    match defect:
        case "stored":
            response["store"] = True
        case "context" | "previous":
            name = "conversation" if defect == "context" else "previous_response_id"
            for record, key in [(events[0]["response"], "first"), (response, "second")]:
                record[name] = {"id": key} if defect == "context" else key
        case "usage_limit" | "attributed":
            usage: Event = {"input_tokens": 7, "output_tokens": 1, "total_tokens": 8}
            if defect == "usage_limit":
                usage["finish_reason"] = "length"
            else:
                counts = {
                    "input_tokens": 2,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                }
                usage["attribution"] = {
                    "items": {"msg": dict(counts, content=[counts])},
                    "request_fields": {"tools": counts},
                }
                response["metadata"] = {"error": "comment"}
            response["usage"] = usage
        case "reason_status":
            response["reasoning"] = {"status": "incomplete"}
        case "text_failure":
            response["text"] = {"error": "test"}
        case "moderated" | "moderation_failure" | "filtered":
            ok = {
                "type": "moderation_result",
                "model": "test",
                "flagged": False,
                "categories": {"a": False},
                "category_scores": {"a": 0.0},
                "category_applied_input_types": {"a": ["text"]},
            }
            response["moderation"] = {
                "input": dict(ok, flagged=defect == "filtered"),
                "output": ok
                if defect != "moderation_failure"
                else {"type": "error", "code": "server_error", "message": "test"},
            }
        case "extra":
            output.append(dict(output[1], id="extra", call_id="extra"))
        case "missing":
            output.pop()
        case "missing_text":
            del output[2]
        case "extra_text":
            output.append(dict(output[2], id="extra"))
        case "switched_type":
            output[2] = {"type": "reasoning", "id": "msg", "summary": []}
        case "final_type":
            output[2]["content"][0]["type"] = "reasoning_text"
        case "double_start":
            events.insert(0, deepcopy(events[0]))
        case "no_start":
            events.pop(0)
        case "switched":
            events[1]["response"]["id"] = "other"
        case "wrong_lifecycle":
            events[1]["response"]["status"] = "completed"
        case "second_terminal":
            events.append(deepcopy(events[-1]))
        case "cut":
            events.pop()
        case "unknown":
            events.insert(-1, {"type": "response.unknown"})
        case "absent":
            del response["output"]
        case "null":
            response["output"] = None
        case "queued" | "return_queue" | "late_queue" | "queued_length":
            queued = {
                "type": "response.queued",
                "response": dict(events[0]["response"], status="queued"),
            }
            if defect in ("queued", "queued_length"):
                events[0]["response"]["status"] = "queued"
                events.insert(1, queued)
            else:
                events.insert(2 if defect == "return_queue" else -1, queued)
        case "length" | "length_truncated" | "conflicting_finish":
            events[-1]["type"] = "response.incomplete"
            response["status"] = "incomplete"
            response["incomplete_details"] = {
                "reason": "completed" if defect == "conflicting_finish" else "max_output_tokens"
            }
            if defect == "length_truncated":
                event(events, "function_call_arguments.delta", 1)["delta"] = '{"path":'
                event(events, "function_call_arguments.done", 1)["arguments"] = '{"path":'
                event(events, "output_item.done", 1)["item"]["arguments"] = '{"path":'
                if output:
                    output[1]["arguments"] = '{"path":'
    if defect.endswith(("_length", "_error")):
        where = {"created": 0, "progress": 1, "queued": 1, "final": -1}[defect.split("_")[0]]
        if defect.endswith("_error"):
            events[where]["response"]["error"] = {"code": "server_error", "message": "synthetic"}
        else:
            events[where]["response"]["incomplete_details"] = {"reason": "max_output_tokens"}


def wire(compact: bool, defect: str) -> str:
    events = group_events(compact, read=defect == "read")
    change_text(events, defect)
    change_group(events, defect)
    lifecycle(events, defect)
    if defect.startswith("live_"):
        for stage in (events[0], events[1], events[-1]):
            stage["safety_buffering"] = "no" if defect == "live_buffer" else False
        verdict = {
            "results": [{"category_flags": {"REFUSED": defect == "live_flag"}}],
            "is_blocked": defect == "live_block",
        }
        check = {"protection_type": "test", "outputs": [verdict]}
        metadata = {
            "prompt": {"omnimod": check},
            "generation": {},
            "tool_call": {},
            "tool_response": {},
        }
        events.insert(
            -1,
            {
                "type": "response.metadata",
                "response_id": "unrelated" if defect == "live_id" else "resp_2",
                "metadata": {"openai_chatgpt_moderation_metadata": metadata},
            },
        )
    for i, e in enumerate(events, start=int(defect == "one_based")):
        e["sequence_number"] = i + int(defect == "gap" and i > 2)
    if defect == "repeated_delta_number":
        events[3]["sequence_number"] = 2
    data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    if defect == "sentinel":
        return data + "data: [DONE]\n\n: keepalive\n\n"
    if defect == "after_sentinel":
        return data + "data: [DONE]\n\nevent: error\ndata: {}\n\n"
    if defect == "unterminated":
        return data + "event: error\ndata: {"
    if defect == "duplicate_sse":
        return data.replace("event: response.completed", "event: error\nevent: response.completed")
    if defect == "duplicate_key":
        return data.replace(
            '"status": "completed"', '"status":"incomplete","status":"completed"', 1
        )
    if defect == "error_event":
        return data.replace("event: response.completed", "event: error")
    return data


VALID = [
    "ok",
    "tail",
    "short",
    "queued",
    "read",
    "one_based",
    "reason_text",
    "annotation",
    "extra_identifiers",
    "sentinel",
    "obfuscation",
    "ordered",
    "ordered_messages",
    "encrypted",
    "bare",
    "moderated",
    "attributed",
    "live_metadata",
]
BAD = [
    "live_id",
    "live_block",
    "live_buffer",
    "live_flag",
    "delta",
    "incomplete",
    "snapshot",
    "name",
    "changed-id",
    "after-done",
    "double_start",
    "switched",
    "no_start",
    "wrong_lifecycle",
    "second_terminal",
    "same_slot",
    "same_item",
    "repeated_delta_number",
    "created_error",
    "created_length",
    "progress_error",
    "progress_length",
    "queued_length",
    "gap",
    "text_conflict",
    "no_status",
    "no_done",
    "cut",
    "final_error",
    "final_length",
    "absent",
    "null",
    "wrong_delta",
    "conflicting_finish",
    "length",
    "length_truncated",
    "unknown",
    "text_done",
    "part_done",
    "delta_after_text",
    "function_in_text",
    "early_completed",
    "no_added_status",
    "return_queue",
    "late_queue",
    "async",
    "bool",
    "call_id",
    "call_name",
    "duplicate_key",
    "error_event",
    "unfinished",
    "unknown_message",
    "different_type",
    "absent_type",
    "unknown_type",
    "reason_incomplete",
    "reason_jump",
    "reason_conflict",
    "reason_unknown",
    "reason_open",
    "negative_annotation",
    "missing_annotation",
    "skip_annotation",
    "error_in_item",
    "response_id",
    "extra_item_id",
    "model_change",
    "part_incomplete",
    "after_sentinel",
    "unterminated",
    "duplicate_sse",
    "refusal_type",
    "refusal_extra",
    "between",
    "reverse_messages",
    "reverse_parts",
    "nested_id",
    "external_args",
    "background",
    "reason_limit",
    "stored",
    "context",
    "previous",
    "usage_limit",
    "reason_status",
    "text_failure",
    "moderation_failure",
    "filtered",
]
FULL_ONLY = ["missing", "extra", "extra_text", "switched_type", "missing_text", "final_type"]


@pytest.mark.parametrize(
    ("compact", "defect"),
    [(c, d) for c in (True, False) for d in VALID + BAD] + [(False, d) for d in FULL_ONLY],
)
async def test_codex_validates_whole_stream(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, compact: bool, defect: str
) -> None:
    if defect == "read":
        (settings.workspace / "source").write_text("Данные из файла")
    data = wire(compact, defect)
    sent: list[list[tuple[str, str]]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        results = [
            (m["call_id"], m["output"])
            for m in json.loads(request.content)["input"]
            if m.get("type") == "function_call_output"
        ]
        sent.append(results)
        if results:
            return stream(request, compact=compact)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=data)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    await CodexProfile(settings.home / "codex.json").save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    monkeypatch.setattr(
        direct,
        "OpenAICodexProvider",
        lambda credential_source: OpenAICodexProvider(
            credential_source=credential_source, http_client=client
        ),
    )
    (job,) = await accept(
        store, "test", [Input(external_id="1", route="local", actor="owner", text="запиши")]
    )
    async with Router(settings, store) as model:
        await Engine(settings, store, model).run(job)

    valid = defect in VALID
    assert len(sent) == 1 + int(valid)
    paths = ["source", "last"] if defect == "read" else ["first", "last"] if valid else []
    assert sorted(p.name for p in settings.workspace.iterdir()) == sorted(paths)
    if defect == "read":
        assert sent[1][0][0] == "call_first" and "Данные из файла" in sent[1][0][1]
    states = [c[0] for c in await store.rows("SELECT state FROM calls")]
    assert states == (
        ["done", "done"]
        if valid
        else ["denied", "denied"]
        if defect in {"length", "length_truncated", "cut"}
        else []
    )
    status, answer = (await store.rows("SELECT status,answer FROM inbox"))[0]
    assert status == ("done" if valid else "failed")
    if valid:
        assert answer == "Ответ"


async def test_no_implicit_codex_retry_or_headers(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Secret: other")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "other")
    await CodexProfile(settings.home / "codex.json").save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    seen = []

    def limited(r: httpx2.Request) -> httpx2.Response:
        seen.append(r.headers)
        return httpx2.Response(
            429, headers={"retry-after-ms": "1"}, json={"error": {"message": "limit"}}
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(limited))

    def provider(credential_source: CodexProfile) -> OpenAICodexProvider:
        return OpenAICodexProvider(credential_source=credential_source, http_client=client)

    monkeypatch.setattr(direct, "OpenAICodexProvider", provider)
    async with Router(settings, store) as router:
        model = await router.select(None)
        with pytest.raises(Unavailable, match="частоту"):
            await model.request([ModelRequest([UserPromptPart("Вопрос")])], [])
    assert len(seen) == 1
    assert "other" not in str(dict(seen[0])) and seen[0]["authorization"] == "Bearer synthetic"


RESPONSES = count(10)


def exchange(*items: list[Event], end: str = "completed") -> str:
    """Один ответ Codex из готовых элементов, итоговый список пуст, как в живой записи."""
    info: Event = {
        **CODEX,
        "id": f"resp_{next(RESPONSES)}",
        "created_at": 1797854348,
        "object": "response",
        "model": "test",
        "output": [],
    }
    events: list[Event] = [
        {"type": "response.created", "response": dict(info, status="in_progress")}
    ]
    events += [e for item in items for e in item]
    if end == "length":
        last = dict(info, status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        events.append({"type": "response.incomplete", "response": last})
    elif end == "completed":
        events.append({"type": "response.completed", "response": dict(info, status="completed")})
    elif end == "error":
        events.append({"type": "error", "code": "server_error", "message": "x", "param": None})
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(dict(e, sequence_number=i))}\n\n"
        for i, e in enumerate(events)
    )


def blank(slot: int = 0, *, short: bool = False, parts: int = 1) -> list[Event]:
    item: Event = {
        "type": "message",
        "id": f"msg_{slot}",
        "role": "assistant",
        "status": "in_progress",
        "content": [],
    }
    part: Event = {"type": "output_text", "text": "", "annotations": []}
    events: list[Event] = [
        {"type": "response.output_item.added", "output_index": slot, "item": item}
    ]
    for index in range(parts):
        where: Event = {"item_id": item["id"], "output_index": slot, "content_index": index}
        if short:
            events.append(
                {"type": "response.output_text.delta", **where, "delta": "", "logprobs": []}
            )
        else:
            events += [
                {"type": "response.content_part.added", **where, "part": part},
                {"type": "response.output_text.done", **where, "text": "", "logprobs": []},
                {"type": "response.content_part.done", **where, "part": part},
            ]
    done = dict(item, status="completed", content=[part] * parts)
    return [*events, {"type": "response.output_item.done", "output_index": slot, "item": done}]


def decision(slot: int = 0, outcome: str = "found") -> list[Event]:
    args = json.dumps({"outcome": outcome, "reason": "Мысль", "findings": [{"body": "Ритм"}]})
    item: Event = {
        "type": "function_call",
        "id": f"fc_{slot}",
        "call_id": f"call_{slot}",
        "name": "background_result",
        "status": "completed",
        "arguments": args,
    }
    where: Event = {"item_id": item["id"], "output_index": slot}
    return [
        {
            "type": "response.output_item.added",
            "output_index": slot,
            "item": dict(item, status="in_progress", arguments=""),
        },
        {"type": "response.function_call_arguments.delta", **where, "delta": args},
        {"type": "response.function_call_arguments.done", **where, "arguments": args},
        {"type": "response.output_item.done", "output_index": slot, "item": item},
    ]


RECEIPT = exchange(decision())
REASONING: list[Event] = [
    {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {"type": "reasoning", "id": "rs", "summary": [], "encrypted_content": "x"},
    },
    {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {"type": "reasoning", "id": "rs", "summary": [], "encrypted_content": "x"},
    },
]
EMPTY = {
    "explicit": [RECEIPT, exchange(blank())],
    "short": [RECEIPT, exchange(blank(short=True))],
    "no-receipt": [exchange(blank())],
    "rejected-receipt": [exchange(decision(outcome="quiet")), exchange(blank())],
    "two-calls": [exchange(decision(), decision(1)), exchange(blank())],
    "two-parts": [RECEIPT, exchange(blank(parts=2))],
    "two-messages": [RECEIPT, exchange(blank(), blank(1))],
    "with-reasoning": [RECEIPT, exchange(REASONING, blank(1))],
    "with-call": [RECEIPT, exchange(blank(), decision(1))],
    "length": [RECEIPT, exchange(blank(), end="length")],
    "cut": [RECEIPT, exchange(blank(), end="cut")],
    "error": [RECEIPT, exchange(blank(), end="error")],
}


@pytest.mark.parametrize("case", EMPTY)
async def test_codex_empty_stop_only_closes_background_receipt(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    settings.background_model = "openai-codex:test"
    await CodexProfile(settings.home / "codex.json").save(
        OpenAICodexCredentials(access_token="synthetic", refresh_token="refresh", account_id="test")
    )
    replies = list(EMPTY[case])
    sent = 0

    def respond(request: httpx2.Request) -> httpx2.Response:
        nonlocal sent
        sent += 1
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, headers=headers, text=replies[sent - 1])

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(
        direct,
        "OpenAICodexProvider",
        lambda credential_source: OpenAICodexProvider(
            credential_source=credential_source, http_client=client
        ),
    )
    await bind(store)
    await issue(store, settings, kind="wake", rule="every 1h", body="Свободное время", job=None)
    [work] = await advance(store, START + 3600)
    async with Router(settings, store) as model:
        await Engine(settings, store, model).run_claimed(*work)

    published = case in ("explicit", "short")
    assert sent == len(replies)
    [(status,)] = await store.rows("SELECT status FROM inbox WHERE source='background'")
    assert status == ("done" if published else "failed")
    assert len(await store.rows("SELECT 1 FROM findings")) == published
    assert len(await store.rows("SELECT 1 FROM outbox")) == published

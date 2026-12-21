import json
from pathlib import Path

import httpx2
import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider

from ganesha import direct
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.direct import CodexProfile, connect
from ganesha.engine import Engine
from ganesha.inbox import Input, accept
from ganesha.tools import ReadFile


def stream(request: httpx2.Request) -> httpx2.Response:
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
        "id": "resp_1",
        "created_at": 1797854348,
        "model": body["model"],
        "output": [item],
        "status": "completed",
        "object": "response",
        "usage": {"input_tokens": 7, "output_tokens": 1, "total_tokens": 8},
    }
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "response": {**response, "status": "in_progress", "output": []},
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
            "logprobs": [],
        },
        {"type": "response.output_item.done", "item": item, "output_index": 0},
        {"type": "response.completed", "response": response},
    ]
    text = "".join(
        f"event: {e['type']}\ndata: {json.dumps(dict(e, sequence_number=i))}\n\n"
        for i, e in enumerate(events)
    )
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=text)


async def test_codex_sse_and_profile(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("CODEX_HOME", str(settings.home / "unrelated"))
    with pytest.raises(RuntimeError, match="ganesha login"):
        async with connect(settings):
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
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(stream))

    def provider(credential_source: CodexProfile) -> OpenAICodexProvider:
        return OpenAICodexProvider(credential_source=credential_source, http_client=client)

    monkeypatch.setattr(direct, "OpenAICodexProvider", provider)
    async with connect(settings) as model:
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


@pytest.mark.parametrize(
    "defect",
    [
        "",
        "tail",
        "delta",
        "incomplete",
        "snapshot",
        "name",
        "extra",
        "changed-id",
        "after-done",
        "missing",
        "double_start",
        "switched",
        "no_start",
        "wrong_lifecycle",
        "second_terminal",
        "good_progress",
        "with_message",
        "same_slot",
        "same_item",
        "extra_text",
        "switched_type",
        "missing_text",
        "repeated_delta_number",
        "created_error",
        "created_length",
        "progress_error",
        "progress_length",
        "queued_length",
    ],
)
async def test_codex_validates_whole_stream(
    settings: Settings, store: Database, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        if any(
            m.get("type") == "function_call_output" for m in json.loads(request.content)["input"]
        ):
            return stream(request)
        calls = [
            {
                "type": "function_call",
                "id": f"fc_{key}",
                "name": "write_file",
                "call_id": f"call_{key}",
                "status": "completed",
                "arguments": json.dumps({"path": key, "text": "ok"}),
            }
            for key in ("first", "last")
        ]
        response = {
            "id": "resp_2",
            "created_at": 1797854348,
            "model": "test",
            "status": "completed",
            "object": "response",
            "output": calls,
        }
        events: list[dict[str, object]] = [
            {
                "type": "response.created",
                "response": {**response, "status": "in_progress", "output": []},
            }
        ]
        if defect == "double_start":
            events.insert(
                0,
                {
                    "type": "response.created",
                    "response": {**response, "id": "other", "status": "in_progress", "output": []},
                },
            )
        if defect == "no_start":
            events.clear()
        if defect.endswith(("_length", "_error")):
            phase = {"created": "created", "progress": "in_progress", "queued": "queued"}[
                defect.split("_")[0]
            ]
            problem = (
                {"error": {"code": "server_error", "message": "synthetic"}}
                if defect.endswith("_error")
                else {"incomplete_details": {"reason": "max_output_tokens"}}
            )
            if phase == "created":
                events.clear()
            status = "queued" if phase == "queued" else "in_progress"
            events.append(
                {
                    "type": f"response.{phase}",
                    "response": {**response, "status": status, "output": [], **problem},
                }
            )
        if defect in {"switched", "wrong_lifecycle", "good_progress"}:
            events.append(
                {
                    "type": "response.in_progress",
                    "response": {
                        **response,
                        "id": "other" if defect == "switched" else "resp_2",
                        "status": "completed" if defect == "wrong_lifecycle" else "in_progress",
                        "output": [],
                    },
                }
            )
        message = {
            "type": "message",
            "id": "msg",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
        with_text = defect in {
            "with_message",
            "same_item",
            "same_slot",
            "switched_type",
            "missing_text",
        }
        if with_text:
            if defect == "same_item":
                message["id"] = calls[0]["id"]
            start_message = {**message, "status": "in_progress", "content": []}
            events.extend(
                [
                    {
                        "type": "response.output_item.added",
                        "item": start_message,
                        "output_index": 0,
                    },
                    {
                        "type": "response.output_text.delta",
                        "item_id": message["id"],
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "ok",
                        "logprobs": [],
                    },
                    {"type": "response.output_item.done", "item": message, "output_index": 0},
                ]
            )
        for i, item in enumerate(calls):
            slot = i + int(with_text and defect != "same_slot")
            start = dict(item, status="in_progress", arguments="")
            events.append(
                {"type": "response.output_item.added", "output_index": slot, "item": start}
            )
            delta = item["arguments"]
            if i:
                if defect == "delta":
                    delta = delta.replace("ok", "other")
                if defect == "tail":
                    delta = delta[:4]
                if defect == "name":
                    start["name"] = "read_file"
                if defect == "incomplete":
                    item["status"] = "incomplete"
                if defect == "changed-id":
                    start["call_id"] = "unexpected"
            change = {
                "type": "response.function_call_arguments.delta",
                "item_id": item["id"],
                "output_index": slot,
                "delta": delta,
            }
            events.append(change)
            if i and defect == "snapshot":
                events.append(
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": item["id"],
                        "output_index": slot,
                        "arguments": delta.replace("ok", "conflict"),
                    }
                )
            events.append({"type": "response.output_item.done", "output_index": slot, "item": item})
            if i and defect == "after-done":
                events.append(change)
        if with_text and defect != "same_slot":
            first = (
                {**message, "type": "reasoning", "summary": []}
                if defect == "switched_type"
                else message
            )
            response["output"] = [first, *calls]
            if defect == "missing_text":
                response["output"] = [*calls]
        if defect == "extra_text":
            response["output"] = [*calls, message]
        if defect == "extra":
            calls.append(dict(calls[-1], id="extra", call_id="extra"))
        if defect == "missing":
            calls.pop()
        events.append({"type": "response.completed", "response": response})
        if defect == "second_terminal":
            events.append(events[-1])
        data = "".join(
            f"event: {e['type']}\ndata: {json.dumps(dict(e, sequence_number=1 if defect == 'repeated_delta_number' and i == 2 else i))}\n\n"
            for i, e in enumerate(events)
        )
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
    async with connect(settings) as model:
        await Engine(settings, store, model).run(job)
    valid = defect in {"", "tail", "good_progress", "with_message"}
    assert sorted(p.name for p in settings.workspace.iterdir()) == (
        ["first", "last"] if valid else []
    )
    assert (await store.rows("SELECT status FROM inbox"))[0][0] == ("done" if valid else "failed")

"""Целостность ответа Codex до потери исходных данных в OpenAI SDK."""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from openai import AsyncStream
from openai._streaming import ServerSentEvent, SSEDecoder
from openai.types import responses as r
from openai.types.responses.response import ToolChoice
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails
from pydantic import BaseModel, Field, FiniteFloat, TypeAdapter
from pydantic_ai.exceptions import ModelRequestRejectedError
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.openai import OpenAIResponsesStreamedResponse
from pydantic_ai.models.openai_codex import OpenAICodexModel

from .json_data import json_object

type Object = dict[str, Any]

# Вложенные события следуют схеме SDK.
event_schema = TypeAdapter(Annotated[r.ResponseStreamEvent, Field(discriminator="type")])
CONTEXT_CODES = {
    "context_length_exceeded",
    "context_window_exceeded",
    "model_context_window_exceeded",
    "prompt_too_long",
    "input_too_long",
}
STAGES = {
    "response.created",
    "response.queued",
    "response.in_progress",
    "response.incomplete",
    "response.completed",
}


class AmbiguousStream(ValueError):
    """Провайдер прислал противоречивые события одного ответа."""


# Отличия Codex от схемы SDK по записи из ADR 004. Значения по умолчанию
# только для проверки. Direct получает исходные данные без подстановок.
class TokenCounts(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_write_tokens: int
    cached_tokens: int
    content: list["TokenCounts"] | None = None


class Usage(r.ResponseUsage):
    attribution: dict[str, dict[str, TokenCounts]] | None = None
    input_tokens_details: InputTokensDetails = InputTokensDetails(
        cache_write_tokens=0, cached_tokens=0
    )
    output_tokens_details: OutputTokensDetails = OutputTokensDetails(reasoning_tokens=0)


class SafetyResult(BaseModel):
    category_flags: dict[str, bool]


class SafetyOutput(BaseModel):
    results: list[SafetyResult]
    is_blocked: bool


class SafetyCheck(BaseModel):
    protection_type: str
    outputs: list[SafetyOutput]


class SafetyMetadata(BaseModel):
    openai_chatgpt_moderation_metadata: dict[
        Literal["prompt", "generation", "tool_call", "tool_response"], dict[str, SafetyCheck]
    ]

    def check(self) -> None:
        for checks in self.openai_chatgpt_moderation_metadata.values():
            for check in checks.values():
                for output in check.outputs:
                    if output.is_blocked or any(
                        any(r.category_flags.values()) for r in output.results
                    ):
                        raise AmbiguousStream


class CodexResponse(r.Response):
    frequency_penalty: FiniteFloat = 0
    presence_penalty: FiniteFloat = 0
    store: bool = False
    parallel_tool_calls: bool = False
    tool_choice: ToolChoice = "auto"
    tools: list[r.Tool] = Field(default_factory=list)
    usage: Usage | None = None

    def check(self) -> None:
        if (
            self.error is not None
            or self.background
            or self.store
            or self.conversation is not None
            or self.previous_response_id is not None
            or not self.model.strip()
            or self.status != "incomplete"
            and self.incomplete_details is not None
        ):
            raise AmbiguousStream
        if self.moderation:
            for verdict in (self.moderation.input, self.moderation.output):
                if verdict.type == "error" or verdict.flagged or any(verdict.categories.values()):
                    raise AmbiguousStream


@dataclass
class Text:
    kind: str
    explicit: bool
    fragments: list[str] = field(default_factory=list)
    annotations: list[Object] = field(default_factory=list)
    done: bool = False
    closed: bool = False

    def check(self, part: Object) -> None:
        if (
            part["type"] != self.kind
            or part["text"] != "".join(self.fragments)
            or part.get("annotations", []) != self.annotations
        ):
            raise AmbiguousStream

    def update(self, event: Object) -> None:
        action = event["type"]
        kind = "reasoning_summary_text" if self.kind == "summary_text" else self.kind
        if self.closed:
            raise AmbiguousStream
        if action in ("response.content_part.done", "response.reasoning_summary_part.done"):
            if not self.explicit or not self.done:
                raise AmbiguousStream
            self.check(event["part"])
            self.closed = True
        elif self.done:
            raise AmbiguousStream
        elif action == f"response.{kind}.delta":
            self.fragments.append(event["delta"])
        elif action == f"response.{kind}.done":
            if event["text"] != "".join(self.fragments):
                raise AmbiguousStream
            self.done = True
        elif kind == "output_text" and action == "response.output_text.annotation.added":
            if event["annotation_index"] != len(self.annotations) or not event.get("annotation"):
                raise AmbiguousStream
            self.annotations.append(event["annotation"])
        else:
            raise AmbiguousStream


@dataclass
class Item:
    start: Object
    final: Object | None = None
    args: list[str] = field(default_factory=list)
    args_done: str | None = None
    content: list[Text] = field(default_factory=list)
    summary: list[Text] = field(default_factory=list)

    def __post_init__(self) -> None:
        item = self.start
        self.check_identity(item, "in_progress")
        if item.get("content") or item.get("summary"):
            raise AmbiguousStream
        if item["type"] == "function_call":
            self.args.append(item["arguments"])

    def check_identity(self, item: Object, status: str) -> None:
        kind = item["type"]
        if (
            kind not in ("message", "function_call", "reasoning")
            or not item.get("id")
            or not item["id"].strip()
            or any(
                item.get(k) != self.start.get(k)
                for k in ("id", "type", "name", "call_id", "phase", "caller")
            )
            or (
                item.get("status") != status
                and not (kind == "reasoning" and item.get("status") is None)
            )
        ):
            raise AmbiguousStream
        if kind == "function_call" and (
            not item["call_id"].strip()
            or not item["name"].strip()
            or item.get("async")
            or item.get("namespace")
            or (item.get("caller") or {}).get("type", "direct") != "direct"
        ):
            raise AmbiguousStream

    def check_args(self, args: str) -> None:
        # В done может прийти оставшийся хвост. Следующий снимок обязан совпасть.
        if (
            not args
            or not args.startswith("".join(self.args))
            or self.args_done is not None
            and args != self.args_done
        ):
            raise AmbiguousStream

    def update(self, event: Object) -> None:
        if self.final is not None or any(
            key in event and event[key] != self.start.get(name)
            for key, name in (("item_id", "id"), ("name", "name"), ("call_id", "call_id"))
        ):
            raise AmbiguousStream
        if event["type"] == "response.output_item.done":
            self.finish(event["item"])
            return
        action = event["type"]
        if self.start["type"] == "function_call":
            if self.args_done is not None:
                raise AmbiguousStream
            if action == "response.function_call_arguments.delta":
                self.args.append(event["delta"])
            elif action == "response.function_call_arguments.done":
                self.check_args(event["arguments"])
                self.args_done = event["arguments"]
            else:
                raise AmbiguousStream
        else:
            self.text_event(event)

    def text_event(self, event: Object) -> None:
        action = event["type"]
        reason = self.start["type"] == "reasoning"
        if action in (
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_part.done",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
        ):
            if not reason:
                raise AmbiguousStream
            parts, index, kind = self.summary, event["summary_index"], "reasoning_summary_text"
            part_type = "summary_text"
        else:
            parts, index = self.content, event.get("content_index", -1)
            part_type = kind = "reasoning_text" if reason else "output_text"
        if not 0 <= index <= len(parts):
            raise AmbiguousStream
        if action in ("response.content_part.added", "response.reasoning_summary_part.added"):
            if index != len(parts):
                raise AmbiguousStream
            part = Text(part_type, explicit=True)
            part.check(event["part"])
            parts.append(part)
            return
        if index == len(parts):
            # В короткой форме между снимками элемента идут только delta.
            if action != f"response.{kind}.delta":
                raise AmbiguousStream
            parts.append(Text(part_type, explicit=False))
        parts[index].update(event)

    def finish(self, item: Object) -> None:
        self.check_identity(item, "completed")
        if item["type"] == "function_call":
            self.check_args(item["arguments"])
        for key, parts in (("content", self.content), ("summary", self.summary)):
            snapshots = item.get(key) or []
            if len(snapshots) != len(parts):
                raise AmbiguousStream
            for part, snapshot in zip(parts, snapshots, strict=True):
                if part.explicit and not part.closed:
                    raise AmbiguousStream
                part.check(snapshot)
        self.final = item


class CheckedDecoder(SSEDecoder):
    def __init__(self) -> None:
        super().__init__()
        self.number: int | None = None
        self.response_id: str | None = None
        self.model: str | None = None
        self.status = ""
        self.items: list[Item] = []
        self.ids: set[str] = set()
        self.pending = False
        self.ended = False

    async def aiter_bytes(self, iterator: AsyncIterator[bytes]) -> AsyncIterator[ServerSentEvent]:
        async for sse in super().aiter_bytes(iterator):
            yield sse
        if self.pending:
            raise AmbiguousStream

    def decode(self, line: str) -> ServerSentEvent | None:
        if line.startswith(":"):
            return None
        self.pending = bool(line)
        if line.partition(":")[0] == "event" and self._event is not None:
            raise AmbiguousStream
        sse = super().decode(line)
        if sse is None:
            return None
        if self.ended:
            raise AmbiguousStream
        if sse.data == "[DONE]" and not sse.event and self.status in ("completed", "incomplete"):
            self.ended = True
            return None
        try:
            event = json_object(sse.data)
            if sse.event and sse.event != event["type"]:
                raise AmbiguousStream
            self.accept(event)
            if event["type"] == "response.metadata":
                # Событие Codex проверено здесь. В SDK у него нет типа ответа.
                return None
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise AmbiguousStream from exc
        return sse

    def accept(self, event: Object) -> None:
        number = event["sequence_number"]
        if event["type"] == "response.failed":
            # Codex возвращает и одиночный отказ без created, model и output.
            # Данные отказа никогда не становятся ответом или группой вызовов.
            response = event["response"]
            error = response["error"]
            if (
                type(number) is int
                and number >= 0
                and (self.number is None or number == self.number + 1)
                and not self.items
                and self.status not in ("completed", "incomplete")
                and response["status"] == "failed"
                and not response.get("output")
                and (not self.response_id or response["id"] == self.response_id)
                and (not self.model or response.get("model", self.model) == self.model)
                and error["code"] in CONTEXT_CODES
            ):
                raise ModelRequestRejectedError(
                    self.model or "codex", "Отказ до начала ответа", body=error
                )
            raise AmbiguousStream
        # Нумерация с 0 или 1 однозначна, поскольку первым допускается только created.
        if (
            type(number) is not int
            or (number not in (0, 1) if self.number is None else number != self.number + 1)
            or self.status in ("completed", "incomplete")
            or event.get("status") is not None
        ):
            raise AmbiguousStream
        self.number = number
        action = event["type"]
        if action in STAGES:
            if (
                event.keys() - {"type", "sequence_number", "response", "safety_buffering"}
                or type(event.get("safety_buffering", False)) is not bool
            ):
                raise AmbiguousStream
            self.lifecycle(action, event["response"])
            return
        if self.status != "in_progress":
            raise AmbiguousStream
        if action == "response.metadata":
            if event.keys() != {"type", "sequence_number", "response_id", "metadata"} or (
                event["response_id"] != self.response_id
            ):
                raise AmbiguousStream
            SafetyMetadata.model_validate(event["metadata"], strict=True, extra="forbid").check()
            return
        # До сборки объектов SDK, где true превращается в 1, а type может
        # расходиться с фактическим классом части. Codex дополняет дельты
        # шумом для выравнивания размера. Дубли имени и ID сверяет Item.
        fields = event.copy()
        if action == "response.output_text.delta" and isinstance(
            fields.get("safety_buffering"), bool
        ):
            del fields["safety_buffering"]
        if action.endswith(".delta") and isinstance(fields.get("obfuscation"), str):
            del fields["obfuscation"]
        if action in (
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        ):
            fields.pop("name", None)
            fields.pop("call_id", None)
        event_schema.validate_python(
            fields, strict=True, extra="forbid", by_alias=True, by_name=False
        )
        index = event["output_index"]
        if action == "response.output_item.added":
            item = event["item"]
            if index != len(self.items) or item["id"] in self.ids:
                raise AmbiguousStream
            self.items.append(Item(item))
            self.ids.add(item["id"])
        elif 0 <= index < len(self.items):
            self.items[index].update(event)
        else:
            raise AmbiguousStream

    def lifecycle(self, kind: str, response: Object) -> None:
        CodexResponse.model_validate(
            response, strict=True, extra="forbid", by_alias=True, by_name=False
        ).check()
        status = response["status"]
        if kind == "response.created":
            if (
                self.response_id
                or status not in ("queued", "in_progress")
                or not response["id"].strip()
            ):
                raise AmbiguousStream
            self.response_id = response["id"]
            self.model = response["model"]
        elif (
            not self.response_id
            or response["id"] != self.response_id
            or response["model"] != self.model
            or kind != "response." + status
            or status == "queued"
            and self.status != "queued"
        ):
            raise AmbiguousStream
        self.status = status
        if status == "completed":
            snapshots = [item.final for item in self.items]
            # Codex может оставить только снимки output_item.done.
            if None in snapshots or (
                response["output"]
                and json.dumps(response["output"], sort_keys=True, allow_nan=False)
                != json.dumps(snapshots, sort_keys=True, allow_nan=False)
            ):
                raise AmbiguousStream
        elif status == "incomplete":
            # Direct использует одну таблицу для статуса и причины обрыва.
            if response["incomplete_details"]["reason"] not in (
                "max_output_tokens",
                "content_filter",
            ):
                raise AmbiguousStream
        elif response["output"]:
            raise AmbiguousStream


def projected(end: Object) -> list[tuple[Any, ...]]:
    key = end["id"]
    if end["type"] == "message":
        return [(key, part["text"]) for part in end["content"]]
    if end["type"] == "function_call":
        return [(key, end["call_id"], end["name"], end["arguments"])]
    # Direct совмещает подпись и исходные части с первым блоком summary.
    raw = [part["text"] for part in end.get("content") or []]
    signature = end.get("encrypted_content")
    summaries = [part["text"] for part in end["summary"]]
    if not summaries and (signature or raw):
        summaries.append("")
    return [
        (key, summary, signature if i == 0 else None, raw if i == 0 else [])
        for i, summary in enumerate(summaries)
    ]


class CheckedStream(OpenAIResponsesStreamedResponse):
    items: list[Item]

    def get(self) -> ModelResponse:
        response = super().get()
        if response.finish_reason not in ("stop", "tool_call"):
            return response
        # Direct создаёт TextPart по первой дельте. Если порядок изменился,
        # журнал и исполнитель не должны получить переупорядоченный ответ.
        expected: list[tuple[Any, ...]] = []
        actual: list[tuple[Any, ...]] = []
        for item in self.items:
            if (end := item.final) is None:
                raise AmbiguousStream
            expected.extend(projected(end))
        for part in response.parts:
            if isinstance(part, TextPart):
                actual.append((part.id, part.content))
            elif isinstance(part, ToolCallPart):
                actual.append((part.id, part.tool_call_id, part.tool_name, part.args))
            elif isinstance(part, ThinkingPart):
                raw = (part.provider_details or {}).get("raw_content", [])
                actual.append((part.id, part.content, part.signature, raw))
            else:
                raise AmbiguousStream
        if actual != expected and (response.parts or not self.blank(response)):
            raise AmbiguousStream
        return response

    def blank(self, response: ModelResponse) -> bool:
        """Законченный stop из одного пустого text: Direct не создаёт для него части.

        Действием это не становится. Пустой ответ по-прежнему принимает только
        turns.record после отдельной успешной квитанции фона.
        """
        end = self.items[0].final if len(self.items) == 1 else None
        return (
            response.finish_reason == "stop"
            and end is not None
            and end["type"] == "message"
            and [(p["type"], p["text"], p.get("annotations", [])) for p in end["content"]]
            == [("output_text", "", [])]
        )


class CodexModel(OpenAICodexModel):
    @property
    def _streamed_response_cls(self) -> type[OpenAIResponsesStreamedResponse]:
        return CheckedStream

    async def _process_streamed_response(
        self, response: Any, *args: Any, **kwargs: Any
    ) -> OpenAIResponsesStreamedResponse:
        if not isinstance(response, AsyncStream):
            raise AmbiguousStream
        # Отдельный декодер на HTTP-ответ до peek() в Pydantic AI 2.83.
        decoder = CheckedDecoder()
        response._decoder = decoder
        stream = await super()._process_streamed_response(response, *args, **kwargs)
        if decoder.response_id is None or not isinstance(stream, CheckedStream):
            raise AmbiguousStream
        stream.items = decoder.items
        return stream

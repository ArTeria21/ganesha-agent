"""Проверка событий до потери исходных снимков в Pydantic AI 2.83."""

from collections.abc import Iterator
from dataclasses import dataclass, field

from openai.types import responses as r
from pydantic_ai.messages import ModelResponseStreamEvent
from pydantic_ai.models.openai import OpenAIResponsesStreamedResponse
from pydantic_ai.models.openai_codex import OpenAICodexModel


class AmbiguousStream(ValueError):
    """Провайдер прислал противоречивые события одного ответа."""


@dataclass
class CheckedStream(OpenAIResponsesStreamedResponse):
    _items: list[r.ResponseOutputItem] = field(default_factory=list, init=False)
    _ids: set[str] = field(default_factory=set, init=False)
    _done: set[int] = field(default_factory=set, init=False)
    _terminal: bool = field(default=False, init=False)

    def _lifecycle(self, chunk: r.ResponseStreamEvent) -> None:
        if self._terminal or (
            self._last_sequence_number is not None
            and chunk.sequence_number <= self._last_sequence_number
        ):
            raise AmbiguousStream
        if isinstance(
            chunk, (r.ResponseCreatedEvent, r.ResponseQueuedEvent, r.ResponseInProgressEvent)
        ) and (chunk.response.error or chunk.response.incomplete_details or chunk.response.output):
            raise AmbiguousStream
        if isinstance(chunk, r.ResponseCreatedEvent):
            if (
                self.provider_response_id is not None
                or not chunk.response.id
                or chunk.response.status not in ("queued", "in_progress")
            ):
                raise AmbiguousStream
            return
        if not self.provider_response_id:
            raise AmbiguousStream
        if isinstance(
            chunk,
            (
                r.ResponseQueuedEvent,
                r.ResponseInProgressEvent,
                r.ResponseCompletedEvent,
                r.ResponseFailedEvent,
                r.ResponseIncompleteEvent,
            ),
        ):
            if (
                chunk.response.id != self.provider_response_id
                or chunk.response.status != chunk.type.removeprefix("response.")
            ):
                raise AmbiguousStream
            if not isinstance(chunk, (r.ResponseQueuedEvent, r.ResponseInProgressEvent)):
                self._terminal = True

    def _map_event(self, chunk: r.ResponseStreamEvent) -> Iterator[ModelResponseStreamEvent]:
        self._lifecycle(chunk)
        if isinstance(chunk, r.ResponseOutputItemAddedEvent):
            self._add(chunk.output_index, chunk.item)
        elif isinstance(chunk, r.ResponseOutputItemDoneEvent):
            if chunk.output_index in self._done:
                raise AmbiguousStream
            self._check_item(chunk.output_index, chunk.item)
            self._done.add(chunk.output_index)
        elif isinstance(chunk, r.ResponseCompletedEvent):
            response = chunk.response
            if (
                response.error
                or response.incomplete_details
                or len(response.output) != len(self._items)
                or len(self._done) != len(self._items)
            ):
                raise AmbiguousStream
            for index, item in enumerate(response.output):
                self._check_item(index, item)
        elif hasattr(chunk, "output_index") and hasattr(chunk, "item_id"):
            index = chunk.output_index
            if (
                index in self._done
                or not 0 <= index < len(self._items)
                or self._items[index].id != chunk.item_id
            ):
                raise AmbiguousStream
            if isinstance(
                chunk,
                (
                    r.ResponseFunctionCallArgumentsDeltaEvent,
                    r.ResponseFunctionCallArgumentsDoneEvent,
                ),
            ):
                if (
                    not isinstance(self._items[index], r.ResponseFunctionToolCall)
                    or chunk.item_id in self._finalized_function_calls
                ):
                    raise AmbiguousStream
                if isinstance(chunk, r.ResponseFunctionCallArgumentsDoneEvent):
                    self._check_args(chunk.item_id, chunk.arguments)
            elif isinstance(self._items[index], r.ResponseFunctionToolCall):
                raise AmbiguousStream
        yield from super()._map_event(chunk)

    def _add(self, index: int, item: r.ResponseOutputItem) -> None:
        if (
            index != len(self._items)
            or not item.id
            or item.id in self._ids
            or getattr(item, "status", None) in ("incomplete", "failed")
        ):
            raise AmbiguousStream
        if isinstance(item, r.ResponseFunctionToolCall) and (
            not item.call_id.strip() or item.namespace
        ):
            raise AmbiguousStream
        self._items.append(item)
        self._ids.add(item.id)

    def _check_args(self, key: str, args: str) -> None:
        # Codex может дописать хвост только в done. После done любое отличие недопустимо.
        received = "".join(self._function_call_arg_deltas[key])
        if (
            not args
            or not args.startswith(received)
            or (key in self._finalized_function_calls and received != args)
        ):
            raise AmbiguousStream

    def _check_item(self, index: int, item: r.ResponseOutputItem) -> None:
        if not 0 <= index < len(self._items) or getattr(item, "status", None) not in (
            None,
            "completed",
        ):
            raise AmbiguousStream
        start = self._items[index]
        if not item.id or (item.type, item.id) != (start.type, start.id):
            raise AmbiguousStream
        if isinstance(item, r.ResponseFunctionToolCall):
            if not isinstance(start, r.ResponseFunctionToolCall) or (
                item.call_id,
                item.name,
                item.namespace,
            ) != (start.call_id, start.name, start.namespace):
                raise AmbiguousStream
            self._check_args(item.id, item.arguments)


class CodexModel(OpenAICodexModel):
    @property
    def _streamed_response_cls(self) -> type[OpenAIResponsesStreamedResponse]:
        return CheckedStream

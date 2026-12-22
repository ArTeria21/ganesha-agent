"""Поддерживаемый профиль A2A 1.0 — JSON-RPC, только текст, без потоков и push."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from uuid import uuid4

import httpx2
from pydantic import BaseModel, ConfigDict, Field

from . import public_web
from .config import Peer
from .json_data import json_object
from .recall import text
from .tools import Rejected

CARD = "/.well-known/agent-card.json"
type Data = dict[str, Any]
type Id = Annotated[str, Field(min_length=1, max_length=512, pattern=r"^[^\x00-\x20\x7f]+$")]
ACTIVE = ("SUBMITTED", "WORKING")
INTERRUPTED = ("INPUT_REQUIRED", "AUTH_REQUIRED")
STATES = (*ACTIVE, *INTERRUPTED, "COMPLETED", "FAILED", "CANCELED", "REJECTED")


class Part(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    text: str
    mediaType: Literal["text/plain"] | None = None
    filename: str | None = None
    metadata: Data | None = None


class Message(BaseModel):
    model_config = ConfigDict(strict=True)
    messageId: Id
    taskId: Id | None = None
    contextId: Id | None = None
    role: Literal["ROLE_USER", "ROLE_AGENT"]
    parts: list[Part] = Field(min_length=1)

    def content(self) -> str:
        return "\n".join(p.text for p in self.parts)


class Status(BaseModel):
    model_config = ConfigDict(strict=True)
    state: str
    message: Message | None = None


class Artifact(BaseModel):
    model_config = ConfigDict(strict=True)
    artifactId: Id
    name: str = ""
    parts: list[Part] = Field(min_length=1)


class Task(BaseModel):
    model_config = ConfigDict(strict=True)
    id: Id
    contextId: Id
    status: Status
    artifacts: list[Artifact] = Field(default_factory=list)


@dataclass(frozen=True)
class Result:
    state: str
    body: str
    remote: str | None = None
    context: str | None = None


def parse(method: str, result: Data, remote: str | None, context: str | None) -> Result:
    if method == "SendMessage":
        if "message" in result and "task" not in result:
            message = Message.model_validate(result["message"])
            if message.role != "ROLE_AGENT" or remote or message.taskId:
                raise ValueError
            return Result("MESSAGE", message.content(), context=message.contextId)
        if "message" in result or "task" not in result:
            raise ValueError
        result = result["task"]
    task = Task.model_validate(result)
    if remote and (task.id, task.contextId) != (remote, context):
        raise ValueError
    state = task.status.state.removeprefix("TASK_STATE_")
    if state not in STATES or task.status.state != "TASK_STATE_" + state:
        raise ValueError
    note = task.status.message
    if note and (
        note.role != "ROLE_AGENT"
        or note.taskId not in (None, task.id)
        or note.contextId not in (None, task.contextId)
    ):
        raise ValueError
    if state == "AUTH_REQUIRED":
        body = "Проверьте доступ у участника A2A вне чата. Не пересылайте ключи."
    else:
        body = text(
            {
                "message": note.content() if note else "",
                "artifacts": [
                    {"id": a.artifactId, "name": a.name, "text": "\n".join(p.text for p in a.parts)}
                    for a in task.artifacts
                ],
            }
        )
    return Result(state, body, task.id, task.contextId)


def check_card(url: str, card: Data) -> None:
    interfaces = card.get("supportedInterfaces", [])
    required = card.get("securityRequirements", [])
    schemes = card.get("securitySchemes", {})
    capabilities = card.get("capabilities", {})
    if (
        not any(
            i.get("url") == url
            and i.get("protocolBinding") == "JSONRPC"
            and i.get("protocolVersion") == "1.0"
            and not i.get("tenant")
            for i in interfaces
        )
        or not any(
            len(r.get("schemes", {})) == 1
            and schemes.get(next(iter(r["schemes"])), {})
            .get("httpAuthSecurityScheme", {})
            .get("scheme", "")
            .lower()
            == "bearer"
            for r in required
        )
        or any(e.get("required") for e in capabilities.get("extensions", []))
        or "text/plain" not in card.get("defaultInputModes", [])
        or "text/plain" not in card.get("defaultOutputModes", [])
    ):
        raise Rejected(
            "Карточка участника не подтверждает этот адрес, Bearer и текстовый JSON-RPC A2A 1.0."
        )


async def exchange(site: httpx2.URL, ip: str, token: str = "", packet: Data | None = None) -> Data:
    async with httpx2.AsyncClient(
        transport=public_web.Pinned(site, ip, token),
        trust_env=False,
        follow_redirects=False,
        timeout=18,
        headers={"A2A-Version": "1.0", "Accept": "application/json"},
    ) as client:
        response = (
            await client.get(site) if packet is None else await client.post(site, json=packet)
        )
        if response.status_code in (401, 403):
            raise Rejected("Участник A2A отклонил доступ. Проверьте профиль вне чата.")
        response.raise_for_status()
        value = json_object(response.content.decode("utf-8"))
        # Запрещаем отражение ключа и непарные суррогаты до сохранения данных.
        encoded = text(value)
        encoded.encode()
        if token and "result" in value and token in encoded:
            raise ValueError
        return value


async def discover(peer: Peer) -> str:
    try:
        async with asyncio.timeout(15):
            site = httpx2.URL(peer.url)
            ip = "127.0.0.1" if site.host == "127.0.0.1" else await public_web.destination(site)
            check_card(peer.url, await exchange(site.copy_with(path=CARD), ip))
            return ip
    except Rejected:
        raise
    except Exception:  # noqa: BLE001 — не отражаем ответы внешних серверов
        raise Rejected("Не удалось проверить карточку и адрес A2A.") from None


async def rpc(
    peer: Peer,
    ip: str,
    method: str,
    remote: str | None = None,
    context: str | None = None,
    words: str = "",
    start: Callable[[str, str | None], Awaitable[None]] | None = None,
) -> Result:
    params: Data = {"id": remote}
    if method == "SendMessage":
        message: Data = {"messageId": uuid4().hex, "role": "ROLE_USER", "parts": [{"text": words}]}
        if remote:
            message.update(taskId=remote, contextId=context)
        params = {
            "message": message,
            "configuration": {"returnImmediately": True, "acceptedOutputModes": ["text/plain"]},
        }
    elif method == "GetTask":
        params["historyLength"] = 0
    packet = {"jsonrpc": "2.0", "id": uuid4().hex, "method": method, "params": params}
    if start:
        await start(method, message["messageId"] if method == "SendMessage" else None)
    async with asyncio.timeout(25):
        reply = await exchange(httpx2.URL(peer.url), ip, peer.token.get_secret_value(), packet)
    if reply.get("id") != packet["id"] or reply.get("jsonrpc") != "2.0":
        raise ValueError
    if "error" in reply:
        code = reply["error"].get("code")
        if (
            "result" not in reply
            and type(code) is int
            and code
            in (-32600, -32601, -32602, -32001, -32002, -32003, -32004, -32005, -32008, -32009)
        ):
            raise Rejected(f"Участник A2A отклонил запрос ({code}). Проверьте задачу и профиль.")
        raise ValueError
    result = reply.get("result")
    if not isinstance(result, dict):
        raise TypeError
    return parse(method, result, remote, context)

"""Один изолированный вопрос к Ganesha. Живой запуск описан в docs/research-bench.md."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import httpx2
from openai import AsyncOpenAI
from pydantic import SecretStr
from pydantic_ai.providers.openai_codex import OpenAICodexProvider

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from research_budget import Ledger, NoReservation, identifier, require

if TYPE_CHECKING:
    from ganesha.direct import Direct

type Data = dict[str, Any]
API = "gpt-5.4-mini-2026-03-17"
CODEX = "gpt-6.3-astra"
ENDPOINTS = {
    "api": "https://api.openai.com/v1/responses",
    "oauth": "https://chatgpt.com/backend-api/codex/responses",
    "search": "https://api.parallel.ai/v1/search",
    "extract": "https://api.parallel.ai/v1/extract",
}
ALLOWED = {
    "read_skill",
    "open_source",
    "search",
    "extract",
    "search_papers",
    "research_python",
    "remember_voice",
    "read_memory",
    "search_memory",
}
OUTPUT = 8192
WINDOW = 400_000
QUESTION_SECONDS = 900


def api_price(incoming: int, cached: int, outgoing: int) -> int:
    # $0.75 / 0.075 / 4.50 на миллион. Округляем вверх один раз за ответ.
    require(all(type(n) is int for n in (incoming, cached, outgoing)), "Неизвестны токены")
    require(0 <= cached <= incoming <= WINDOW and 0 <= outgoing <= OUTPUT, "Неверные токены")
    return (30 * (incoming - cached) + 3 * cached + 180 * outgoing + 39) // 40


def parallel_price(action: str, body: Data, found: int | None = None) -> int:
    if action == "search":
        maximum = body["advanced_settings"]["max_results"]
        require(type(maximum) is int and 1 <= maximum <= 20, "Слишком много результатов")
        count = maximum if found is None else found
        require(0 <= count <= maximum, "Превышено число результатов")
        base = {"fast": 1000, "basic": 5000, "advanced": 5000}[body["mode"]]
        return base + 1000 * max(0, count - 10)
    require(action == "extract" and body["mode"] == "fast", "Только Extract fast")
    require(isinstance(body["urls"], list) and 1 <= len(body["urls"]) <= 20, "Неверный пакет")
    return 1000 * len(body["urls"])


def receipt(action: str, body: Data, result: Data) -> tuple[int, Data]:
    if action == "api":
        require(result["model"] == API and result["service_tier"] == "default", "Не тот тариф")
        usage = result["usage"]
        incoming, outgoing = usage["input_tokens"], usage["output_tokens"]
        cached = usage["input_tokens_details"]["cached_tokens"]
        amount = api_price(incoming, cached, outgoing)
        require(incoming and outgoing <= body["max_output_tokens"], "Неполная квитанция")
        return amount, {"ref": result["id"], "in": incoming, "cached": cached, "out": outgoing}
    require(isinstance(result["results"], list), "Нет результатов")
    count = len(result["results"])
    return parallel_price(action, body, count), {
        "ref": result[f"{action}_id"],
        "mode": body["mode"],
        "found": count,
        "requested": len(body["urls"])
        if action == "extract"
        else body["advanced_settings"]["max_results"],
    }


class Gate:
    """Ключи получает только проверенный HTTP-адрес. SDK и Settings видят заглушки."""

    def __init__(
        self,
        ledger: Ledger,
        owner: str,
        attempt: str,
        route: str,
        keys: dict[str, str],
        wire: httpx2.AsyncBaseTransport,
    ):
        require(route in ("oauth", "api"), "Маршрут не разрешён")
        expected = {"access_token", "account_id"} if route == "oauth" else {"api"}
        require(
            set(keys) == expected | {"parallel"}
            and all(
                isinstance(k, str) and k.isascii() and k.isprintable() and k.strip()
                for k in keys.values()
            ),
            "Лишний или пустой ключ",
        )
        self.ledger, self.owner, self.attempt = ledger, identifier(owner), identifier(attempt)
        self.route, self.keys, self.wire = route, keys, wire
        self.failed = False
        self.epoch = time.monotonic()
        self.events: list[Data] = []

    def client(self, kind: str) -> httpx2.AsyncClient:
        async def send(request: httpx2.Request) -> httpx2.Response:
            require(not self.failed, "Стенд остановлен")
            return await self.send(kind, request)

        return httpx2.AsyncClient(
            transport=httpx2.MockTransport(send),
            trust_env=False,
            timeout=35 if kind == "parallel" else 120,
            follow_redirects=False,
        )

    def authorize(self, action: str, body: Data) -> tuple[int, dict[str, str]]:
        if action in ("search", "extract"):
            return parallel_price(action, body), {"x-api-key": self.keys["parallel"]}
        require(action == self.route and body["store"] is False, "Другой маршрут или хранение")
        require(
            all(t["type"] == "function" and t["name"] in ALLOWED for t in body.get("tools", [])),
            "Посторонний инструмент",
        )
        if action == "api":
            require(body["model"] == API and body["service_tier"] == "default", "Неверный тариф")
            output = body["max_output_tokens"]
            require(type(output) is int and 1 <= output <= OUTPUT, "Не ограничен ответ")
            return 2 * api_price(WINDOW, 0, output), {"authorization": "Bearer " + self.keys["api"]}
        require(body["model"] == CODEX and body["stream"] is True, "Ожидается поток Codex")
        token = self.keys["access_token"]
        claims = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "==="))
        require(claims["exp"] > time.time() + 180, "Истекает доступ Codex")
        return 0, {
            "authorization": "Bearer " + token,
            "chatgpt-account-id": self.keys["account_id"],
            "originator": "pydantic-ai",
        }

    async def admit(self, kind: str, action: str, upper: int) -> str | None:
        """Резерв выдаётся атомарно. Лимит времени запрещает только новые отправки."""
        if time.monotonic() - self.epoch >= QUESTION_SECONDS:
            self.events.append({"action": action, "rejected": "deadline"})
            self.failed = True
            raise ValueError("Срок отправки истёк")
        key = None
        booking = None
        try:
            if upper:
                booking = asyncio.create_task(
                    asyncio.to_thread(self.ledger.start, self.owner, self.attempt, kind, upper)
                )
                key = await asyncio.shield(booking)
            else:
                await asyncio.to_thread(self.ledger.ready)
        except NoReservation:
            self.events.append({"action": action, "rejected": "no_reserve"})
            raise
        except asyncio.CancelledError:
            if booking:
                await asyncio.to_thread(
                    self.ledger.settle, await booking, 0, {"ref": "cancelled_before_send"}
                )
            raise
        except Exception:
            self.failed = True
            raise
        if self.failed or time.monotonic() - self.epoch >= QUESTION_SECONDS:
            self.events.append({"action": action, "id": key, "rejected": "stopped"})
            self.failed = True
            if key:
                await asyncio.to_thread(
                    self.ledger.settle, key, 0, {"ref": "cancelled_before_send"}
                )
            raise ValueError("Стенд остановлен до отправки")
        return key

    async def send(self, kind: str, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        headers: dict[str, str] = {}
        upper = 0
        if kind == "papers":
            require(
                request.method == "GET"
                and not request.content
                and re.fullmatch(
                    r"https://(?:export\.arxiv\.org/api/query|api\.crossref\.org/works(?:/[^?]+)?)",
                    url.partition("?")[0],
                ),
                "Неизвестный научный индекс",
            )
            action = "papers"
        else:
            require(kind in (self.route, "parallel"), "Запрещён маршрут")
            allowed = ("search", "extract") if kind == "parallel" else (self.route,)
            action = next((name for name in allowed if url == ENDPOINTS[name]), "")
            require(action and request.method == "POST", "Запрещён адрес")
            body = json.loads(request.content)
            upper, headers = self.authorize(action, body)
            headers["content-type"] = "application/json"
        headers["user-agent"] = "Ganesha/0.1"
        if action == "oauth":
            headers["accept"] = "text/event-stream"
        outgoing = httpx2.Request(
            request.method,
            url,
            headers=headers,
            content=request.content,
            extensions=request.extensions,
        )
        key = await self.admit(kind, action, upper)
        event: Data = {"action": action, "id": key, "start": time.monotonic() - self.epoch}
        self.events.append(event)
        try:
            response = await self.wire.handle_async_request(outgoing)
            event["status"] = response.status_code
            event["headers_at"] = time.monotonic() - self.epoch
            if key:
                event["request_id"] = response.headers.get("x-request-id")
                try:
                    require(response.status_code == 200, "UNKNOWN — требуется сверка")
                    result = json.loads(await response.aread())
                    amount, proof = receipt(action, body, result)
                    require(0 < amount <= upper, "Нужна сверка цены")
                    await asyncio.to_thread(
                        self.ledger.settle, key, amount, proof | {"action": action}
                    )
                finally:
                    await response.aclose()
            if action == "oauth" and response.status_code != 200:
                self.failed = True
            return response
        except BaseException as exc:
            event["error"] = type(exc).__name__
            if key:
                self.failed = True
                await asyncio.to_thread(self.ledger.unknown, key)
            raise


def model(route: str, client: httpx2.AsyncClient) -> Direct:
    from ganesha.codex_stream import CodexModel
    from ganesha.direct import Direct, isolate, paid_model

    if route == "api":
        paid = paid_model("openai", API, "unused", client)
        settings = paid.settings
        if settings is None:
            raise ValueError("Не задан тариф")
        settings["service_tier"] = "default"
        return Direct("openai:" + API, paid, max_tokens=OUTPUT)
    # Готовый клиент исключает credential_source, чтение профиля CLI и refresh при 401.
    sdk = isolate(
        AsyncOpenAI(
            api_key="unused",
            http_client=client,
            max_retries=0,
            base_url=ENDPOINTS["oauth"].removesuffix("/responses"),
        )
    )
    provider = OpenAICodexProvider(openai_client=sdk)
    return Direct("openai-codex:" + CODEX, CodexModel(CODEX, provider=provider), stream=True)


async def question(gate: Gate, folder: Path, text: str, voice: bytes = b"") -> Data:
    from ganesha import media, parallel, research, skills
    from ganesha.config import Settings
    from ganesha.db import Database
    from ganesha.engine import Engine
    from ganesha.formatting import formatted
    from ganesha.inbox import Input, accept
    from ganesha.recall import ReadMemory, SearchMemory
    from ganesha.tools import Tool

    require(bool(text.strip()) != bool(voice), "Нужны текст или запись")
    require(not voice or gate.route == "oauth", "Платный голос не разрешён")
    async with gate.client(gate.route) as client:
        direct = model(gate.route, client)
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]  # pydantic-settings
            home=folder / "app",
            model=direct.name,
            max_tokens=OUTPUT,
            parallel_api_key=SecretStr("unused"),
            voice_mode="native" if voice else "off",
            native_audio_models=direct.name if voice else "",
            timezone="UTC",
        )
        settings.langfuse_enabled = False
        await asyncio.to_thread(settings.prepare)
        enabled: tuple[type[Tool], ...] = (
            *research.tools(settings),
            skills.ReadSkill,
            ReadMemory,
            SearchMemory,
        )
        if voice:
            enabled = (*enabled, media.RememberVoice)
        tools = tuple(t for t in enabled if t.name in ALLOWED)
        item = Input(
            external_id="1",
            route="telegram:1:2:0",
            actor="owner",
            text=text,
            sent_at=int(time.time()),
        )

        async def download(name: str, size: int | None) -> bytes:
            require(name == "sample" and size == len(voice), "Чужая запись")
            return voice

        async with Database(settings.database, create=True) as db:
            (job,) = await accept(db, "telegram:1", [item])
            if voice:
                await db.execute(
                    "INSERT INTO media(job,kind,file_id,size) VALUES (?,'voice','sample',?)",
                    job,
                    len(voice),
                )
            engine = Engine(settings, db, direct, tools, download=download if voice else None)
            with ExitStack() as stubs:
                stubs.enter_context(
                    patch.object(parallel, "transport", lambda: gate.client("parallel"))
                )
                if any(t.name == "search_papers" for t in tools):
                    papers = importlib.import_module("ganesha.papers")
                    stubs.enter_context(
                        patch.object(papers, "transport", lambda: gate.client("papers"))
                    )
                gate.epoch = time.monotonic()
                await engine.run(job)
                elapsed = time.monotonic() - gate.epoch
            (row,) = await db.rows("SELECT status,answer FROM inbox WHERE id=?", job)
            steps = await db.rows("SELECT turn,ordinal,name,state FROM calls ORDER BY turn,ordinal")
            return {
                "status": row["status"],
                "seconds": elapsed,
                "model": direct.name,
                "calls": [dict(step) for step in steps],
                "telegram": list(formatted(row["answer"] or "")),
            }


def version(revision: str, folder: Path) -> None:
    """Берём именно проверенный коммит. Не используем импорт из текущего editable-проекта."""
    require(re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", revision), "Нужен полный SHA")
    process = subprocess.run(
        ["git", "archive", "--format=tar", revision, "src/ganesha"],
        check=True,
        stdout=subprocess.PIPE,
    )
    with tarfile.open(fileobj=BytesIO(process.stdout)) as code:
        require(code.pax_headers.get("comment") == revision, "Другой коммит")
        require(all(f.isfile() or f.isdir() for f in code), "Ссылки или специальные файлы")
        code.extractall(folder, filter="data")
    require("ganesha" not in sys.modules, "Ganesha уже загружен")
    sys.path.insert(0, str(folder / "src"))
    package = importlib.import_module("ganesha")
    require(
        package.__file__ and Path(package.__file__).parent == folder / "src/ganesha",
        "Другой исходный код",
    )


async def live(ledger: Ledger, owner: str, attempt: str, revision: str, route: str) -> None:
    folder = ledger.file.parent / identifier(attempt)
    folder.mkdir(mode=0o700)
    packet = json.load(sys.stdin)
    require(set(packet) in ({"text", "keys"}, {"voice", "keys"}), "Неверные поля запуска")
    text = packet.get("text", "")
    voice = base64.b64decode(packet.get("voice", ""), validate=True)
    result: Data = {
        "version": revision,
        "route": route,
        "status": "failed",
        "input_sha256": sha256(voice or text.encode()).hexdigest(),
    }
    async with httpx2.AsyncHTTPTransport(retries=0, trust_env=False) as wire:
        gate = Gate(ledger, owner, attempt, route, packet["keys"], wire)
        try:
            result.update(await question(gate, folder, text, voice))
        finally:
            result.update(events=gate.events, blocked=gate.failed)
            await asyncio.to_thread(
                (folder / "summary.json").write_text, json.dumps(result, ensure_ascii=False)
            )
    require(not gate.failed and result["status"] == "done", "Проверьте журнал попытки")


def main() -> None:
    require(sys.flags.isolated and sys.flags.dont_write_bytecode, "Нужны -I -B")
    _, flag, root, owner, attempt, revision, route = sys.argv
    require(flag == "--live", "Живой запуск выключен")
    os.umask(0o077)
    ledger = Ledger(Path(root))
    ledger.ready()
    with TemporaryDirectory(dir=root) as temp:
        os.environ.clear()
        os.environ.update(
            HOME=temp, TMPDIR=temp, PATH=os.defpath + ":/opt/homebrew/bin:/usr/local/bin"
        )
        version(revision, Path(temp))
        os.chdir(temp)
        asyncio.run(live(ledger, owner, attempt, revision, route))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 — не выводить токен из ошибки SDK или ввода
        sys.exit(f"Проверка прервана ({type(exc).__name__}). Сверьте реестр до повтора.")

"""Поток JSON по stdio. Один читатель сохраняет уведомления до ответа на запрос."""

import asyncio
import json
import os
import re
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import limits
from .config import Settings
from .db import Database
from .files import atomic_write
from .installation import private_bytes
from .json_data import json_object
from .tools import Rejected, stop_process


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


async def occupied(store: Database) -> bool:
    rows = await store.rows(
        "SELECT pid FROM coding WHERE state IN ('starting','running','check') AND pid IS NOT NULL"
    )
    return any(alive(row[0]) for row in rows)


class Refused(ValueError):
    pass


@dataclass(frozen=True)
class EvolutionLogin:
    """Одноразовая копия входа. Есть только у процесса внутри isolation.improvement."""

    saved: Path
    copy: Path
    digest: str

    @classmethod
    def issue(cls, saved: Path, copy: Path) -> "EvolutionLogin":
        data = private_bytes(saved)
        copy.parent.mkdir(mode=0o700)
        atomic_write(copy, data)
        return cls(saved, copy, sha256(data).hexdigest())

    def save(self) -> None:
        try:
            current = private_bytes(self.saved)
            if sha256(current).hexdigest() != self.digest:
                raise ValueError
            data = private_bytes(self.copy)
            if data != current:
                json_object(data.decode())
                atomic_write(self.saved, data, previous=self.digest)
        except (OSError, TypeError, ValueError):
            raise Rejected(
                "Вход Codex для самосовершенствования сменился или не сохранён, запуск отменён. "
                "Повторите поручение, при новом отказе войдите заново по docs/operations.md."
            ) from None


class AppServer:
    def __init__(
        self,
        process: asyncio.subprocess.Process,
        *,
        pi: bool = False,
        login: EvolutionLogin | None = None,
    ):
        self.process = process
        self.pi = pi
        self.login = login
        self.sequence = 0
        self.events: deque[dict[str, Any]] = deque()
        self.warnings = 0

    async def send(self, body: dict[str, Any]) -> None:
        channel = self.process.stdin
        assert channel
        channel.write(json.dumps(body).encode() + b"\n")
        async with asyncio.timeout(5):
            await channel.drain()

    async def read(self) -> dict[str, Any]:
        channel = self.process.stdout
        assert channel
        line = await channel.readline()
        if not line:
            raise OSError("CLI остановлен")
        return json_object(line.decode())

    async def event(self) -> dict[str, Any]:
        return self.events.popleft() if self.events else await self.read()

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.sequence += 1
        key: str | int = str(self.sequence) if self.pi else self.sequence
        request = {"type": method, **params} if self.pi else {"method": method, "params": params}
        await self.send({"id": key, **request})
        amount = 0
        async with asyncio.timeout(15):
            while True:
                result = await self.read()
                response = (
                    result.get("type") == "response"
                    if self.pi
                    else ("id" in result and "method" not in result)
                )
                if not response:
                    amount += len(str(result))
                    if len(self.events) >= 1024 or amount > 8 << 20:
                        raise ValueError("Переполнение очереди CLI")
                    self.events.append(result)
                    continue
                if result.get("id") != key:
                    raise ValueError("Нарушена последовательность ответов CLI")
                if self.pi:
                    if result.get("command") != method or not result.get("success"):
                        raise Refused(method)
                    data = result.get("data") or {}
                else:
                    if "error" in result:
                        raise Refused(method)
                    data = result.get("result")
                if not isinstance(data, dict):
                    raise TypeError("Неверный формат ответа CLI")
                return dict(data)

    async def account(self) -> dict[str, Any]:
        """Вызывать до передачи задания. Потом копию входа могут изменить команды Codex."""
        if not self.login:
            return await self.call("account/read", {"refreshToken": False})
        try:
            return await self.call("account/read", {"refreshToken": True})
        finally:
            # Codex мог обновить вход и до ошибки. Прежний после этого может не действовать.
            await asyncio.to_thread(self.login.save)

    async def drain_errors(self) -> None:
        channel = self.process.stderr
        assert channel
        # В диагностике CLI могут быть приватные данные. Сохраняем только объём.
        while chunk := await channel.read(8192):
            self.warnings += len(chunk)


def environment(settings: Settings, runner: str) -> dict[str, str]:
    # Обычные сеансы Codex содержат проекты владельца. У самосовершенствования свой профиль.
    profile = settings.home / ("evolution-cli/codex" if runner == "evolution" else runner + "-cli")
    home = settings.home / "cli-home"
    for folder in (profile, home):
        folder.mkdir(mode=0o700, exist_ok=True)
        if folder.is_symlink() or folder.stat().st_mode & 0o077:
            raise PermissionError("Профиль CLI должен быть отдельным приватным каталогом")
    env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(home), "LANG": "C.UTF-8"}
    if runner == "pi":
        env.update(PI_CODING_AGENT_DIR=str(profile), PI_OFFLINE="1")
    else:
        env["CODEX_HOME"] = str(profile)
    return env


async def version(settings: Settings, runner: str) -> str:
    env = await asyncio.to_thread(environment, settings, runner)
    program = settings.codex_cli if runner == "codex" else settings.pi_cli
    proc = await asyncio.create_subprocess_exec(
        program,
        "--version",
        env=env,
        cwd=env["HOME"],
        stdin=-3,
        stdout=-1,
        stderr=-3,
        limit=4096,
        start_new_session=True,
    )
    try:
        assert proc.stdout
        async with asyncio.timeout(8):
            line = await proc.stdout.readline()
            match = re.search(rb"\b\d+\.\d+\.\d+\b", line)
            if not match or await proc.wait():
                raise Rejected("Не удалось проверить версию CLI.")
            return match[0].decode("ascii")
    finally:
        if proc.returncode is None:
            await stop_process(proc)


@asynccontextmanager
async def channel(
    settings: Settings, runner: str, args: list[str], cwd: Path | None
) -> AsyncIterator[AppServer]:
    from .isolation import improvement, workspace

    env = await asyncio.to_thread(environment, settings, runner)
    program = settings.pi_cli if runner == "pi" else settings.codex_cli
    prefix = []
    login = None
    if runner == "evolution":
        if cwd is None:
            raise Rejected("Нужна отдельная папка самосовершенствования.")
        prefix = await asyncio.to_thread(improvement, settings.home, cwd, program)
        # Предел общий для Codex и всего, что он запустит, включая тесты.
        prefix = limits.limited(prefix)
        saved, copy = Path(env["CODEX_HOME"], "auth.json"), cwd / "home/.codex/auth.json"
        login = await asyncio.to_thread(EvolutionLogin.issue, saved, copy)
        env["CODEX_HOME"] = str(copy.parent)
    elif cwd and (settings._managed or settings._build):
        prefix = await asyncio.to_thread(
            workspace, settings.home, cwd, runner=runner, executable=program
        )
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *prefix,
            program,
            *args,
            cwd=cwd or env["CODEX_HOME"],
            env=env,
            limit=4 << 20,
            stdin=-1,
            stdout=-1,
            stderr=-1,
            start_new_session=True,
        )
    )
    try:
        process = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        await stop_process(await spawn)
        raise
    client = AppServer(process, pi=runner == "pi", login=login)
    drain = asyncio.create_task(client.drain_errors())
    try:
        if runner == "evolution":
            await limits.entered(process)
        yield client
    finally:

        async def shutdown() -> None:
            try:
                if process.stdin:
                    process.stdin.close()
                with suppress(TimeoutError):
                    async with asyncio.timeout(5):
                        await process.wait()
                await stop_process(process)
            finally:
                drain.cancel()
                await asyncio.gather(drain, return_exceptions=True)

        cleanup = asyncio.create_task(shutdown())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise


@asynccontextmanager
async def app_server(
    settings: Settings, cwd: Path | None = None, runner: str = "codex"
) -> AsyncIterator[AppServer]:
    args = [
        "app-server",
        "--stdio",
        "-c",
        'cli_auth_credentials_store="file"',
        "-c",
        "check_for_update_on_startup=false",
    ]
    with limits.heavy() if runner == "evolution" else nullcontext():
        async with channel(settings, runner, args, cwd) as client:
            async with asyncio.timeout(10):
                params: dict[str, Any] = {"clientInfo": {"name": "ganesha", "version": "0.1.0"}}
                if cwd:
                    params["capabilities"] = {"experimentalApi": True}
                await client.call("initialize", params)
                await client.send({"method": "initialized", "params": {}})
            yield client


async def device_login(settings: Settings) -> bool:
    """Только внутри личного терминала. Одноразовый код рисует сам клиент."""
    env = await asyncio.to_thread(environment, settings, "codex")
    proc = await asyncio.create_subprocess_exec(
        settings.codex_cli,
        "login",
        "-c",
        'cli_auth_credentials_store="file"',
        "-c",
        "check_for_update_on_startup=false",
        "--device-auth",
        env=env,
        cwd=env["CODEX_HOME"],
        start_new_session=True,
    )
    try:
        async with asyncio.timeout(920):
            if await proc.wait():
                return False
    finally:
        if proc.returncode is None:
            await stop_process(proc)
    async with app_server(settings) as server:
        info = await server.call("account/read", {"refreshToken": False})
        return (info.get("account") or {}).get("type") == "chatgpt"

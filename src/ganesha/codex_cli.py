"""Codex app-server в выделенном профиле. Доступ Direct здесь не используется."""

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .config import Settings
from .json_data import json_object
from .tools import stop_process


class AppServer:
    def __init__(self, process: asyncio.subprocess.Process):
        self.process = process
        self.sequence = 0

    async def send(self, body: dict[str, Any]) -> None:
        channel = self.process.stdin
        assert channel
        channel.write(json.dumps(body).encode() + b"\n")
        await channel.drain()

    async def read(self) -> dict[str, Any]:
        channel = self.process.stdout
        assert channel
        line = await channel.readline()
        if not line:
            raise OSError("Codex CLI остановлен")
        return json_object(line.decode())

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.sequence += 1
        await self.send({"method": method, "id": self.sequence, "params": params})
        while True:
            result = await self.read()
            if "id" not in result:
                continue
            if result["id"] != self.sequence or not isinstance(result.get("result"), dict):
                raise ValueError(f"Codex CLI отклонил {method}")
            return dict(result["result"])


@asynccontextmanager
async def app_server(settings: Settings, cwd: Path | None = None) -> AsyncIterator[AppServer]:
    profile = settings.home / "codex-cli"

    def prepare() -> None:
        profile.mkdir(mode=0o700, exist_ok=True)
        if profile.is_symlink() or profile.stat().st_mode & 0o077:
            raise PermissionError("Профиль CLI должен быть отдельным приватным каталогом")

    await asyncio.to_thread(prepare)
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(Path.home()),
        "CODEX_HOME": str(profile),
    }
    process = await asyncio.create_subprocess_exec(
        settings.codex_cli,
        "app-server",
        "--stdio",
        "-c",
        'cli_auth_credentials_store="file"',
        "-c",
        "check_for_update_on_startup=false",
        cwd=cwd or profile,
        env=env,
        limit=4 << 20,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    client = AppServer(process)
    try:
        async with asyncio.timeout(10):
            await client.call("initialize", {"clientInfo": {"name": "ganesha", "version": "0.1.0"}})
            await client.send({"method": "initialized", "params": {}})
        yield client
    finally:
        if process.stdin:
            process.stdin.close()
        if process.returncode is None:
            await stop_process(process)

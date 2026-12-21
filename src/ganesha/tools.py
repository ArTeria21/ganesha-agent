import asyncio
import json
import os
import signal
import sys
import unicodedata
from abc import ABC, abstractmethod
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.tools import ToolDefinition

from .config import Settings
from .db import Database
from .files import atomic_write
from .inbox import Input

OUTPUT_LIMIT = 65536


@dataclass(frozen=True)
class Context:
    settings: Settings
    store: Database
    job: int
    message: Input


class ToolFailure(Exception):
    """Известная ошибка с безопасным сообщением для модели."""


class Rejected(ToolFailure):
    """Проверка отклонила действие до изменения среды. Текст безопасен для модели."""


class Tool(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: ClassVar[str]
    effect: ClassVar[Literal["read", "write"]] = "write"

    @classmethod
    def definition(cls) -> ToolDefinition:
        return ToolDefinition(
            name=cls.name, description=cls.__doc__, parameters_json_schema=cls.model_json_schema()
        )

    def action_key(self, settings: Settings) -> str:
        data = json.dumps([self.name, self.model_dump(mode="json")], sort_keys=True)
        return sha256(data.encode()).hexdigest()

    @abstractmethod
    async def execute(self, ctx: Context) -> str: ...


def project_path(settings: Settings, name: str) -> Path:
    raw = Path(name).expanduser()
    root = settings.workspace.resolve()
    path = (root / raw).resolve()
    if not raw.is_absolute() and not path.is_relative_to(root):
        raise PermissionError("Выход за workspace требует абсолютного пути проекта")
    if any(
        part.casefold().startswith(".env")
        or part.casefold() in {".ssh", ".gnupg", ".aws", ".codex"}
        for part in path.parts
    ):
        raise PermissionError("Служебные файлы и профили недоступны")
    # resolve() не исправляет регистр имён на нечувствительных к нему дисках.
    release = Path(__file__).resolve().parents[1]
    for parent in (path, *path.parents):
        if not parent.exists():
            continue
        if parent.samefile(root):
            break
        if parent.samefile(settings.home) or parent.samefile(release):
            raise PermissionError("Служебные файлы и профили недоступны")
    if path.is_file() and path.stat().st_nlink > 1:
        raise PermissionError("Жёсткая ссылка не гарантирует отдельный файл")
    return path


def path_key(settings: Settings, name: str) -> str:
    path = str((settings.workspace / Path(name).expanduser()).resolve())
    return unicodedata.normalize("NFC", path).casefold() if sys.platform == "darwin" else path


class ReadFile(Tool):
    """Прочитать текстовый файл в workspace или по абсолютному пути проекта. Вернуть SHA-256 для правки."""

    name = "read_file"
    effect: ClassVar[Literal["read", "write"]] = "read"
    path: str = Field(min_length=1)

    async def execute(self, ctx: Context) -> str:
        def read() -> str:
            path = project_path(ctx.settings, self.path)
            if not path.is_file():
                raise FileNotFoundError
            with path.open("rb") as f:
                data = f.read(OUTPUT_LIMIT + 1)
            if len(data) > OUTPUT_LIMIT:
                return "Файл больше 64 КиБ. Выберите нужный фрагмент через shell."
            return f"{path} · sha256={sha256(data).hexdigest()}\n{data.decode()}"

        return await asyncio.to_thread(read)


class WriteFile(Tool):
    """Создать текстовый файл. Для изменения существующего передать previous из read_file."""

    name = "write_file"
    path: str = Field(min_length=1)
    text: str
    previous: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    def action_key(self, settings: Settings) -> str:
        return sha256(
            json.dumps([self.name, path_key(settings, self.path), self.text]).encode()
        ).hexdigest()

    async def execute(self, ctx: Context) -> str:
        def write() -> str:
            path = project_path(ctx.settings, self.path)
            data = self.text.encode()
            if self.previous is None:
                path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, data, previous=self.previous)
            return f"Записан {path} · sha256={sha256(data).hexdigest()}"

        try:
            task = asyncio.create_task(asyncio.to_thread(write))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                # Поток нельзя оборвать. До освобождения маршрута дождаться его результата.
                return await task
        except (
            FileExistsError,
            FileNotFoundError,
            NotADirectoryError,
            PermissionError,
            ValueError,
        ) as exc:
            raise Rejected(
                f"Запись отклонена ({type(exc).__name__}). Проверьте путь и версию."
            ) from exc


async def stop_process(process: asyncio.subprocess.Process) -> None:
    """Завершить также потомков, удерживающих каналы уже вышедшего родителя."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
        await asyncio.sleep(0.1)
        os.killpg(process.pid, signal.SIGKILL)
    async with asyncio.timeout(3):
        if process.stdout is not None:
            while await process.stdout.read(65536):
                pass
        await process.wait()


class Shell(Tool):
    """Запустить локальную команду в workspace либо выбранном проекте. Не использовать для почты, отправок, календаря, изменения релиза или доступа к секретам."""

    name = "shell"
    command: str = Field(min_length=1)
    cwd: str = "."
    timeout: int = Field(default=60, ge=1, le=600)

    def action_key(self, settings: Settings) -> str:
        return sha256(
            json.dumps([self.name, path_key(settings, self.cwd), self.command]).encode()
        ).hexdigest()

    async def execute(self, ctx: Context) -> str:
        try:
            cwd = await asyncio.to_thread(project_path, ctx.settings, self.cwd)
        except PermissionError as exc:
            raise Rejected("Недопустимый рабочий каталог") from exc
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                "/bin/sh",
                "-c",
                self.command,
                cwd=cwd,
                env={
                    "PATH": os.environ.get("PATH", os.defpath),
                    "HOME": str(ctx.settings.workspace),
                    "LANG": "C.UTF-8",
                },
                start_new_session=True,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        )
        try:
            process = await asyncio.shield(spawn)
        except (FileNotFoundError, NotADirectoryError, PermissionError, ValueError) as exc:
            raise Rejected(
                f"Команда не запущена ({type(exc).__name__}). Проверьте рабочую папку."
            ) from exc
        except asyncio.CancelledError:
            await stop_process(await spawn)
            raise
        assert process.stdout is not None
        output = bytearray()
        truncated = False
        try:
            async with asyncio.timeout(self.timeout):
                while block := await process.stdout.read(8192):
                    remaining = OUTPUT_LIMIT - len(output)
                    output.extend(block[:remaining])
                    truncated |= len(block) > remaining
                code = await process.wait()
                result = f"exit={code}\n{output.decode(errors='replace')}"
                if truncated:
                    result += "\n[Вывод усечён до 64 КиБ]"
                if code:
                    raise ToolFailure(result)
                return result
        finally:
            cleanup = asyncio.create_task(stop_process(process))
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise


LOCAL_TOOLS = (ReadFile, WriteFile, Shell)

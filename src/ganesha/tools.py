import asyncio
import errno
import json
import os
import signal
import sqlite3
import sys
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.tools import ToolDefinition

from .config import Settings
from .db import Database
from .files import atomic_write, read_regular
from .inbox import Input

OUTPUT_LIMIT = 65536
# Код выхода конвейера берётся у упавшей команды, а не у последней.
BASH = ("/bin/bash", "-o", "pipefail", "-c")


@dataclass(frozen=True)
class Context:
    settings: Settings
    store: Database
    job: int
    message: Input
    turn: int | None = None
    ordinal: int | None = None
    on_success: list[Callable[[sqlite3.Connection], None]] | None = None
    review: Callable[[str, str], Awaitable[str]] | None = None


class ToolFailure(Exception):
    """Известная ошибка с безопасным сообщением для модели."""


class Rejected(ToolFailure):
    """Проверка отклонила действие до изменения среды. Текст безопасен для модели."""


@dataclass(frozen=True)
class FileSource:
    requested: str
    path: Path | None = None
    target: str | None = None


def bind_source(settings: Settings, name: str) -> FileSource:
    """Фиксируем имя и цель один раз, до проверки остальных аргументов инструмента."""
    raw = Path(name)
    try:
        expanded = raw.expanduser()
        raw = settings.workspace / expanded
        # Даже абсолютный путь может проходить через ссылку на workspace.
        path = (settings.project_root() / expanded).resolve()
        return FileSource(source_key(raw), path, source_key(path))
    except (OSError, ValueError, RuntimeError):
        return FileSource(normalized(raw))


class Tool(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: ClassVar[str]
    file_parameter: ClassVar[str | None] = None
    serialize: ClassVar[bool] = True
    _source: FileSource | None = None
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


class TransactionTool(Tool):
    """Изменить только локальную базу. Движок фиксирует изменение вместе с результатом."""

    @abstractmethod
    def apply(self, db: sqlite3.Connection, ctx: Context) -> str: ...

    async def execute(self, ctx: Context) -> str:
        return await ctx.store.run(lambda db: self.apply(db, ctx))


def project_path(settings: Settings, name: str, *, source: FileSource | None = None) -> Path:
    raw = Path(name).expanduser()
    root = settings.project_root()
    path = source.path if source else (root / raw).resolve()
    if path is None:
        raise PermissionError("Не удалось проверить источник")
    if not raw.is_absolute() and not path.is_relative_to(root):
        raise PermissionError("Выход за workspace требует абсолютного пути проекта")
    if any(
        part.casefold().startswith(".env")
        or part.casefold() in {".ssh", ".gnupg", ".aws", ".codex"}
        for part in path.parts
    ):
        raise PermissionError("Служебные файлы и профили недоступны")
    if settings._managed or settings._build:
        from .launcher import unit_folder

        protected = (
            unit_folder().resolve(),
            (Path.home() / ".local/share/systemd").resolve(),
            (Path.home() / ".local/bin").resolve(),
            Path(sys.base_prefix).resolve(),
            Path("/usr"),
            Path("/bin").resolve(),
            Path("/run/user"),
            Path("/etc/systemd"),
        )
        if any(path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
            raise PermissionError("Управление службой доступно только владельцу")
    # resolve() не исправляет регистр имён на нечувствительных к нему дисках.
    release = Path(__file__).resolve().parents[1]
    for parent in (path, *path.parents):
        if not parent.exists():
            continue
        if parent.samefile(root):
            break
        if parent.samefile(settings.home) or parent.samefile(release):
            raise PermissionError("Служебные файлы и профили недоступны")
        if (parent / "state" / "ganesha.sqlite3").is_file() and not path.is_relative_to(
            parent / "workspace"
        ):
            raise PermissionError("Служебные файлы другой установки недоступны")
    if path.is_file() and path.stat().st_nlink > 1:
        raise PermissionError("Жёсткая ссылка не гарантирует отдельный файл")
    return path


def normalized(path: Path) -> str:
    return unicodedata.normalize("NFC", str(path)) if sys.platform == "darwin" else str(path)


def folded(name: str) -> str:
    # Только прежний том определяет, можно ли игнорировать регистр при сверке.
    return "i:" + name.casefold()


def insensitive(path: Path) -> bool:
    if sys.platform == "darwin":
        for directory in path.parents:
            try:
                # Darwin sys/unistd.h, _PC_CASE_SENSITIVE. В Python нет именованной константы.
                return os.pathconf(directory, 11) == 0
            except OSError:
                continue  # После удаления папки смотрим ближайшего доступного родителя.
    return False


def source_key(path: Path) -> str:
    name = normalized(path)
    return folded(name) if insensitive(path) else name


def path_key(settings: Settings, name: str) -> str:
    # Формат ключа журнала с версии 2. Смена формата может повторить уже начатое действие.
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
            data = read_regular(path, OUTPUT_LIMIT)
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
    """Выполнить команду Bash. cwd — путь в workspace или абсолютный путь проекта. Вызовы независимы, фоновые процессы завершаются с ними. Для долгой команды увеличить timeout, после него исход неизвестен."""

    name = "shell"
    command: str = Field(min_length=1)
    cwd: str = "."
    timeout: int = Field(default=180, ge=1, le=600)

    def action_key(self, settings: Settings) -> str:
        return sha256(
            json.dumps([self.name, path_key(settings, self.cwd), self.command]).encode()
        ).hexdigest()

    def prepare(self, settings: Settings) -> tuple[Path, dict[str, str], list[str]]:
        """Рабочая папка, окружение и префикс изоляции. Здесь ещё ничего не запущено."""
        env = settings.shell_environment()
        if settings.local_shell:
            # С правами пользователя команда сама доходит до любой папки, проверка cwd лишняя.
            path = settings.project_root() / Path(self.cwd).expanduser()
            return path.resolve(strict=True), env, []
        cwd = project_path(settings, self.cwd)
        if not settings.shell_isolated:
            return cwd, env, []
        from .isolation import workspace

        return cwd, env, workspace(settings.home, cwd)

    async def execute(self, ctx: Context) -> str:
        try:
            cwd, env, prefix = await asyncio.to_thread(self.prepare, ctx.settings)
        except (OSError, RuntimeError, ValueError) as exc:
            raise Rejected(f"Команда не запущена. {exc}") from exc
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *prefix,
                *BASH,
                self.command,
                cwd=cwd,
                env=env,
                start_new_session=True,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        )
        try:
            process = await asyncio.shield(spawn)
        except (OSError, ValueError) as exc:
            # Отказ chdir и exec приходит с именем файла, отказ fork — как EAGAIN.
            # Другую ошибку asyncio может вернуть уже после запуска, её исход неизвестен.
            if isinstance(exc, OSError) and not (exc.filename or exc.errno == errno.EAGAIN):
                raise
            raise Rejected(f"Команда не запущена. {exc}") from exc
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

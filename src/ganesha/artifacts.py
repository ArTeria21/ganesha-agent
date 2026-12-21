"""Неизменяемые версии файлов. Адаптер доставки получает проверенные байты."""

import asyncio
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from .files import atomic_write, read_regular
from .tools import Context, Tool, ToolFailure, project_path

MAX_DOCUMENT = 50_000_000


class Artifact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(min_length=1, pattern=r"^[^/\\\x00-\x1f\x7f]+$")
    digest: str = Field(pattern="^[0-9a-f]{64}$")
    size: int = Field(gt=0, le=MAX_DOCUMENT)
    status: Literal["prepared"] = "prepared"

    def load(self, state: Path) -> bytes:
        folder = state.resolve(strict=True) / "objects"
        data = read_regular(folder / self.digest, self.size, object_store=True)
        if len(data) != self.size or sha256(data).hexdigest() != self.digest:
            raise ValueError("Версия файла не совпадает")
        return data


def describe(name: str, data: bytes) -> Artifact:
    return Artifact(name=name, digest=sha256(data).hexdigest(), size=len(data))


def document_info(kind: str, body: str) -> Artifact:
    if kind == "answer":
        return describe("Ответ Ganesha.txt", body.encode())
    return Artifact.model_validate_json(body)


def prepare(state: Path, name: str, data: bytes) -> Artifact:
    item = describe(name, data)
    folder = state / "objects"
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise PermissionError
    try:
        atomic_write(folder / item.digest, data)
    except FileExistsError:
        item.load(state)
    return item


class AttachFile(Tool):
    """Подготовить версию файла для владельца. После успешного ответа её отдельно доставит Telegram. Только подготовка, не подтверждение получения. Для одного пути учитывается последняя попытка, при отказе прежняя версия не уйдёт."""

    name = "attach_file"
    file_parameter = "path"
    # Повтор до записи результата безопасен. Отправкой владеет outbox.
    effect: ClassVar[Literal["read", "write"]] = "read"
    path: str = Field(min_length=1)
    expected_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")

    async def execute(self, ctx: Context) -> str:
        def stage() -> Artifact:
            path = project_path(ctx.settings, self.path, source=self._source)
            data = read_regular(path, MAX_DOCUMENT)
            if self.expected_sha256 and self.expected_sha256 != sha256(data).hexdigest():
                raise ToolFailure("Версия изменилась. Уточните содержимое файла.")
            return prepare(ctx.store.path.parent, path.name, data)

        try:
            item = await asyncio.to_thread(stage)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ToolFailure(
                "Не удалось подготовить файл. Проверьте путь, доступ и размер от 1 байта до 50 МБ."
            ) from exc
        return item.model_dump_json()

import os
import tempfile
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from stat import S_IMODE, S_ISREG
from threading import Lock

_replace_lock = Lock()


def read_regular(path: Path, limit: int, *, object_store: bool = False) -> bytes:
    """Открыть разрешённый абсолютный путь без следования подменённым ссылкам."""
    if not path.is_absolute() or ".." in path.parts or not path.name:
        raise PermissionError
    with ExitStack() as cleanup:
        fd = os.open(path.anchor, os.O_DIRECTORY)
        cleanup.callback(os.close, fd)
        # Достаточно права прохода. Чтение списка файлов не требуется.
        search = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
        for folder in path.parts[1:-1]:
            fd = os.open(folder, search | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            cleanup.callback(os.close, fd)
        if object_store and os.fstat(fd).st_mode & 0o077:
            raise PermissionError
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        cleanup.callback(os.close, fd)
        info = os.fstat(fd)
        # В приватном хранилище после сбоя публикации может остаться временное имя.
        if not S_ISREG(info.st_mode) or (info.st_nlink > 1 and not object_store):
            raise PermissionError
        with os.fdopen(fd, "rb", closefd=False) as file:
            return file.read(limit + 1)


def atomic_write(path: Path, data: bytes, *, previous: str | None = None) -> None:
    """Проверить версию перед заменой. Пустая версия создаёт только новый файл."""
    published = False
    try:
        with ExitStack() as cleanup:
            directory = os.open(path.parent, os.O_RDONLY)
            cleanup.callback(os.close, directory)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
                tmp = Path(file.name)
                cleanup.callback(tmp.unlink, missing_ok=True)
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            with _replace_lock:
                if previous is None:
                    os.link(tmp, path)
                else:
                    if path.is_symlink() or not path.is_file() or checksum(path) != previous:
                        raise ValueError("Файл изменился. Прочитайте его заново")
                    tmp.chmod(S_IMODE(path.stat().st_mode) & 0o777)
                    os.replace(tmp, path)
                published = True
                tmp.unlink(missing_ok=True)
                if checksum(path) != sha256(data).hexdigest():
                    raise OSError("Записанные данные не совпадают")
            os.fsync(directory)
    except OSError as exc:
        if published:
            raise OSError("Не удалось подтвердить опубликованную версию") from exc
        raise


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        digest = sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()

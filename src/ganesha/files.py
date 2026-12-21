import os
import tempfile
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from stat import S_IMODE
from threading import Lock

_replace_lock = Lock()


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

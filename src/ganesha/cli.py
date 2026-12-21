import argparse
import asyncio
import sqlite3
from importlib.metadata import version

from pydantic import ValidationError

from .config import Settings
from .db import VERSION, Database


def status(db: sqlite3.Connection) -> str:
    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise RuntimeError("Ошибка проверки SQLite")
    counts = db.execute("SELECT status,count(*) FROM inbox GROUP BY status")
    jobs = ", ".join(f"{key}={count}" for key, count in counts) or "нет"
    return (
        f"Ganesha {version('ganesha-agent')} · SQLite {sqlite3.sqlite_version} · "
        f"схема {VERSION} · FTS5 OK\nЗадания: {jobs}"
    )


async def run(command: str, settings: Settings) -> None:
    create = command == "init"
    await asyncio.to_thread(settings.prepare, create=create)
    async with Database(settings.database, create=create) as store:
        print(await store.run(status))
        print(f"Рабочая папка: {settings.home / 'workspace'}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="ganesha")
    parser.add_argument("command", choices=["init", "status"])
    args = parser.parse_args()
    try:
        asyncio.run(run(args.command, Settings()))
    except BlockingIOError:
        parser.exit(1, "База занята действующим процессом Ganesha.\n")
    except ValidationError as error:
        fields = ", ".join(str(item["loc"][0]) for item in error.errors() if item["loc"])
        parser.exit(2, f"Проверьте настройки Ganesha ({fields}).\n")
    except (OSError, sqlite3.Error, RuntimeError) as error:
        parser.exit(1, f"Не удалось открыть хранилище Ganesha: {error}\n")


if __name__ == "__main__":
    main()

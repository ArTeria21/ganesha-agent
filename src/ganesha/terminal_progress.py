"""Наблюдатель локальной беседы. Строка ожидания живёт только в терминале."""

import asyncio
import shutil
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace

from .captions import shorten
from .db import Database
from .progress import Feed, feed


class Display:
    def __init__(self) -> None:
        self.current = ""
        self.seen: set[tuple[int, int, int]] = set()

    def clear(self) -> None:
        if self.current:
            print("\r\033[2K", end="", file=sys.stderr, flush=True)
            self.current = ""

    def draw(self, snapshot: Feed) -> None:
        minutes, seconds = divmod(snapshot.elapsed, 60)
        prefix = f"{minutes:02}:{seconds:02}  "
        # Запас на ширину эмодзи и последнюю ячейку с автопереносом.
        width = max(1, shutil.get_terminal_size().columns - 4)
        for step in reversed(snapshot.items):
            if step.active or step.key in self.seen:
                continue
            self.clear()
            print(shorten(prefix + step.text, width), file=sys.stderr, flush=True)
            self.seen.add(step.key)
        label = snapshot.status or snapshot.items[0].text
        line = shorten(prefix + label, width)
        if line != self.current:
            self.clear()
            print(line, end="\n" if snapshot.final else "", file=sys.stderr, flush=True)
            self.current = "" if snapshot.final else line


@asynccontextmanager
async def progress(store: Database, task: int, *, quiet: bool) -> AsyncIterator[None]:
    if quiet or not all(stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr)):
        yield
        return

    display = Display()

    async def watch() -> None:
        try:
            while True:
                last = completed
                changed = store.changed
                snapshot = await store.run(lambda db: feed(db, task, terminal=True))
                display.draw(snapshot)
                if snapshot.final or last:
                    return
                while not completed and not changed.is_set():
                    try:
                        async with asyncio.timeout(1):
                            await changed.wait()
                    except TimeoutError:
                        snapshot = replace(snapshot, elapsed=snapshot.elapsed + 1)
                        display.draw(snapshot)
        except Exception:  # noqa: BLE001 — отказ индикации не меняет исход команды
            return
        finally:
            display.clear()

    completed = False
    watcher = asyncio.create_task(watch())
    try:
        yield
        completed = True
    finally:
        # Дождаться последней фиксации даже у очень короткого вызова.
        if not completed:
            watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)

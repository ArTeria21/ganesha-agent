"""Небольшое меню для локального терминала и узкого SSH."""

import codecs
import os
import select
import shutil
import sys
import termios
import textwrap
import tty
from collections.abc import Iterator
from contextlib import contextmanager

MARK = r"""
       .--^--.
  .---/   |   \---.
 /    (   o   )    \
|    /  .   .  \    |
 \  (  /|   |\  )  /
  '--\/ |   | \/--'
        |   \___,
         \____./
""".strip("\n").splitlines()


def printable(text: str) -> str:
    return "".join(c if c.isprintable() else " " for c in text)


@contextmanager
def keys() -> Iterator[None]:
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def keypress() -> str:
    fd = sys.stdin.fileno()
    data = os.read(fd, 1)
    if data in (b"", b"\x04", b"\x03"):
        raise KeyboardInterrupt
    if data == b"\x1b":
        if not select.select([fd], [], [], 0.12)[0]:
            return "back"
        if os.read(fd, 1) in (b"[", b"O"):
            # CSI может включать номер кнопки и модификаторы. Не оставляем хвост в ключе.
            while select.select([fd], [], [], 0.12)[0]:
                last = os.read(fd, 1)
                if not last or b"@" <= last <= b"~":
                    return {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}.get(last, "")
        return ""
    if data in (b"\n", b"\r"):
        return "next"
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    while not (char := decoder.decode(data)):
        data = os.read(fd, 1)
        if not data:
            raise KeyboardInterrupt
    return char


class Terminal:
    def __init__(self) -> None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise RuntimeError(
                "Нужен терминал. Для проверки без меню выполните ganesha setup --check"
            )
        width, height = shutil.get_terminal_size()
        self.width = min(84, max(width - 1, 16))
        self.full = width >= 68 and height >= 22 and os.environ.get("TERM", "") not in ("", "dumb")
        self.colour = self.full and "NO_COLOR" not in os.environ
        self.tall = self.full and height >= 24

    def ink(self, value: str, style: str) -> str:
        return f"\033[{style}m{value}\033[0m" if self.colour else value

    def intro(self, title: str, lines: list[str], *, mark: bool = False) -> None:
        if self.full:
            print("\033[2J\033[H", end="")
        if mark and self.tall:
            notes = [
                "",
                "G A N E S H A",
                "",
                "Мастер настройки",
                "Разговоры, поиск и память",
                "",
                "Настройки остаются на этой машине",
                "",
            ]
            for image, note in zip(MARK, notes, strict=True):
                print(
                    "   "
                    + self.ink(image.ljust(26), "38;5;215")
                    + self.ink(note, "1;96" if note == notes[1] else "37")
                )
        else:
            print("\n  " + self.ink("GANESHA", "1;33"))
        print(self.ink("  " + printable(title), "1;96"))
        if self.full:
            print(self.ink("  " + "─" * (self.width - 4), "90"))
        for line in lines:
            for part in textwrap.wrap(printable(line), width=self.width - 4):
                print("  " + part)
        print()

    def menu(
        self,
        title: str,
        items: list[str],
        *lines: str,
        mark: bool = False,
        start: int = 0,
        back: str = "Назад",
    ) -> int | None:
        index = start
        while True:
            self.intro(title, list(lines), mark=mark)
            for number, item in enumerate(items, 1):
                active = self.full and number - 1 == index
                prefix = " ▸ " if active else "   "
                label = f"{number}  {printable(item)}"
                if self.full:
                    label = (
                        textwrap.shorten(label, self.width - 6, placeholder="…")
                        if len(label) > self.width - 6
                        else label
                    )
                print(self.ink(prefix + label, "1;38;5;215") if active else prefix + label)
            help_line = (
                "↑ ↓  Выбор    Enter  Открыть    Esc  " if self.full else "Номер + Enter   0  "
            )
            print("\n  " + self.ink(help_line + back, "90"), flush=True)
            if not self.full:
                value = input("  › ").strip()
                if value in ("0", "\x1b"):
                    return None
                if value in {str(n) for n in range(1, len(items) + 1)}:
                    return int(value) - 1
                continue
            with keys():
                key = keypress()
            if key in ("back", "left", "0"):
                return None
            if key in ("next", "right"):
                return index
            if key in ("up", "down"):
                index = (index + (1 if key == "down" else -1)) % len(items)
            elif key in "123456789" and key and int(key) <= len(items):
                index = int(key) - 1

    def field(self, title: str, *lines: str, secret: bool = False) -> str | None:
        self.intro(title, list(lines))
        print("  Enter · принять      Esc · назад")
        if secret:
            print("  Ввод скрыт. Значение останется в приватной папке.")
        with keys():
            print("  › ", end="", flush=True)
            chars: list[str] = []
            while True:
                char = keypress()
                if char in ("next", "back"):
                    print()
                    return "".join(chars).strip() if char == "next" else None
                if char in ("\b", "\x7f") and chars:
                    chars.pop()
                    if not secret:
                        print("\b \b", end="", flush=True)
                elif len(char) == 1 and char.isprintable():
                    chars.append(char)
                    if not secret:
                        print(char, end="", flush=True)

    def confirm(self, title: str, *lines: str, action: str) -> bool:
        return self.menu(title, [action, "Вернуться"], *lines, start=1) == 0

    def pause(self, message: str) -> None:
        print()
        print("  " + printable(message))
        input("  Enter · продолжить ")

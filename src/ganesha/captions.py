"""Разрешённые подписи журнала. Здесь нет вывода инструментов и произвольных аргументов."""

import re
from typing import Any

from .public_web import public_url

COMMANDS = frozenset(
    {
        "git status",
        "git status --short",
        "git status -s",
        "git status --branch --short",
        "git diff --stat",
        "git diff --check",
        "git diff --cached --stat",
        "git --version",
        "python --version",
        "python3 --version",
        "uv --version",
        "uv lock --check",
        "uv run --locked ruff check .",
        "uv run --locked pytest",
        "pytest",
        "pytest -q",
        "pwd",
        "ls",
        "ls -la",
    }
)
PROGRAMS = {cmd.split()[0] for cmd in COMMANDS} | {
    "curl",
    "wget",
    "cat",
    "rg",
    "grep",
    "head",
    "tail",
    "echo",
    "printf",
    "npm",
    "node",
}
SENSITIVE = re.compile(
    r"auth|bearer|basic|password|passwd|secret|token|key|credential|private|cookie|session|"
    r"personal|confidential|парол|секрет|токен|ключ|личн|почт|телефон",
    re.IGNORECASE,
)


def command(value: object, *, terminal: bool) -> str:
    if isinstance(value, str):
        if value in COMMANDS:
            return ("$ " if terminal else "") + value
        # Не разбираем Bash. Даже для простых слов сохраняем лишь известную программу.
        if re.fullmatch(r"[a-z0-9]+(?: [a-zA-Z0-9_./-]+)*", value):
            program = value.partition(" ")[0]
            if program in PROGRAMS and not re.search(r" (?:-c|-e|exec|eval|run) ", value):
                return program + " · аргументы скрыты"
    return "Команда"


def shorten(text: str, limit: int = 38) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def heading(value: object) -> str:
    if not isinstance(value, str) or SENSITIVE.search(value):
        return ""
    # Только короткие фразы без идентификаторов, разметки и управляющих символов.
    if not re.fullmatch(r"[A-Za-zА-Яа-яЁё][a-zа-яё]{0,20}(?:[ -][a-zа-яё]{1,21}){0,14}", value):
        return ""
    return f"«{shorten(value)}»"


def file_label(args: dict[str, Any], writing: bool) -> str:
    path = args.get("path")
    if not isinstance(path, str) or not path.isprintable() or "\\" in path or "://" in path:
        return "файл"
    name = path.rsplit("/", 1)[-1]
    if SENSITIVE.search(name) or not re.fullmatch(
        r"(?:README|[a-zа-яё]{1,20}(?:[-_ ][a-zа-яё]{1,20}){0,5})\.(?:md|csv|txt|py|json|yaml|toml|html|rst|tsv)",
        name,
    ):
        return "файл"
    text = args.get("text")
    if writing and name.endswith(".md") and isinstance(text, str) and text.startswith("# "):
        title = heading(text.partition("\n")[0][2:])
        if title:
            return f"{title} · {shorten(name)}"
    return shorten(name)


def site(value: object) -> str:
    if isinstance(value, str):
        try:
            host = public_url(value).raw_host.decode("ascii")
        except ValueError:
            return ""
        # Убираем произвольные поддомены, в том числе метки отдельных пользователей.
        labels = host.split(".")
        depth = 3 if host.endswith(".co.uk") else 2
        if len(labels) > depth and labels[-depth - 1] in {
            "www",
            "docs",
            "en",
            "ru",
            "news",
            "blog",
        }:
            depth += 1
        host = ".".join(labels[-depth:])
        if not SENSITIVE.search(host) and re.fullmatch(
            r"(?:(?:www|docs|en|ru|news|blog)\.)?[a-z]{2,20}(?:-[a-z]{2,12})?\.(?:com|org|net|edu|gov|io|dev|ru|de|fr|uk|co\.uk|ai|info)",
            host,
        ):
            return shorten(host)
    return ""


def page_label(url: object, title: object = None) -> str:
    host = site(url)
    return " · ".join(filter(None, (heading(title), host))) if host else "страницу"

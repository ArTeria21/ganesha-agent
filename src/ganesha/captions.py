"""Подписи из ограниченных форм аргументов и публичных метаданных."""

import re
from typing import Any

from .public_web import public_url

SENSITIVE = re.compile(
    r"auth|bearer|basic|password|passwd|secret|token|key|credential|private|cookie|session|"
    r"personal|confidential|login|email|address|phone|account|signature|invoice|passport|"
    r"парол|секрет|токен|ключ|личн|почт|телефон|адрес|паспорт|приват|переписк",
    re.IGNORECASE,
)

# У флагов нет значений. Позиционные аргументы допустимы только в роли
# известной подкоманды. Даже один посторонний аргумент скрывает весь хвост.
FLAGS = {
    "git": {
        "--short",
        "--branch",
        "--stat",
        "--check",
        "--cached",
        "--name-only",
        "--name-status",
        "--oneline",
        "--all",
        "--graph",
        "--staged",
        "-s",
        "-b",
    },
    "uname": set(),
    "pytest": {"-q", "-v", "-x", "--verbose"},
    "ls": {"--all", "--long"},
    "uv": {"--check", "--locked", "--offline"},
    "pwd": set(),
}
GIT_ACTIONS = {"status", "diff", "log", "show", "branch", "version", "rev-parse"}
PROGRAMS = FLAGS.keys() | {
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
    "python",
    "python3",
}


def simple(program: str, args: list[str]) -> bool:
    if args in (["--help"], ["--version"]):
        return True
    if program not in FLAGS:
        return False
    if program == "git" and args and args[0] in GIT_ACTIONS:
        action, *args = args
        if action == "log":
            args = [arg for arg in args if not re.fullmatch(r"-[1-9][0-9]?", arg)]
    elif program == "uv" and args:
        action, *args = args
        if action == "run":
            while args and args[0] in FLAGS["uv"]:
                args.pop(0)
            if args[:1] == ["pytest"]:
                return simple("pytest", args[1:])
            if args[:2] == ["ruff", "check"]:
                return args[2:] in ([], ["."])
            return False
        if action != "lock":
            return False
    elif program in ("uname", "ls"):
        letters = r"-[asnrvmpio]{1,9}" if program == "uname" else r"-[lahtrAS]{1,7}"
        args = [arg for arg in args if not re.fullmatch(letters, arg)]
    return all(arg in FLAGS[program] for arg in args)


def command(value: object, *, terminal: bool) -> str:
    if (
        isinstance(value, str)
        and len(value) <= 80
        and re.fullmatch(r"[a-z][a-z0-9-]{0,19}(?: [a-zA-Z0-9_./-]+)*", value)
    ):
        program, *args = value.split(" ")
        if SENSITIVE.search(program) or any(arg in ("-c", "-e", "exec", "eval") for arg in args):
            return "Команда"
        if (
            program in PROGRAMS or re.fullmatch(r"[a-z]{2,14}(?:-[a-z]{2,10})?", program)
        ) and simple(program, args):
            return ("$ " if terminal else "") + " ".join([program, *args])
        if program in PROGRAMS and args:
            return program + " · аргументы скрыты"
    return "Команда"


def shorten(text: str, limit: int = 38) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def heading(value: object) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= 120 or SENSITIVE.search(value):
        return ""
    # Слова и короткие номера версий. Пару, похожую на имя и фамилию, пропускаем.
    words = re.split("[ -]", value)
    if len(words) == 2 and all(word.istitle() for word in words):
        return ""
    for index, word in enumerate(words):
        if index and re.fullmatch(r"[0-9]{1,2}(?:\.[0-9]{1,2}){1,2}", word):
            continue
        if not re.fullmatch(r"[A-Za-z][a-z]{0,20}|[А-Яа-яЁё][а-яё]{0,20}", word):
            return ""
    return f"«{shorten(value)}»"


def file_label(args: dict[str, Any], writing: bool) -> str:
    path = args.get("path")
    if not isinstance(path, str) or not path.isprintable() or "\\" in path or "://" in path:
        return "файл"
    name = path.rsplit("/", 1)[-1]
    if (
        SENSITIVE.search(path)
        or re.search(r"(?i)(?:^|[/ _-])(?:pin|пин)(?![a-zа-яё])", path)
        or not re.fullmatch(
            r"(?:README|[a-zа-яё]{1,20}(?:[-_ ][a-zа-яё]{1,20}){0,5})(?:[-_][0-9]{1,4})?"
            r"\.(?:md|csv|txt|py|json|yaml|toml|html|rst|tsv)",
            name,
        )
    ):
        return "файл"
    return shorten(name)


def site(value: object) -> str:
    if not isinstance(value, str) or not value.isprintable():
        return ""
    try:
        labels = public_url(value).raw_host.decode("ascii").rstrip(".").split(".")
    except ValueError:
        return ""
    # Не показываем произвольные поддомены. Учитываем распространённые
    # составные суффиксы национальных зон без сетевого справочника.
    depth = (
        3
        if len(labels[-1]) == 2 and labels[-2] in {"co", "com", "org", "net", "ac", "gov", "edu"}
        else 2
    )
    if len(labels) < depth:
        return ""
    if len(labels) > depth and labels[-depth - 1] in {"www", "docs", "en", "ru", "news", "blog"}:
        depth += 1
    host = ".".join(labels[-depth:])
    if SENSITIVE.search(host) or not re.fullmatch(
        r"(?:[a-z]{2,20}(?:-[a-z]{2,12})?\.){1,3}[a-z]{2,16}", host
    ):
        return ""
    return shorten(host)


def page_label(url: object, title: object = None) -> str:
    host = site(url)
    return " · ".join(filter(None, (heading(title), host))) if host else "страницу"

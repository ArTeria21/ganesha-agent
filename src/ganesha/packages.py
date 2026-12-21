"""Получить неизменное дерево до проверки. Содержимое не исполняется и не импортируется."""

import asyncio
import json
import re
from hashlib import sha1, sha256
from pathlib import PurePosixPath
from urllib.parse import quote, unquote, urlsplit

import httpx2
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .tools import Rejected

MAX_FILES = 64
MAX_BYTES = 192_000
SLUG = r"[a-z0-9]+(?:-[a-z0-9]+)*"
GITHUB = re.compile(r"https://github\.com/([a-zA-Z0-9_-]+)/([\w.-]+)(?:/(tree|blob)/([^/]+)/(.+))?")
Files = dict[str, str]


class FrontMatter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(max_length=64, pattern=f"^{SLUG}$")
    description: str = Field(min_length=1, max_length=1024)
    compatibility: str = Field(default="", max_length=500)
    license: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)
    allowed_tools: str = Field(default="", alias="allowed-tools")


def metadata(contents: str) -> FrontMatter:
    contents = contents.replace("\r\n", "\n")
    head, sep, body = contents.removeprefix("---\n").partition("\n---\n")
    if not contents.startswith("---\n") or not sep or not body.strip() or len(head) > 8192:
        raise Rejected("Нужны YAML между строками --- и непустая инструкция в SKILL.md.")
    try:
        # Не раскрываем ссылки, конструкторы или повторённые поля заголовка.
        root = yaml.compose(head, Loader=yaml.SafeLoader)
        if not isinstance(root, yaml.MappingNode):
            raise TypeError

        def fields(node: yaml.MappingNode, top: bool) -> dict[str, object]:
            result: dict[str, object] = {}
            for k, v in node.value:
                if not isinstance(k, yaml.ScalarNode) or k.value in result:
                    raise ValueError
                if isinstance(v, yaml.ScalarNode) and v.tag == "tag:yaml.org,2002:str":
                    result[k.value] = v.value.strip()
                elif top and k.value == "metadata" and isinstance(v, yaml.MappingNode):
                    result[k.value] = fields(v, False)
                else:
                    raise ValueError
            return result

        return FrontMatter.model_validate(fields(root, True))
    except (TypeError, ValueError, RecursionError, yaml.YAMLError):
        raise Rejected(
            "Проверь YAML навыка, имя, описание и метаданные. Нужны строковые поля."
        ) from None


def file_name(path: str) -> None:
    if (
        len(path) > 240
        or "\\" in path
        or ":" in path
        or any(not part or part.startswith(".") or part.strip() != part for part in path.split("/"))
        or not path.isprintable()
    ):
        raise Rejected("В пакете найден скрытый или небезопасный путь.")


def check(files: Files) -> None:
    if (
        not files
        or len(files) > MAX_FILES
        or sum(len(s.encode()) for s in files.values()) > MAX_BYTES
    ):
        raise Rejected(f"Нужен непустой пакет до {MAX_FILES} файлов и {MAX_BYTES} байт.")
    names = set()
    for path, body in sorted(files.items(), key=lambda entry: entry[0].casefold()):
        file_name(path)
        key = path.casefold()
        if key in names or any(
            str(parent).casefold() in names for parent in PurePosixPath(path).parents
        ):
            raise Rejected("Конфликт имён файлов пакета.")
        names.add(key)
        if any(c not in "\t\n\r" and ord(c) < 32 for c in body) or re.search(
            r"[\u200b\u202a-\u202e\u2066-\u2069]|-----BEGIN [\w ]*PRIVATE KEY-----|"
            r"\b(?:sk-(?:proj-|ant-)?|gh[pousr]_)[a-zA-Z0-9_-]{24,}",
            body,
        ):
            raise Rejected(
                "Бинарные данные, скрытый текст или ключ в пакете. Установка остановлена."
            )


def validate_skill(files: Files) -> FrontMatter:
    check(files)
    info = metadata(files.get("SKILL.md", ""))
    for path, body in files.items():
        if not path.endswith(".md"):
            continue
        for href in re.findall(r"\[[^\]\n]*\]\(([^) \n]+)", body):
            url = urlsplit(href)
            if url.scheme in {"http", "https", "mailto"} or not url.path:
                continue
            target = str(PurePosixPath(path).parent / unquote(url.path))
            if url.scheme or url.netloc or target not in files:
                raise Rejected(f"Проверь ссылки и доступность ресурсов в {path}.")
    return info


def digest(files: Files) -> str:
    return sha256(json.dumps(files, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def limited(client: httpx2.AsyncClient, url: str, limit: int) -> bytes:
    async with client.stream("GET", url) as r:
        if r.status_code != 200:
            raise Rejected(
                f"Чтение GitHub не удалось, HTTP {r.status_code}. Проверьте ссылку и доступ."
            )
        value = bytearray()
        async for chunk in r.aiter_bytes():
            value.extend(chunk)
            if len(value) > limit:
                raise Rejected("Ответ GitHub слишком велик. Укажите отдельный пакет.")
        return bytes(value)


def source(url: str) -> tuple[str, str, str]:
    found = GITHUB.fullmatch(url.rstrip("/"))
    if not found or any(mark in url for mark in ("?", "#", "%2f", "%2F")):
        raise Rejected("Нужна ссылка GitHub на репозиторий, подкаталог или SKILL.md.")
    owner, repo, mode, ref, folder = found.groups()
    ref = unquote(ref or "HEAD")
    file_name(repo)
    file_name(ref)
    folder = unquote(folder or "")
    if mode == "blob":
        if PurePosixPath(folder).name != "SKILL.md":
            raise Rejected("Укажите файл SKILL.md или папку.")
        folder = folder.rpartition("/")[0]
    if folder:
        file_name(folder)
    return owner + "/" + repo, quote(ref, safe=""), folder


async def github(url: str) -> tuple[str, Files]:
    repo, ref, path = source(url)
    api = f"https://api.github.com/repos/{repo}"
    prefix = path + "/" if path else ""
    files: Files = {}
    try:
        async with (
            asyncio.timeout(45),
            httpx2.AsyncClient(trust_env=False, follow_redirects=False, timeout=12) as http,
        ):
            commit = json.loads(await limited(http, api + "/commits/" + ref, 6_000_000))
            rev, tree = commit["sha"], commit["commit"]["tree"]["sha"]
            if not all(re.fullmatch(r"[a-f0-9]{40}", v) for v in (rev, tree)):
                raise ValueError
            listing = json.loads(
                await limited(http, f"{api}/git/trees/{tree}?recursive=1", 9_000_000)
            )
            if listing["truncated"] is not False or listing["sha"] != tree:
                raise Rejected("Не удалось получить полное дерево GitHub.")
            entries = {}
            for item in listing["tree"]:
                key = item["path"]
                if not key.startswith(prefix) or item["type"] == "tree":
                    continue
                name = key.removeprefix(prefix)
                file_name(name)
                if (
                    item["type"] != "blob"
                    or item["mode"] not in ("100644", "100755")
                    or name in entries
                ):
                    raise Rejected("Ссылки, повторы имён и подмодули не поддерживаются.")
                entries[name] = (int(item["size"]), item["sha"])
            if (
                not entries
                or len(entries) > MAX_FILES
                or sum(n for n, _ in entries.values()) > MAX_BYTES
            ):
                raise Rejected("Папка пуста или превышен лимит размера пакета.")
            for name, (size, blob) in entries.items():
                raw = f"https://raw.githubusercontent.com/{repo}/{rev}/" + quote(prefix + name)
                data = await limited(http, raw, min(size, MAX_BYTES))
                # Формат объекта blob Git. Сравниваем с деревом выбранного коммита.
                header = f"blob {size}\0".encode()
                if (
                    len(data) != size
                    or sha1(header + data, usedforsecurity=False).hexdigest() != blob
                ):
                    raise ValueError
                files[name] = data.decode("utf-8")
    except (httpx2.HTTPError, TimeoutError, KeyError, ValueError, TypeError, AttributeError):
        raise Rejected(
            "Не удалось прочитать все файлы GitHub как текст UTF-8. Установка отменена."
        ) from None
    check(files)
    return rev, files

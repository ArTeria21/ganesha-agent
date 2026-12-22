"""Небольшой поднабор разметки. Исходная часть всегда помещается и без неё."""

from collections.abc import Iterator
from urllib.parse import urlsplit

import regex
from aiogram.types import MessageEntity
from pydantic import TypeAdapter

markup = TypeAdapter(tuple[str, list[MessageEntity]])

# Защищаем также голую ссылку, которую Telegram распознаёт сам.
_INLINE = regex.compile(
    r"`{2,}+"
    r"|\[(?P<label>[^\[\]\n]++)\]\((?P<href>(?i:https?)://(?:[^\s()<>]++|\([^\s()<>]*+\))++)\)"
    # Не поглощаем операторы Python, степени и сами маркеры в кавычках.
    r"|(?=\*\*)(?<![^\s«(\x22])(?<!\w\(\h*+)"
    r"\*\*(?![\s\x22)»])(?P<bold>[^*\n]++)(?<![\s\x22(«])\*\*(?=\s|[.,:;!?…»)\x22]|\Z)(?!\h+[+*/-]\h*\d)"
    r"|(?<!`)`(?P<code>[^`\n]++)`(?!`)"
    r"|(?P<bare>(?i:https?)://[^\s<>`]++)"
)
_MARKUP = regex.compile(
    r"(?m)^[ \t]{0,3}```[^`\n]*\n[\s\S]*?(?:^[ \t]{0,3}```[ \t]*\r?$|(?P<unclosed>\Z))|"
    + _INLINE.pattern
)
_GRAPHEME = regex.compile(r"\X")


def matches(text: str) -> Iterator[regex.Match[str]]:
    for match in _MARKUP.finditer(text):
        if match["unclosed"] is not None:
            # Остаток уже просмотрен целиком, закрывающей строки в нём нет.
            yield from _INLINE.finditer(text, match.start())
            return
        yield match


def links(text: str) -> Iterator[tuple[str, bool]]:
    """Адрес и признак, что он упирается в край текста без закрывающей скобки."""
    for span in matches(text):
        if href := span["href"]:
            yield href, False
        elif bare := span["bare"]:
            yield bare.rstrip(".,;!?)»]"), span.end() == len(text)


def tokens(text: str, spans: Iterator[regex.Match[str]]) -> Iterator[tuple[int, str]]:
    """Разрез допустим только после целой графемы и вне сущности."""
    span = next(spans, None)
    start = 0
    for glyph in _GRAPHEME.finditer(text):
        end = glyph.end()
        while span and span.end() <= end:
            span = next(spans, None)
        if span is None or end <= span.start():
            yield start, text[start:end]
            start = end


def units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def split_text(
    text: str, limit: int = 4096, *, spans: list[regex.Match[str]] | None = None
) -> list[str]:
    if units(text) <= limit:
        return [text]
    parts = []
    start = used = 0
    paragraph = line = space = 0
    for index, token in tokens(text, iter(spans) if spans is not None else matches(text)):
        size = units(token)
        if size > limit:
            raise ValueError("Ссылка, сущность или символ больше лимита Telegram")
        if used + size > limit:
            end = paragraph or line or space or index
            if units(text[end:index]) + size > limit:
                end = index
            parts.append(text[start:end])
            start = end
            used = units(text[start:index])
            paragraph = line = space = 0
        used += size
        if token.isspace() and used > limit // 2:
            space = index + len(token)
            if token.endswith("\n"):
                line = space
                if text.endswith("\n\n", start, line):
                    paragraph = line
    parts.append(text[start:])
    return parts


def render(
    text: str, spans: list[regex.Match[str]] | None = None, base: int = 0
) -> tuple[str, list[MessageEntity]]:
    """Сформировать смещения в UTF-16 после удаления служебных скобок."""
    segments: list[str] = []
    entities: list[MessageEntity] = []
    last = offset = 0
    for token in spans if spans is not None else matches(text):
        # Конструкция защищена при разбиении, но не удаляем скобку внутри графемы.
        end = token.end() - base
        if regex.match(r"[\p{M}\p{gcb=extend}\u200d]", text[end : end + 1]):
            continue
        url = token["href"]
        if url:
            try:
                parsed = urlsplit(url)
                if not parsed.hostname or parsed.username is not None:
                    continue
            except ValueError:
                continue
            kind, visible = "text_link", token["label"]
        elif token["bold"]:
            kind, visible = "bold", token["bold"]
        elif token["code"]:
            kind, visible = "code", token["code"]
        else:
            continue
        if not visible.strip():
            continue
        prefix = text[last : token.start() - base]
        segments.extend((prefix, visible))
        offset += units(prefix)
        length = units(visible)
        entities.append(MessageEntity(type=kind, offset=offset, length=length, url=url))
        offset += length
        last = token.end() - base
    segments.append(text[last:])
    return "".join(segments), entities


def formatted(text: str, *, plain: bool = False) -> Iterator[tuple[str, str | None]]:
    """Распознать разметку один раз в контексте всего ответа, сохранить исходник и вид."""
    spans = [] if plain else list(matches(text))
    base = index = 0
    for part in split_text(text, spans=spans):
        end = base + len(part)
        first = index
        while index < len(spans) and spans[index].end() <= end:
            index += 1
        if part.strip():
            visible, entities = render(part, spans[first:index], base)
            payload = (
                markup.dump_json((visible, entities), exclude_none=True).decode()
                if entities
                else None
            )
            yield part, payload
        base = end

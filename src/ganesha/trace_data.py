"""Текстовое представление разговора для Langfuse. Не сериализуем объекты SDK целиком.

Каждое правило проходит текст один раз. Повторы ограничены или захватываются без возврата (++),
поэтому время растёт линейно и на специально подобранном тексте.
"""

import json
import re
from base64 import b64decode
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any
from urllib.parse import quote, unquote

from pydantic import BaseModel, SecretStr
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelResponse,
    SystemPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from .config import Settings

HIDDEN = "[скрыто]"
type Span = tuple[int, int, str] | None

# Имена. Сильное скрывает любое значение, слабое — только похожее на ключ.
WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[А-ЯЁа-яё]+")
LETTERS = re.compile(r"[A-Za-z]+|[А-ЯЁа-яё]+")
NOUN = (
    r"(?:password|passwd|passphrase|passcode|pwd|secret|token|apikey|accesskey|secretkey|"
    r"privatekey|cookie|credential|authorization)s?|creds?|парол[ьи]|секреты?|токены?"
)
SECRET = re.compile(rf"\w*(?:{NOUN})")
HEADER = re.compile(rf"(?:access|refresh|auth|client|session|private|proxy)?(?:{NOUN})")
KEYS = {"key", "keys", "ключ", "ключи"}
KEY_KIND = re.compile(
    r"api|access|private|secret|signing|encryption|auth|ssh|account|service|client|master|license|"
    r"webhook|hmac|deploy|доступа"
)
WEAK = KEYS | {"signature", "sig", "jwt", "auth", "sid", "sessionid"}
# token_type, api_key_url и подобные поля описывают ключ, а не содержат его.
ABOUT = re.compile(
    r"type|counts?|limits?|usage|names?|url|uri|path|file|endpoint|expires|expiry|expiration|at|in|"
    r"policy|length|size|budget|price|cost|source|description|required|status|scopes?|version|ttl"
)
# Токены страниц и счётчики токенов модели.
PAGING = re.compile(
    r"page|next|sync|continuation|cursor|start|end|stop|eos|bos|pad|special|max|min|per|first|last|"
    r"input|output|total|cached|reasoning"
)
MEDIA_KEYS = {"b64_json", "base64", "file_data"}

# Значения в тексте. Кавычки и переносы бывают экранированы несколько раз.
EOL = r"(?:\r?\n|(?<!\\)(?:\\++r)?\\++n)"
NAME = re.compile(
    r"""(?<![\w.$-])([\w.$-]++)(\\*["'`]|\*\*)?[ \t]*+[:=]=?>?[ \t]*+(?:\*\*[ \t]*+)?"""
)
FLAG = re.compile(
    r"""(?<![\w-])(--?[a-zA-Z][\w-]*+)"""
    r"""(?:\\*["'][ \t]*,[ \t]*(?=\\*["'])|[ \t]++(?![-|&;<>\s]))"""
)
OPEN = re.compile(r"""(?:[bBuUrRfF]{1,2}|\w{1,40}\()?(\\*["'`])""")
QUOTE = re.compile(r"""(?<!\\)\\*+["'`]|\r?\n""")
BRACKET = re.compile(r"""[\[{\]}]|(?<!\\)\\*+["']""")
PLAIN = re.compile(r"""(?:\[скрыто\]|[^\s"'`,;)\]}>])[^\s"'`,;&}\])<>]*+""")
REST = re.compile(r"""(?:\[скрыто\])?[^\s"'`,;&}\])<>]*+""")
INDENTED = re.compile(r"[^\n]*+(?:\n[ \t]+[^\n]*+)*+")
BLOCK = re.compile(r"(?:[|>][+-]?\d?[+-]?)?[ \t]*+(?=\r?\n)")
LINE_END = re.compile(r"\r?\n|(?<!\\)\\++[rn]|\Z")
FOLDED = re.compile(r"(?:(?<=,)\r?\n[ \t]+[^\r\n]*+)*+")
LINE_START = re.compile(r"""(?:\n|\\n)[ \t]*(?:export[ \t]+|set[ \t]+|-[ \t]+)?["']?\Z""")
PREVIOUS = re.compile(r"([\w-]+)[ \t]+\Z")
ABOUT_WHAT = re.compile(
    r"(?i)\b(?:password|passphrase|token|secret|пароль|токен|секрет)[ \t]+"
    r"(?:for|to|от|для|к|на)[ \t]+(?:[\w-]+[ \t]+)?\Z"
)
EMPTY = re.compile(r"(?i)(?:null|none|nil|true|false|undefined|str|string|bytes)\Z")
OPAQUE = re.compile(r"[\w.~+/=%:-]{8,}", re.ASCII)
SLUG = re.compile(r"(?:[A-Za-z]{1,15}|\d{1,4})(?:[-_.:/](?:[A-Za-z]{1,15}|\d{1,4}))+")
SCHEME = re.compile(r"(?i)(?:token|api-?key|basic|bearer|negotiate|ntlm|key|jwt|dpop)[ \t]++")
PARAMETERS = re.compile(
    r"""(?i)(?:digest|oauth|hawk|aws4-[\w-]+|signature|vapid|scram-[\w-]+|mutual)[ \t]"""
    r"""|\w+=\\*["']"""
)
COOKIE = re.compile(r"""[^\s="'`,;]{1,200}=""")
PAIR = re.compile(
    r"""(?i)(?<!\\)(\\*+["'])(?:name|key)\1\s*:\s*\1([\w. -]{1,100})\1\s*,\s*\1value\1\s*:\s*\1"""
)
LOGIN = re.compile(r"""((?<![\w-])(?:-u|--user)[ \t=]+\\*["']?[^\s:"'\\]+:)(?!\d+\b)[^\s"'\\]+""")

# Адреса.
URL = re.compile(r"""(:(?:\\*/){2})((?:[^\s"'<>\\`]++|\\+(?:/|u0026))++)""")
PARAMETER = re.compile(r"([?&#;]|\\+u0026)([^=&#;?\s\\]++)=([^&#;\\]*+)")
BOT = re.compile(r"(/bot)\d+(?::|%3[Aa])[^/\\?#]+")
OAUTH_START = re.compile(r"accounts\.google\.com/|127\.0\.0\.1:\d+/login/|[^/]+/oauth/google[?#]")
OAUTH_RETURN = re.compile(r"(?i)oauth|callback|login|signin|authorize|[?&]state=")

# Ключи с известным видом.
PEM = re.compile(
    r"-----BEGIN [\w ]{0,40}PRIVATE KEY(?: BLOCK)?-----.*?"
    r"(?:-----END [\w ]{0,40}PRIVATE KEY(?: BLOCK)?-----|\Z)",
    re.DOTALL,
)
FORMATS = re.compile(
    r"\b(?:[ps]k-lf-|sk-|[rs]k_(?:live|test)_|gh[pousr]_|github_pat_|glpat-|ya29\.|AIza|"
    r"GOCSPX-|tvly-|xapp-|xox[baprs]-)[\w./+=-]{12,}+"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\b(?:npm|hf)_[A-Za-z0-9]{20,}+"
    r"|(?<![\w/])1//0[\w-]{20,}+|(?<!\d)\d{5,}+:[\w-]{20,}+"
    r"|(?<![\w-])eyJ[\w-]*+(?:\.[\w-]++){1,4}"
)
BEARER = re.compile(r"(?i)\b(bearer|basic)([ \t]+)([\w./+=~-]{6,}+)")

# Медиа.
DATA_URI = re.compile(
    r"""(?i)data:([a-z0-9_.+/-]{0,100}+)((?:;(?:[^;,"'<>\\\r\n]|\\*["']){1,100}+){0,5}+),"""
    r"(?:[ \t]|%20)*+"
)
PAYLOAD = re.compile(r"(?:[A-Za-z0-9+/_=%-]++|\\+/)*+")
# Продолжение после пробела: длинный кусок или конец с =, а не соседнее слово.
SPACED = re.compile(
    r"(?:[ \t]++(?:[A-Za-z0-9+/]{16,}+={0,2}|[A-Za-z0-9+/]*+={1,2})(?![A-Za-z0-9+/=]))*+"
)
ESCAPED = re.compile(r"""[^\s"'<>)\\]*+""")
ENCODING = re.compile(r"(?i)content-transfer-encoding:[ \t]*+base64\b")
BLANK = re.compile(rf"{EOL}[ \t>]*{EOL}")
BREAK = re.compile(EOL)
ROW = re.compile(
    r"[ \t>]*+([A-Za-z0-9+/]++={0,2})"
    r"""(?=[ \t]*+(?:\r?\n|\\+[rn"']|["'`<)\]\[…]|\.\.\.|\Z)"""
    # Вторая группа: за строкой сразу идёт обычный текст.
    r"""|([ \t]|[.,;:!?](?:[\s\\"')]|\Z)))"""
)
WORD = re.compile(r"[A-Z]?[a-z]+|(?!A+\Z)[A-Z]+|\d+")
RUN = re.compile(
    r"(?:(?<=\\)[nrt]|(?<![A-Za-z0-9+/_%.&?-]))([A-Za-z0-9+/_-]{16,}+={0,2})", re.ASCII
)
HUGE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{512,}+={0,2}")
HEX = re.compile(r"[0-9a-fA-F]+")
MAGIC = {
    "/9j/": "image/jpeg",
    "iVBORw0KGgo": "image/png",
    "R0lGOD": "image/gif",
    "UklGR": "audio/wav или image/webp",
    "JVBERi0": "application/pdf",
    "UEsDB": "application/zip",
    "T2dnUw": "audio/ogg",
    "SUQz": "audio/mpeg",
    "H4sI": "application/gzip",
}
OBJECT = re.compile(r"\{[^{}]*+")
MEDIA_FORMAT = r"(?:wav|mp3|ogg|opus|flac|aac|m4a|mp4|webm|pcm16|png|jpe?g|gif|webp|pdf)"
MEDIA_KIND = re.compile(rf"[^/]+/.+|{MEDIA_FORMAT}")
MEDIA_TAG = re.compile(
    r"""(?i)(?:media_?type|mime_?type)\\*["'][ \t]*:"""
    rf"""|format\\*["'][ \t]*:[ \t]*\\*["']{MEDIA_FORMAT}\b"""
    r"""|(?:type|kind)\\*["'][ \t]*:[ \t]*\\*["'](?:base64|binary|media)\b"""
)
MEDIA_DATA = re.compile(r"""(?<!\\)(\\*+["'])(?:data|blob|bytes)\1[ \t\r\n]*:[ \t\r\n]*(\\*["'])""")
MIME = re.compile(r"""["'](\w+/[\w.+-]+)""")
BASE64 = re.compile(r"[A-Za-z0-9+/_=\r\n\\-]+")

SCHEMA_TYPE = re.compile(r"\b(?:string|object|array|integer|number|boolean|null)\b")
SCHEMA_TEXT = re.compile(
    r"type|title|description|format|pattern|(?:min|max)(?:Length|imum|Items)|exclusiveM(?:in|ax)imum|"
    r"required|nullable|deprecated|\$ref"
)
SCHEMA_PARTS = {"items", "prefixItems", "additionalProperties", "anyOf", "oneOf", "allOf"}


def secrets(obj: object) -> Iterator[str]:
    if isinstance(obj, SecretStr):
        if raw := obj.get_secret_value():
            escaped = json.dumps(raw)[1:-1], json.dumps(raw, ensure_ascii=False)[1:-1]
            yield from (raw, *escaped, quote(raw, safe=""))
    elif isinstance(obj, BaseModel):
        for name in type(obj).model_fields:
            yield from secrets(getattr(obj, name))
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from secrets(value)


def grade(name: str) -> str:
    """Насколько имя поля обещает секрет: strong, count (токены или их число), weak или пусто."""
    if name.lower() in MEDIA_KEYS:
        return "weak"
    # Регистр заголовков HTTP произволен: X-aPi-kEy. Границы camelCase проверяем отдельно.
    whole = [w.lower() for w in LETTERS.findall(name)]
    parts = [w.lower() for w in WORDS.findall(name)]
    return level(whole, HEADER) or level(parts, SECRET)


def level(words: list[str], secret: re.Pattern[str]) -> str:
    if not words or ABOUT.fullmatch(words[-1]):
        return ""
    last = words[-1]
    if last.endswith(("token", "tokens")) and (
        any(PAGING.fullmatch(w) for w in words[:-1])
        or re.search(r"(?:page|sync|next)tokens?$", last)
    ):
        return ""
    if last in ("tokens", "токены"):
        return "count"
    if any(secret.fullmatch(w) for w in words):
        return "strong"
    if KEYS & set(words) and any(KEY_KIND.fullmatch(w) for w in words):
        return "strong"
    return "weak" if last in WEAK and "public" not in words else ""


def opaque(name: str, value: str) -> bool:
    """Значение слабого поля похоже на ключ, а не на слова, адрес или имя записи памяти."""
    if not OPAQUE.fullmatch(value) or SLUG.fullmatch(value) or "://" in value:
        return False
    digits = any(c.isdigit() for c in value)
    if name.lower() == "key" and ("/" in value or len(value) < 16 and value.lower() == value):
        return False
    return len(value) >= 24 or digits


def splice(text: str, pattern: re.Pattern[str], find: Callable[[str, re.Match[str]], Span]) -> str:
    parts = []
    last = position = 0
    while match := pattern.search(text, position):
        position = match.end()
        if found := find(text, match):
            start, end, new = found
            parts += [text[last:start], new]
            last = end
            position = max(position, end)
    return "".join([*parts, text[last:]]) if parts else text


def closing(text: str, position: int, opening: str) -> int:
    """Конец строки в кавычках любого уровня экранирования, иначе конец физической строки."""
    depth = len(opening).bit_length() - 1
    for match in QUOTE.finditer(text, position):
        if match[0][-1] == "\n":
            return match.start()
        if match[0][-1] != opening[-1]:
            continue
        slashes = len(match[0]) - 1
        for _ in range(depth + 1):
            if slashes % 2 == 0:
                return max(match.start(), match.end() - len(opening))
            slashes //= 2
    return len(text)


def region(text: str, position: int, ends: dict[int, int | None]) -> int:
    """Конец списка или объекта. Обрезанный кончается со строкой и её вложенными строками.

    Для каждой пройденной позиции в ends остаётся конец окружающей её скобки (None, если та
    не закрыта), поэтому следующий оборванный список не просматривает тот же хвост заново.
    """
    at = position + 1
    levels: list[list[int]] = [[]]
    while levels:
        end = ends.get(at)
        if at not in ends:
            levels[-1].append(at)
            match = BRACKET.search(text, at)
            if match and match[0] in ("[", "{"):
                levels.append([])
                at = match.end()
                continue
            if match and match[0] not in ("]", "}"):
                at = min(closing(text, match.end(), match[0]) + len(match[0]), len(text))
                continue
            end = match.end() if match else None
        if end is None:
            break
        ends.update(dict.fromkeys(levels.pop(), end))
        at = end
    for level in levels:
        ends.update(dict.fromkeys(level))
    if found := ends[position + 1]:
        return found
    rest = INDENTED.match(text, position)
    return rest.end() if rest else len(text)


def block(text: str, name: int, position: int) -> tuple[int, int] | None:
    """Строки YAML с большим отступом, чем у имени, либо пункты списка на его уровне."""
    line = text.rfind("\n", 0, name) + 1
    lead = re.match(r"[ \t]*(?:- )?", text[line:name])
    width = lead.end() if lead else 0
    found = None
    position = text.find("\n", position) + 1
    while 0 < position < len(text):
        end = text.find("\n", position)
        end = len(text) if end < 0 else end
        row = text[position:end].rstrip()
        indent = len(row) - len(row.lstrip())
        if row:
            if indent < width or indent == width and not row.lstrip().startswith("- "):
                break
            found = found[0] if found else position + indent, position + len(row)
        position = end + 1
    return found


def enclosing(text: str, name: int, position: int, *, quoted: bool) -> int:
    """Конец заголовка в кавычках команды или в отдельной строке."""
    before = re.search(r"""\\*["'`]\Z""", text[max(0, name - 12) : name])
    if before and not quoted:
        return closing(text, position, before[0])
    match = LINE_END.search(text, position)
    return match.start() if match else len(text)


def marker(kind: str, data: str) -> str:
    size = len(re.findall(r"[A-Za-z0-9+/_-]", data)) * 3 // 4
    return f"[медиа {kind or 'base64'}, {size} байт]"


def mixed(run: str) -> bool:
    """Заглавные, строчные и цифры встречаются часто, в отличие от путей и имён."""
    return all(
        len(re.findall(group, run)) > len(run) * share
        for group, share in (("[A-Z]", 0.12), ("[a-z]", 0.12), ("[0-9]", 0.03))
    )


def wordy(run: str) -> bool:
    """Имена классов и пути состоят из слов, случайные данные — нет."""
    return sum(map(len, re.findall(r"[a-z]{3,}", run))) > len(run) * 0.5


def rows(text: str, position: int, width: int = 0, *, loose: bool = False) -> int:
    """Конец строк base64 равной ширины. Последняя может быть короче."""
    end = position
    while match := ROW.match(text, position):
        row = match[1]
        short = len(row) < (width or 40)
        ending = len(row) >= 16 or row.endswith("=") or not (len(row) % 4 or WORD.fullmatch(row))
        if width and len(row) > width or short and not (ending or loose):
            break
        data = not len(row) % 4 and not wordy(row) and re.search(r"\d|[a-z][A-Z]", row)
        if match[2] and not (data or row.endswith("=")):
            break
        end = match.end()
        width = width or len(row)
        following = BREAK.match(text, end)
        if len(row) < width or row.endswith("=") or not following:
            break
        position = following.end()
    return end


def pair(text: str, match: re.Match[str]) -> Span:
    """Заголовок в виде {"name": "Authorization", "value": "..."}."""
    if grade(match[2]) != "strong":
        return None
    return match.end(), closing(text, match.end(), match[1]), HIDDEN


def data_uri(text: str, match: re.Match[str]) -> Span:
    base64 = "base64" in match[2].lower()
    if not (base64 or "/" in match[1]):
        return None
    payload = (PAYLOAD if base64 else ESCAPED).match(text, match.end())
    end = payload.end() if payload else match.end()
    if base64 and not text[match.end() : end].endswith("=") and (more := SPACED.match(text, end)):
        end = more.end()
    if base64 and (following := BREAK.match(text, end)):
        last = rows(text, following.end())
        end = last if last > following.end() else end
    if end == match.end():
        return None
    return match.start(), end, marker(match[1], text[match.end() : end])


def mail_part(text: str, match: re.Match[str]) -> Span:
    blank = BLANK.search(text, match.end(), match.end() + 4000)
    if not blank:
        return None
    end = rows(text, blank.end(), loose=True)
    return (blank.end(), end, marker("", text[blank.end() : end])) if end > blank.end() else None


def media_object(text: str, match: re.Match[str]) -> Span:
    found = MEDIA_DATA.search(match[0]) if MEDIA_TAG.search(match[0]) else None
    if not found:
        return None
    end = closing(match[0], found.end(), found[2])
    data = match[0][found.end() : end]
    if not BASE64.fullmatch(data):
        return None
    kind = MIME.search(match[0])
    start = match.start()
    return start + found.end(), start + end, marker(kind[1] if kind else "", data)


def encoded_run(text: str, match: re.Match[str]) -> Span:
    run = match[1]
    kind = next((v for k, v in MAGIC.items() if run.startswith(k)), "")
    if not kind and (len(run) < 40 or run.lower() == run or HEX.fullmatch(run) or wordy(run)):
        return None
    end = match.end()
    following = BREAK.match(text, end)
    more = rows(text, following.end(), len(run)) if following else end
    tail = more - following.end() if following else 0
    random = mixed(run)
    if not (kind or random and (tail or len(run) >= 128) or tail >= len(run)):
        return None
    end = more if tail else end
    return match.start(1), end, marker(kind, text[match.start(1) : end])


def media(text: str) -> str:
    text = splice(text, DATA_URI, data_uri)
    text = splice(text, ENCODING, mail_part)
    text = splice(text, OBJECT, media_object)
    text = splice(text, RUN, encoded_run)
    return HUGE.sub(lambda m: marker("", m[0]), text)


def token(match: re.Match[str]) -> str:
    """Basic training и Bearer instruments — обычные слова."""
    value = match[3]
    if match[1].lower() == "basic":
        try:
            pair = b64decode(value + "=" * (-len(value) % 4))
        except ValueError:
            pair = b""
        private = pair.isascii() and b":" in pair or len(value) >= 16 and re.search(r"\d", value)
    else:
        private = len(value) >= 20 or re.search(r"\d|[a-z][A-Z]", value)
    return match[1] + match[2] + HIDDEN if private else match[0]


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError  # Повтор имени скрыл бы первое значение от проверки.
    return result


def dumps(value: Any, indent: int | None = None) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=indent)
    return text.encode(errors="replace").decode()


class Redact:
    """Обрабатываем собственную копию данных, не затрагивая аргументы и историю агента."""

    def __init__(self, settings: Settings):
        self.known = sorted(set(secrets(settings)), key=len, reverse=True)

    def text(self, value: str) -> str:
        for secret in self.known:
            value = value.replace(secret, HIDDEN)
        if value.lstrip()[:1] in ("{", "[", '"'):
            try:
                data = json.loads(value, object_pairs_hook=unique)
                cleaned = self.clean(data)
                # Без находок сохраняем исходное оформление.
                return value if cleaned == data else dumps(cleaned, 2 if "\n" in value else None)
            except (ValueError, RecursionError):
                pass
        value = media(PEM.sub(HIDDEN, value))
        value = URL.sub(self.url, value)
        value = splice(value, PAIR, pair)
        value = splice(value, NAME, partial(self.assignment, {}))
        value = splice(value, FLAG, self.flag)
        value = LOGIN.sub(r"\1" + HIDDEN, value)
        return FORMATS.sub(HIDDEN, BEARER.sub(token, value))

    def url(self, match: re.Match[str]) -> str:
        rest = match[2]
        if start := OAUTH_START.match(rest):
            return match[1] + start[0] + HIDDEN
        cut = re.search(r"[/?#\\]", rest)
        host, tail = (rest[: cut.start()], rest[cut.start() :]) if cut else (rest, "")
        if "@" in host:
            user, _, address = host.rpartition("@")
            host = (user if user in ("git", "") else HIDDEN) + "@" + address
        elif "@" in tail and re.match(r"[^:\[]*:(?!\d+\Z)", host):
            host, tail = HIDDEN + "@", tail.rpartition("@")[2]  # Косая черта внутри пароля.
        returned = OAUTH_RETURN.search(tail)
        coded = "code=" in tail.lower()

        def parameter(found: re.Match[str]) -> str:
            name, value = unquote(found[2]), found[3]
            level = grade(name)
            code = name.lower() in ("code", "state")
            private = level in ("strong", "weak") or level == "count" and not value.isdigit()
            if code and coded:
                private = bool(returned) or opaque(name, value)
            if not private and "%" in value:
                # Без оставшихся % вложенный адрес раскрывается только один раз.
                inner = unquote(unquote(value)).replace("%", "")
                private = self.text(inner) != inner
            return found[1] + found[2] + "=" + HIDDEN if value and private else found[0]

        return match[1] + host + PARAMETER.sub(parameter, BOT.sub(r"\1" + HIDDEN, tail))

    def assignment(self, ends: dict[int, int | None], text: str, match: re.Match[str]) -> Span:
        start, at = match.start(), match.end()
        name = match[1][-200:]
        if name[0] in "nrt" and start and text[start - 1] == "\\":
            name = name[1:]  # Буква от экранированного переноса строки.
        window = text[start - 60 : start] if start >= 60 else "\n" + text[:start]
        if name.lower() in KEYS | {"api", "доступа", "token", "tokens"} and (
            previous := PREVIOUS.search(window)
        ):
            name = f"{previous[1]} {name}"
        level = grade(name) or ("strong" if ABOUT_WHAT.search(window) else "")
        if not level or text.startswith("[медиа ", at):
            return None
        mark = match[2] if match[2] and match[2][-1] in "\"'" else ""
        if text.startswith(HIDDEN, at):
            rest = REST.match(text, at)
            return at, rest.end() if rest else at, HIDDEN
        if opened := OPEN.match(text, at):
            return self.quoted(text, opened, name, level)
        if level == "weak":
            value = REST.match(text, at, at + 200)
            if not value or not opaque(name, value[0]):
                return None
            rest = REST.match(text, at)
            return at, rest.end() if rest else value.end(), HIDDEN
        if text[at : at + 1] in ("[", "{"):
            end = region(text, at, ends)
            try:
                data = json.loads(text[at:end], object_pairs_hook=unique)
            except (ValueError, RecursionError):
                return at, end, mark + HIDDEN + mark
            hidden = self.hide(data, level)
            if hidden == data:
                return None
            new = dumps(hidden) if isinstance(hidden, (dict, list)) else mark + HIDDEN + mark
            return at, end, new
        if ":" in text[match.end(1) : at] and BLOCK.match(text, at):
            # Условие «if token:» внутри кода не начинает блок YAML.
            found = block(text, start, at) if LINE_START.search(window) else None
            return (*found, HIDDEN) if found else None
        lower = name.lower()
        if "passphrase" in lower or "cookie" in lower and COOKIE.match(text, at):
            end = enclosing(text, start, at, quoted=bool(mark))
            return (at, end, HIDDEN) if text[at:end].strip() else None
        if lower.endswith("authorization"):
            return self.authorization(text, start, at, mark)
        if scheme := SCHEME.match(text, at):
            at = scheme.end()
        value = PLAIN.match(text, at)
        if not value:
            return None
        end = value.end()
        if not mark and LINE_START.search(window) and not text.startswith(HIDDEN, at):
            # В .env и YAML значение занимает всю строку до пробела вместе со знаками.
            line = re.compile(r"\S+").match(text, at)
            end = at + len(line[0].rstrip(",;\"'`)]}")) if line else end
        raw = text[at:end]
        if (
            EMPTY.match(raw)
            or level == "count"
            and raw[0].isdigit()
            or name.isupper()
            and name.endswith("PWD")
            and raw[0] in "/~"
        ):
            return None
        return at, end, mark + HIDDEN + mark

    def quoted(self, text: str, opened: re.Match[str], name: str, level: str) -> Span:
        start, mark = opened.end(), opened[1]
        end = closing(text, start, mark)
        if end == start:
            if not text.startswith(mark * 2, end):
                return None
            start += 2 * len(mark)  # Тройные кавычки.
            end = text.find(mark * 3, start)
            end = len(text) if end < 0 else end
        if level == "weak" and not opaque(name, text[start:end]):
            return None
        return start, end, HIDDEN

    def authorization(self, text: str, name: int, at: int, mark: str) -> Span:
        if scheme := SCHEME.match(text, at):
            at = scheme.end()
        if scheme and (opened := OPEN.match(text, at)):
            # Та же кавычка перед именем закрывает пустой заголовок, а не открывает значение.
            if text.endswith(opened[1], 0, name) and not mark:
                return None
            return self.quoted(text, opened, "authorization", "strong")
        if PARAMETERS.match(text, at):
            end = enclosing(text, name, at, quoted=bool(mark))
            folded = FOLDED.match(text, end)
            return at, folded.end() if folded else end, HIDDEN
        value = PLAIN.match(text, at)
        if not value:
            return None
        end = value.end()
        second = re.compile(r"[ \t]+([^\s\"'`,;]{8,})").match(text, end)
        if not scheme and second and opaque("", second[1]):
            end = second.end()  # Незнакомая схема.
        return at, end, mark + HIDDEN + mark

    def flag(self, text: str, match: re.Match[str]) -> Span:
        if grade(match[1]) != "strong":
            return None
        if opened := OPEN.match(text, match.end()):
            return self.quoted(text, opened, match[1], "strong")
        value = re.compile(r"""[^\s"'`]+""").match(text, match.end())
        return (match.end(), value.end(), HIDDEN) if value else None

    def clean(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, ToolCallPart):
            return self.arguments(value)
        if isinstance(value, BinaryContent):
            return f"[{self.text(value.media_type)}, {len(value.data)} байт]"
        if isinstance(value, dict):
            return self.mapping(value)
        if isinstance(value, (tuple, list)):
            result = []
            flag = False
            for item in value:
                word = isinstance(item, str)
                result.append(
                    HIDDEN if flag and word and not item.startswith("-") else self.clean(item)
                )
                flag = (
                    word
                    and bool(re.fullmatch(r"--?[a-zA-Z][\w-]*", item))
                    and grade(item) == "strong"
                )
            return result
        if value is None or isinstance(value, (bool, float, int)):
            return value
        return HIDDEN

    def mapping(self, value: dict[Any, Any]) -> dict[str, Any]:
        kinds = ("media_type", "mime_type", "mimeType", "mediaType", "format")
        kind = next((value[k] for k in kinds if isinstance(value.get(k), str)), "")
        tagged = value.get("type") in ("base64", "media") or value.get("kind") == "binary"
        # Пары вида {"name": "Authorization", "value": "..."}.
        fields = {str(k).lower(): v for k, v in value.items()}
        named = fields.get("name") or fields.get("key")
        pair = grade(named) if isinstance(named, str) and "value" in fields else ""
        result: dict[str, Any] = {}
        new: Any
        for raw, item in value.items():
            name = str(raw)
            level = grade(name) or (pair if name.lower() == "value" else "")
            word = isinstance(item, str)
            if name in ("data", "blob", "bytes") and (
                tagged or word and MEDIA_KIND.fullmatch(kind) and BASE64.fullmatch(item)
            ):
                # По ключу data SDK сам загрузил бы содержимое.
                name = "media"
                new = marker(self.text(kind), item if word else "")
            elif name == "properties" and isinstance(item, dict):
                new = {
                    self.text(str(k)): self.schema(v)
                    if grade(str(k)) in ("strong", "count")
                    else self.clean(v)
                    for k, v in item.items()
                }
            elif name in MEDIA_KEYS and word and opaque(name, item):
                new = marker(self.text(kind), item)
            elif level in ("strong", "count"):
                new = self.hide(item, level)
            elif level == "weak" and word and opaque(name, item):
                new = HIDDEN
            else:
                new = self.clean(item)
            result[self.text(name)] = new
        return result

    def hide(self, value: Any, level: str) -> Any:
        """Значение поля с секретным именем. Описание поля в схеме остаётся."""
        if value is None or isinstance(value, bool) or value in ("", [], {}):
            return value
        if isinstance(value, dict) and (
            SCHEMA_TYPE.search(str(value.get("type"))) or "anyOf" in value
        ):
            return self.schema(value)
        if level == "count":
            if isinstance(value, (int, float)):
                return value
            if isinstance(value, dict):
                return {self.text(str(k)): self.hide(v, level) for k, v in value.items()}
        return HIDDEN

    def schema(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self.schema(v) for v in value]
        if not isinstance(value, dict):
            return self.hide(value, "strong")
        result: dict[str, Any] = {}
        for key, item in value.items():
            if key == "properties" and isinstance(item, dict):
                result[key] = {self.text(str(k)): self.schema(v) for k, v in item.items()}
            elif key in SCHEMA_PARTS:
                result[key] = self.schema(item)
            else:
                result[self.text(str(key))] = (
                    self.clean(item)
                    if SCHEMA_TEXT.fullmatch(str(key))
                    else self.hide(item, "strong")
                )
        return result

    def arguments(self, call: ToolCallPart) -> Any:
        if isinstance(call.args, str):
            try:
                return self.clean(json.loads(call.args))
            except ValueError:
                return self.text(call.args)
        return self.clean(call.args or {})

    def response(self, message: ModelResponse) -> dict[str, Any]:
        result: dict[str, Any] = {"role": "assistant", "content": self.text(message.text or "")}
        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "type": "function",
                    "id": self.text(call.tool_call_id),
                    "function": {
                        "name": self.text(call.tool_name),
                        "arguments": json.dumps(self.arguments(call), ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ]
        return result

    def history(self, messages: list[ModelMessage]) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, ModelResponse):
                history.append(self.response(message))
                continue
            if message.instructions:
                history.append({"role": "system", "content": self.text(message.instructions)})
            for part in message.parts:
                if isinstance(part, SystemPromptPart):
                    history.append({"role": "system", "content": self.text(part.content)})
                elif isinstance(part, UserPromptPart):
                    content = part.content
                    text = (
                        self.text(content)
                        if isinstance(content, str)
                        else "\n".join(self.clean(p) for p in content)
                    )
                    history.append({"role": "user", "content": text})
                elif isinstance(part, ToolReturnPart):
                    history.append(
                        {
                            "role": "tool",
                            "name": self.text(part.tool_name),
                            "tool_call_id": self.text(part.tool_call_id),
                            "content": self.clean(part.content),
                        }
                    )
        return history

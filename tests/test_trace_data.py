"""Очистка текста перед экспортом. Все секреты и вложения вымышлены."""

import base64
import json
import time
from copy import deepcopy
from typing import Any

import pytest
from pydantic import SecretStr

from ganesha.config import Settings
from ganesha.memory import WriteMemory
from ganesha.office import Calendar, Gmail
from ganesha.trace_data import Redact

JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF" + bytes(range(256)) + b"\xff\xd9"
ENCODED = base64.b64encode(JPEG).decode()


def folded(width: int, eol: str = "\n") -> str:
    return eol.join(ENCODED[i : i + width] for i in range(0, len(ENCODED), width))


def leaked(text: str) -> bool:
    """Любой заметный кусок вложения, в том числе конец последней строки."""
    return ENCODED[-8:] in text or any(
        ENCODED[i : i + 12] in text for i in range(len(ENCODED) - 11)
    )


@pytest.fixture
def redact(settings: Settings) -> Redact:
    return Redact(settings)


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Token DROP",
        "Authorization: ApiKey company/DROP",
        'Authorization: Token token="DROP", nonce="DROP"',
        'Authorization: Digest username="Max", realm="r", response="DROP"',
        'Authorization: Digest username="Max",\n  response="DROP"',
        'Authorization: Bearer "DROP"',
        "Authorization: ApiKey 'DROP'",
        "-H 'Authorization: Token \"DROP\"'",
        "Proxy-Authorization: Basic RFJPUDpEUk9Q",
        "authorization=DROP",
        "X-aPi-kEy: DROP",
        "CoOkIe: abc=DROP",
        "aUtHoRiZaTiOn: aPiKeY DROP",
        "Proxy-AuthoRization: Token DROP",
        "sEt-cOOkiE: abc=DROP; Path=/",
        "x-AuTh-ToKeN: DROP",
        "service_account_key=DROP",
        "X-Api-Key: Bearer DROP",
        "X-Amz-Signature: 12345DROP",
        "serviceAccountKey: DROP",
        '{"Name": "X-aPi-kEy", "Value": "DROP"}',
        "curl -H 'Authorization: Bearer DROP' https://example.test/",
        "Bearer DROP-123",
        "Set-Cookie: sid=DROP; Path=/; token=DROP",
        "postgresql+psycopg://max:DROP@db.test/app",
        "postgres://max:DR/DROP@db.test/app",
        "redis://:DROP@cache.test:6379/0",
        r"https:\/\/max:DROP@example.test\/x",
        "https://api.telegram.org/file/bot123456:DROP/photos/file_1.jpg",
        "https://api.telegram.org/bot123456%3ADROP/getMe",
        "https://example.test/cb?code=DROP&state=DROP",
        "https://example.test/oauth/callback?code=DROP",
        "https://b.test/f?X-Amz-Credential=DROP&X-Amz-Signature=DROP&X-Amz-Date=1",
        "https://blob.test/f?sv=1&sig=DROP",
        "https://example.test/?next=https%3A%2F%2Fa.test%2F%3Ftoken%3DDROP",
        "https://example.test/#access_token=DROP&expires_in=1",
        "https://maps.test/?key=DROP",
        "pwd: DROP",
        "passphrase: DROP horse DROP staple",
        "секрет: company/DROP",
        "**Пароль:** DROP",
        "Пароль от почты: DROP",
        "openai api key: DROP",
        "API ключ: DROP",
        "deploy --password DROP --verbose",
        "deploy --api-key='DROP DROP' --verbose",
        '["deploy", "--password", "DROP"]',
        "curl -u max:DROP https://example.test/",
        "tavilyApiKey=DROP",
        "AWS_SECRET_ACCESS_KEY=DROP&DROP,DROP",
        "export STRIPE_API_KEY_2=DROP",
        'config.db.password = "DROP DROP"',
        'password = b"DROP"',
        "client_secret=SecretStr('DROP')",
        "tokens: ['DROP', 'DROP']",
        "TOKEN: |\n  DROP\n  DROP",
        "  TOKEN: >-\n    DROP\n\n    DROP",
        "credentials:\n  - DROP\n  - DROP",
        '{"credentials": {"nested": ["company/DROP"]}}',
        'log {"credentials": {"nested": ["company/DROP"]}}',
        'log {"credentials": ["company/DROP", "обрезано',
        '{"headers": [{"name": "Authorization", "value": "Token DROP"}]}',
        '{"password": 73501973, "secret": "DROP"}',
        r'{"args": "{\"password\": \"a\\\"DROP\"}"}',
        r'log {"args": "{\"accessToken\": \"a\\\"DROP\"}"}',
        r"{\"access_token\":\"DROP\"}",
        r'log "line\nPASSWORD=DROP"',
        '{"password": "DROP", "password": "x"}',
        "key: -----BEGIN RSA PRIVATE KEY-----\nDROP\n-----END RSA PRIVATE KEY-----",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\nDROP\n-----END PGP PRIVATE KEY BLOCK-----",
    ],
)
def test_secrets_are_hidden(redact: Redact, text: str) -> None:
    around = f"Привет, Макс!\n{text}\nВстреча в 12:30, зал №5."
    for value in (text, around, {"note": [around]}, json.dumps({"note": around})):
        result = json.dumps(redact.clean(value), ensure_ascii=False)
        for secret in ("DROP", "RFJPUDpEUk9Q", "73501973"):
            assert secret not in result, result
    result = redact.text(around)
    assert result.startswith("Привет, Макс!\n") and result.endswith("\nВстреча в 12:30, зал №5.")
    assert redact.text(result) == result


@pytest.mark.parametrize(
    "token",
    [
        "AKIA" + "Z9" * 8,
        "1//0g" + "aB3-_" * 8,
        "ya29." + "aB3" * 9,
        "AIza" + "aB3" * 11,
        "GOCSPX-" + "aB3" * 9,
        "sk-proj-" + "aB3" * 9,
        "ghp_" + "aB3" * 12,
        "123456789:" + "aB3-_" * 7,
        "eyJhbGciOiJub25l.eyJzdWIiOiIx.c2ln",
    ],
)
def test_known_formats(redact: Redact, token: str) -> None:
    for text in (f"Вот {token} и всё", f"({token})", f"x={token}&y=1"):
        assert token not in redact.text(text)
    assert redact.text(f"Вот {token} и всё") == "Вот [скрыто] и всё"
    assert token not in json.dumps(redact.clean({"key": token, "list": [token]}))


def test_settings_secrets(settings: Settings) -> None:
    settings.mcp_tokens = {"https://docs.test/mcp": SecretStr("plain-value")}
    settings.telegram_bot_token = SecretStr('quo"te\\секрет')
    redact = Redact(settings)
    raw = 'plain-value quo"te\\секрет'
    for value in (raw, json.dumps(raw), "log " + json.dumps({"a": raw}), {raw: [raw]}):
        result = json.dumps(redact.clean(value), ensure_ascii=False)
        assert "plain-value" not in result and "quo" not in result


@pytest.mark.parametrize(
    "text",
    [
        "Basic training, basic research and Basic JavaScript. Bearer instruments.",
        "Спасибо!\nSignature: Regards, Max",
        "https://events.invalid/book?code=Vienna",
        "https://example.test/list?page_token=abc&q=token#part",
        "ssh://git@example.test/repo.git и https://medium.test/@max",
        "https://example.test:8080/@max",
        "max_tokens=8192, input_tokens: 512, tokens: 77",
        "password: null, token: None",
        "PWD=/home/max/project",
        "if token:\n    print('Привет')\ndef load() -> SecretStr:\n    return read()",
        "key: knowledge/vienna",
        "curl -H 'Authorization: Bearer ' -X GET 'https://example.test/'",
        "Поле page_token продолжает список, nextPageToken пуст.",
        "Сброс пароля: откройте настройки. Token type: Bearer",
        "sha256sum:\n" + "\n".join(f"{i:064x}" for i in range(3)),
        "import com/example/Service\n" * 4,
        "ThisIsAVeryLongJavaClassNameForTheSpringFrameworkBean\n" * 3,
        "src/ganesha/module01/VeryLongDirectoryName/FileName01\n" * 3,
        "key: vienna-trip-2026-december, key=Vienna-2026-12-22-plan",
        '{"key": "identity", "body": "Пишу\\nпросто",  "n": 1.50}',
    ],
)
def test_useful_text_is_kept(redact: Redact, text: str) -> None:
    around = f"До вставки.\n{text}\nПосле вставки."
    assert redact.text(text) == text and redact.text(around) == around
    assert redact.clean({"note": [text]}) == {"note": [text]}


def test_tool_schemas_and_memory_names(redact: Redact) -> None:
    for tool in (Gmail, Calendar, WriteMemory):
        schema = tool.definition().parameters_json_schema
        before = deepcopy(schema)
        assert redact.clean(schema) == schema == before
        assert json.loads(redact.text(json.dumps(schema))) == schema
    call = {"key": "knowledge/api-token", "previous": 0, "body": "Живёт в Вене"}
    assert redact.clean(call) == call
    field = {"type": "string", "description": "Ключ сервиса", "minLength": 8}
    schema = {"type": "object", "properties": {"api_key": field | {"default": "DROP"}}}
    for result in (
        redact.clean(schema),
        json.loads(redact.text(json.dumps(schema))),
        json.loads(redact.text("schema\n" + json.dumps(schema)).partition("\n")[2]),
    ):
        assert result["properties"]["api_key"] == field | {"default": "[скрыто]"}


def letter(width: int, eol: str) -> str:
    return eol.join(
        [
            "Subject: билет",
            'Content-Type: multipart/mixed; boundary="b1"',
            "",
            "--b1",
            "Content-Type: text/plain; charset=utf-8",
            "",
            "Билет во вложении. Regards, Max",
            "--b1",
            "Content-Transfer-Encoding: base64",
            'Content-Type: image/jpeg; name="ticket.jpg"',
            "",
            folded(width, eol),
            "--b1--",
            "Конец письма",
        ]
    )


@pytest.mark.parametrize("eol", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("width", [64, 76])
def test_folded_media(redact: Redact, width: int, eol: str) -> None:
    mail, block = letter(width, eol), folded(width, eol)
    short = ENCODED[:40]
    quoted = eol.join("> " + row for row in ["Привет", *block.split(eol), "Пока"])
    small = json.dumps({"type": "base64", "media_type": "image/jpeg", "data": short})
    cases = {
        mail: ("Билет во вложении. Regards, Max", "ticket.jpg", "--b1--", "Конец письма"),
        f"exit=0{eol}{block}{eol}done": ("exit=0", "done"),
        f"Фото: data:image/jpeg;base64,{block}{eol}Подпись": ("Фото:", "image/jpeg", "Подпись"),
        f'<img src="data:image/jpeg;base64,{ENCODED}" alt="Вена">': ("image/jpeg", "Вена"),
        f"До {ENCODED} после": ("До ", " после"),
        f"Фото: data:image/jpeg;base64,{block}. После": ("Фото:", ". После"),
        f"{mail.partition('--b1--')[0].rstrip()} после": ("ticket.jpg", " после"),
        f"exit=0{eol}{block} после": ("exit=0", " после"),
        quoted: ("Привет", "Пока"),
        block[: (width + len(eol)) * 3 + 20] + "… [обрезано]": ("[обрезано]",),
        eol.join(block.split(eol)[1:]) + f"{eol}{eol}далее": ("далее",),
        small: ("image/jpeg", "байт"),
        small[:-8]: ("image/jpeg",),
    }
    for text, kept in cases.items():
        logged = "INFO tool " + json.dumps({"body": text}, ensure_ascii=False)
        nested = "INFO " + json.dumps({"args": logged}, ensure_ascii=False)
        for variant in (text, logged, nested):
            result = redact.text(variant)
            assert not leaked(result) and "[медиа" in result, result
            for part in kept:
                assert part in result, result


@pytest.mark.parametrize("name", ["", ";name=study%20draft.jpg", ';name="study draft.jpg"'])
@pytest.mark.parametrize("cut", [0, 12, 76])
def test_data_uri_with_parameters(redact: Redact, name: str, cut: int) -> None:
    link = f"data:image/jpeg{name};base64,{ENCODED[:cut]} {ENCODED[cut:]}"
    for text in (link, f"Look: {link} and then", f"Фото ({link}). После"):
        for variant in (text, "INFO " + json.dumps({"a": text})):
            assert not leaked(redact.text(variant))
        result = redact.text(text)
        before, _, after = text.partition(link)
        assert result.startswith(before + "[медиа image/jpeg, ") and result.endswith("]" + after)


@pytest.mark.parametrize(
    "value",
    [
        {"type": "base64", "media_type": "image/jpeg", "data": ENCODED[:40]},
        {"type": "media", "mime_type": "image/jpeg", "data": ENCODED[:40]},
        {"type": "image", "mimeType": "image/jpeg", "data": ENCODED},
        {"inline_data": {"mime_type": "image/jpeg", "data": ENCODED[:40]}},
        {"uri": "file://x", "mimeType": "image/jpeg", "blob": ENCODED[:40]},
        {"image_url": {"url": "data:image/jpeg;base64," + ENCODED[:40]}},
    ],
)
def test_structured_media(redact: Redact, value: dict[str, Any]) -> None:
    source = {"content": [value, {"type": "text", "text": "Подпись"}]}
    before = deepcopy(source)
    text = json.dumps(redact.clean(source), ensure_ascii=False)
    assert not leaked(text) and "image/jpeg" in text and "байт" in text and "Подпись" in text
    # SDK сам загружает словари с data как медиа, поэтому такого ключа не остаётся.
    assert '"data"' not in text and source == before
    table = {"format": "csv", "data": "город,дата\nВена,12"}
    assert redact.clean(table) == table


PIECES = """data:|data:a/b;|eyJ-|eyJ.|eyJa.b|Обычный текст письма, 12:30. |key:|key:/|token:[
token:"|tokens:{|[|{"a":|\\|\\"|https://a|a@b:|://?a=%25|%25|Content-Transfer-Encoding: base64\\n
password|a-|-----BEGIN |Cookie: |authorization: digest |TOKEN: \\n |--password |1234567:|sk-
Basic |&token=|\\n|password for |AAAA|Aa1/|= |{|<"'>|key:"|token: a |cookie=a"|-u """.replace(
    "\n", "|"
)


# Перевод строки обрывает кавычки и списки, поэтому те же повторы проверяем и построчно.
LINES = [piece + "\\n" for piece in PIECES.split("|")]
LINES += ["token:[\\n'''", '"""token:[\\n', "'token:[ \\n"]
LINES += ["src/ganesha/module01/VeryLongDirectoryName/FileName01\\n", "&state=vienna"]
LINES += ["ThisIsAVeryLongJavaClassNameForTheSpringFrameworkBean\\n", "data:a/b;base64,AAAA "]
LINES += ['log {"token":["\\n', 'token:["a", {\\n', "token:['a]\\n", 'tokens:{"a":[1\\n']


@pytest.mark.parametrize("piece", PIECES.split("|") + LINES)
def test_cost_is_linear(redact: Redact, piece: str) -> None:
    piece = piece.replace("\\n", "\n")

    def cost(size: int) -> float:
        text = (piece * (size // len(piece) + 1))[:size]
        text = "https://event.invalid/book?p=1" + text if piece.startswith("&") else text
        best = 9.0
        for _ in range(3):
            started = time.process_time()
            redact.text(text)
            best = min(best, time.process_time() - started)
        return best

    small, large = cost(32 * 1024), cost(128 * 1024)
    # Линейный рост даёт 4, квадратичный 16.
    assert large < max(0.05, small * 9), (small, large)


def test_long_text_is_not_cut(redact: Redact) -> None:
    text = "Письмо из Вены, 12:30. " * 20_000 + "Прошу ответить"
    assert redact.text(text) == text
    assert redact.text(text + "\npassword: DROP") == text + "\npassword: [скрыто]"

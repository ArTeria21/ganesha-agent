"""Основание для работы с навыком. Содержимое пакета никогда не даёт прав."""

import re
import sqlite3
from dataclasses import dataclass

from .inbox import Input
from .packages import SLUG

COMMAND = re.compile(
    r"^(?:(?:ganesha|ганеша|да|пожалуйста|давай|можешь)[, ]+)*"
    r"(отключи|включи|удали|откати|верни|disable|enable|delete|rollback)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Order:
    action: str
    instruction: str
    name: str


def owner_request(db: sqlite3.Connection, job: int, *, superseded: bool = False) -> Input | None:
    row = db.execute(
        """SELECT payload,source FROM inbox
        WHERE id=? AND actor='owner' AND ((status='running' AND stop IS NULL)
        OR (? AND status='superseded')) AND NOT EXISTS (SELECT 1 FROM media WHERE job=inbox.id)""",
        (job, superseded),
    ).fetchone()
    if not row:
        return None
    message = Input.model_validate_json(row[0])
    if row["source"].startswith("telegram:") and "unquoted" not in message.model_fields_set:
        return None
    return message if message.unquoted and not message.reply_media and message.text else None


def history_request(db: sqlite3.Connection, job: int, skill: str) -> bool:
    item = owner_request(db, job)
    if not item:
        return False
    value = item.text.lower().strip()
    if not re.match(
        r"^(?:(?:пожалуйста|ганеша)[, ]+)*(?:покажи|сравни|открой|прочитай|дай|посмотри|"
        r"можешь показать|что изменилось|чем отличаются|какие|какая|какой|show|compare)\b",
        value,
    ):
        return False
    # Просьба должна относиться к самому пакету. «Сравни файлы с помощью
    # навыка X» запрашивает обычное применение, без доступа к архиву.
    return bool(
        re.search(
            r"\b(?:верси\w*|редакци\w*|истори\w*|содержим\w*|отличи\w*|изменени\w*|"
            r"изменилось|отч[её]т\w*|оригинал\w*|исходни\w*|разниц\w*|файл\w*|diff|version|history)"
            r"(?:\s+(?:проверки|адаптации|в|у|для|of|и|№?\d+)){0,3}"
            r"(?:\s+(?:навык[ае]?|скилл?[ае]?|skill))?"
            rf"\s+[\x60\"«']*{re.escape(skill)}(?![\w-])",
            value,
        )
    )


def order(db: sqlite3.Connection, job: int) -> Order | None:
    """Только управление уже установленными версиями. Установку выбирает модель."""
    message = owner_request(db, job)
    if not message:
        return None
    line = message.text.strip()
    match = COMMAND.match(line)
    if not match or re.search(
        r"\b(?:не сейчас|отмена|передумал[а]?)\b|(?:^|[,.!:])\s*"
        r"(?:нет|не надо|не делай|не удаляй|не устанавливай)[.! ]*$",
        line.lower(),
    ):
        return None
    target = line[match.end() :].lstrip(" ,")
    target = re.sub(
        r"^(?:(?:мне|пожалуйста|мой|этот|вот|новый|ещё|свой|себе|простой|новенький|небольшой|полезный|для меня|для себя|и адаптируй)[, ]+)+",
        "",
        target,
        flags=re.IGNORECASE,
    )
    kind = re.match(r"(?:навык|скилл?|skill)\b", target, re.IGNORECASE)
    if not kind:
        return None
    detail = target[kind.end() :].strip(" ,.?!")
    action = {
        "отключи": "disable",
        "включи": "enable",
        "удали": "delete",
        "откати": "rollback",
        "верни": "rollback",
        "disable": "disable",
        "enable": "enable",
        "delete": "delete",
        "rollback": "rollback",
    }[match[1].lower()]
    named = re.match(rf"[`\"«']*({SLUG})(?=$|[\s\x60\"»',.:?!])", detail)
    if not named:
        return None
    after = detail[named.end() :].lstrip("\x60\"»' ,:").lower()
    if action == "delete" and after not in (
        "",
        "пожалуйста",
        "полностью",
        "навсегда",
        "со всеми версиями",
    ):
        return None
    return Order(action, line, named[1])

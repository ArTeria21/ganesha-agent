"""Основание для работы с навыком. Содержимое пакета никогда не даёт прав."""

import re
import sqlite3
from dataclasses import dataclass

from .inbox import Input
from .packages import SLUG
from .tools import Rejected

QUESTION = re.compile(
    rf"(Создать|Установить|Обновить) навык ({SLUG})(?: (https://github\.com/[^\s?]+))?\?"
)
PERMISSION = {
    "Создать": ("создай", "создавай"),
    "Установить": ("установи", "устанавливай", "поставь"),
    "Обновить": ("обнови", "обновляй", "измени"),
}
COMMAND = re.compile(
    r"^(?:(?:ganesha|ганеша|да|пожалуйста|давай|можешь)[, ]+)*"
    r"(?:(?:проверь|скачай|адаптируй) и )?"
    r"(установи|поставь|подключи|добавь|создай|сделай|напиши|обнови|измени|дополни|исправь|"
    r"отключи|включи|удали|откати|верни|install|create|update|disable|enable|delete|rollback)\b",
    re.IGNORECASE,
)


def proposal(answer: str, shown: str) -> re.Match[str] | None:
    if not shown.strip():
        return None
    last = QUESTION.fullmatch(shown.strip().splitlines()[-1].strip())
    if not last:
        return None
    words = answer.lower().strip().rstrip(".!")
    if re.sub(r"^да[, ]+", "", words).removesuffix(" навык") in PERMISSION[last[1]]:
        return last
    return None


@dataclass(frozen=True)
class Order:
    action: str
    instruction: str
    url: str
    name: str = ""
    refresh: bool = False

    def names(self, skill: str) -> bool:
        if self.name:
            return self.name == skill
        body = self.instruction.lower().replace(self.url.lower(), "")
        return bool(re.search(rf"(?<![\w-]){re.escape(skill)}(?![\w-])", body))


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
    from .consent import verified

    message = owner_request(db, job)
    if not message:
        return None
    line = message.text.strip()
    if db.execute("SELECT 1 FROM decisions WHERE job=? AND kind='skill'", (job,)).fetchone():
        try:
            _, seen = verified(db, job)
        except Rejected:
            return None
        if not (approved := proposal(line, seen.text)):
            return None
        return Order(
            "update" if approved[1] == "Обновить" else "install",
            seen.text,
            approved[3] or "",
            approved[2],
        )

    match = COMMAND.match(line)
    if not match or re.search(
        r"\b(?:не сейчас|отмена|передумал[а]?)\b|(?:^|[,.!:])\s*"
        r"(?:нет|не надо|не делай|не удаляй|не устанавливай)[.! ]*$",
        line.lower(),
    ):
        return None
    urls = [u.rstrip(".,)!;") for u in re.findall(r"https?://[^\s<>]+", line)]
    target = line[match.end() :].lstrip(" ,")
    target = re.sub(
        r"^(?:(?:мне|пожалуйста|мой|этот|вот|новый|ещё|свой|себе|простой|новенький|небольшой|полезный|для меня|для себя|и адаптируй)[, ]+)+",
        "",
        target,
        flags=re.IGNORECASE,
    )
    kind = re.match(r"(?:навык|скилл?|skill)\b", target, re.IGNORECASE)
    verb = match[1].lower()
    if verb in ("создай", "сделай", "напиши", "create", "дополни", "исправь", "измени"):
        urls = []
    if len(urls) > 1 or (not kind and not target.startswith("https://github.com/")):
        return None
    detail = target[kind.end() :].strip(" ,.?!") if kind else target
    if not detail:
        return None
    action = {
        "обнови": "update",
        "измени": "update",
        "дополни": "update",
        "исправь": "update",
        "отключи": "disable",
        "включи": "enable",
        "удали": "delete",
        "откати": "rollback",
        "верни": "rollback",
        "disable": "disable",
        "enable": "enable",
        "delete": "delete",
        "rollback": "rollback",
        "update": "update",
    }.get(verb, "install")
    if not kind and verb not in ("установи", "поставь", "install"):
        return None
    url = urls[0] if urls else ""
    if url and not url.startswith("https://github.com/"):
        return None
    named = re.match(rf"[`\"«']*({SLUG})(?=$|[\s\x60\"»',.:?!])", detail)
    name = (
        named[1] if named and named[1] not in ("for", "to", "from", "on", "https", "github") else ""
    )
    after = detail[named.end() :].lstrip("\x60\"»' ,:").lower() if named else ""
    # Удаление необратимо. Только однозначная команда без продолжения.
    if action == "delete" and (
        not name or after not in ("", "пожалуйста", "полностью", "навсегда", "со всеми версиями")
    ):
        return None
    # Источник задаётся сразу после имени. Последующая просьба показать
    # разницу его не меняет, как и слово GitHub внутри задания на местную правку.
    refresh = (
        verb in ("обнови", "update")
        and bool(name)
        and (
            after in ("", "пожалуйста")
            or bool(
                re.match(
                    r"^(?:пожалуйста[, ]+)?(?:(?:с|из|from) github|до последней версии)\b", after
                )
            )
        )
    )
    return Order(action, line, url, name, refresh)

"""Настройки конкретной установки. В файл попадают только явные правки владельца."""

import asyncio
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from .config import Settings
from .db import APP_ID, Database
from .files import atomic_write, read_regular
from .json_data import json_object

KEYS = {
    "openai_api_key": "OpenAI",
    "openrouter_api_key": "OpenRouter",
    "anthropic_api_key": "Anthropic",
    "google_api_key": "Gemini",
    "parallel_api_key": "Parallel",
    "telegram_bot_token": "Telegram",
    "google_client_secret": "Секрет Google Web",
}
OPTIONS = KEYS.keys() | {
    "mcp_tokens",
    "a2a_peers",
    "a2a_server",
    "coder",
    "pi_model",
    "coding_seconds",
    "evolution",
    "local_shell",
    "google_client_id",
    "google_port",
    "google_redirect_uri",
    "telegram_owner_id",
    "timezone",
    "voice_mode",
    "native_audio_models",
    "image_model",
    "background_budget_usd",
    "parallel_rates",
    "parallel_region",
    "tariffs",
}
FILENAME = "settings.json"


def variable(name: str) -> str:
    return str(Settings.model_fields[name].validation_alias or "GANESHA_" + name.upper())


def exported(name: str) -> bool:
    return any(key.upper() == variable(name) and value for key, value in os.environ.items())


def private_bytes(path: Path, limit: int = 131072) -> bytes:
    if path.is_symlink() or path.parent.is_symlink() or path.stat().st_mode & 0o077:
        raise PermissionError("Ожидается приватный файл 600 в каталоге 700")
    data = read_regular(path.parent.resolve(strict=True) / path.name, limit, object_store=True)
    if len(data) > limit or path.stat().st_nlink != 1:
        raise PermissionError("Проверьте размер и ссылки приватного файла")
    return data


class _Configured(Settings, validate_assignment=True):
    """Проверяем каждую правку после чтения окружения. Таблицы тарифов заменяются целиком."""


@dataclass
class Installation:
    home: Path
    standalone: bool
    saved: dict[str, Any] = field(repr=False)
    previous: str | None

    @classmethod
    def load(cls, root: Path | None) -> "Installation":
        if root is None:
            home = Settings().home
        else:
            try:
                home = Settings.absolute(root)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from None
        file = home / FILENAME
        if not file.exists() and not file.is_symlink():
            return cls(home, root is not None, {}, None)
        raw = private_bytes(file)
        try:
            values = json_object(raw.decode("utf-8"))
            if not values.keys() <= OPTIONS:
                raise ValueError
        except (ValueError, TypeError):
            raise RuntimeError(
                "Неверный формат settings.json. Проверьте копию настройки."
            ) from None
        return cls(home, root is not None, values, sha256(raw).hexdigest())

    def settings(self, changes: dict[str, Any] | None = None) -> Settings:
        values = self.saved | (changes or {})
        if not values.keys() <= OPTIONS:
            raise ValueError("Неизвестный параметр")
        params: dict[str, Any] = {"_env_file": None} if self.standalone else {}
        result = _Configured(home=self.home, **params)
        for key, value in values.items():
            if not exported(key):
                setattr(result, key, value)
        return result


@dataclass(frozen=True)
class Choices:
    models: dict[str, str] = field(default_factory=dict)
    bot: int | None = None
    owner: int | None = None
    findings_topic: int | None = None


def current(db: sqlite3.Connection) -> Choices:
    models = dict(
        db.execute("SELECT profile,model FROM preferences WHERE profile IN ('chat','background')")
    )
    # Мастер показывает настройки и до подтверждения миграции.
    topic = "findings_topic" if db.execute("PRAGMA user_version").fetchone()[0] >= 18 else "NULL"
    row = db.execute(f"SELECT bot,owner,{topic} FROM telegram").fetchone()
    return Choices(models, *row) if row else Choices(models)


def preview(settings: Settings) -> Choices:
    path = settings.database
    if not path.exists():
        return Choices()
    settings.prepare(create=False)
    if path.is_symlink():
        raise PermissionError("База не может быть ссылкой")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        app = db.execute("PRAGMA application_id").fetchone()[0]
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if not app and not version and not db.execute("SELECT 1 FROM sqlite_schema").fetchone():
            return Choices()
        if app != APP_ID:
            raise RuntimeError("В выбранной папке другая база")
        if version < 5:
            raise RuntimeError("Сделайте копию и выполните ganesha init для обновления")
        return current(db)


def check_bot(choices: Choices, settings: Settings) -> None:
    if settings.telegram_bot_token:
        from aiogram.utils.token import TokenValidationError, extract_bot_id

        try:
            bot = extract_bot_id(settings.telegram_bot_token.get_secret_value())
        except (ValueError, TokenValidationError):
            raise ValueError("Проверьте формат токена Telegram") from None
        if choices.bot and choices.bot != bot:
            raise ValueError("Эта установка уже привязана к другому боту")
    if choices.owner and settings.telegram_owner_id not in (None, choices.owner):
        raise ValueError("Владелец не соответствует сохранённой привязке")


async def install(
    config: Installation,
    choices: Choices,
    changes: dict[str, Any],
    routes: dict[str, str],
) -> Settings:
    from .memory_files import start_files
    from .routing import split_model

    if not routes.keys() <= {"chat", "background"}:
        raise ValueError("Неизвестный профиль")
    for profile, route in routes.items():
        if profile == "chat" or route:
            split_model(route)
    settings = config.settings(changes)
    if settings.google_redirect_uri:
        from .google_login import application
        from .tools import ToolFailure

        try:
            application(settings)
        except ToolFailure as exc:
            raise ValueError(str(exc)) from None
    check_bot(choices, settings)
    raw = json.dumps(config.saved | changes, ensure_ascii=False, indent=2, allow_nan=False).encode()
    if len(raw) > 131072:
        raise ValueError("Слишком большой файл настроек")
    await asyncio.to_thread(settings.prepare)

    def commit(db: sqlite3.Connection) -> None:
        if current(db) != choices:
            raise RuntimeError("Модель или привязка изменились. Откройте настройки заново.")
        start_files(db, settings.home)
        db.executemany("INSERT OR REPLACE INTO preferences VALUES (?,?)", routes.items())
        if changes:
            atomic_write(settings.home / FILENAME, raw, previous=config.previous)

    async with Database(settings.database, create=True) as db:
        await db.run(commit)
    return settings

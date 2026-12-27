"""Интерактивная установка и повторная настройка без запуска рабочего бота."""

import asyncio
import os
import platform
import shlex
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import package_version
from .config import Settings
from .costs import Unavailable
from .db import Database, check_fts
from .installation import (
    KEYS,
    Choices,
    Installation,
    check_bot,
    current,
    exported,
    install,
    preview,
    variable,
)
from .json_data import json_object
from .releases import Invalid
from .routing import payment, split_model
from .terminal import Terminal, printable

if TYPE_CHECKING:
    from .schedule import ScheduleJob

LABELS = KEYS | {
    "mcp_tokens": "Ключи MCP",
    "a2a_peers": "Участники A2A",
    "a2a_server": "Сервер A2A",
    "coder": "Исполнитель CLI",
    "pi_model": "Своя модель Pi",
    "coding_seconds": "Лимит CLI, секунд",
    "evolution": "Самосовершенствование",
    "local_shell": "Команды с правами пользователя",
    "timezone": "Часовой пояс",
    "google_client_id": "ID клиента Google Web",
    "google_redirect_uri": "HTTPS callback Google",
    "google_port": "Локальный порт Google",
    "voice_mode": "Голос",
    "native_audio_models": "Модели для звука",
    "telegram_owner_id": "ID владельца",
    "background_budget_usd": "Лимит фона за сутки, USD",
    "parallel_rates": "Тарифы Parallel",
    "parallel_region": "Регион Parallel",
    "tariffs": "Тарифы моделей",
    "image_model": "Создание изображений",
    "chat": "Беседа",
    "background": "Фон",
}


def environment(home: Path) -> list[str]:
    with closing(sqlite3.connect(":memory:")) as db:
        check_fts(db)
    parent = home
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free / 2**30
    if not os.access(parent, os.W_OK | os.X_OK):
        raise PermissionError("Нет доступа к каталогу установки")
    if home.is_symlink() or home.exists() and (not home.is_dir() or home.stat().st_mode & 0o077):
        raise PermissionError("Укажите отдельную папку с правами 700")
    found: list[str] = []
    missing: list[str] = []
    for command in ("uv", "ffmpeg", "git", "codex", "pi", "bwrap", "systemctl"):
        (found if shutil.which(command) else missing).append(command)
    return [
        f"Ganesha {package_version()} · {platform.system()} {platform.machine()} · Python {platform.python_version()}",
        f"SQLite {sqlite3.sqlite_version} · FTS5 OK · свободно {free:.1f} ГиБ",
        f"Данные · {home}",
        "Есть в PATH · " + (", ".join(found) or "нет"),
        "Не найдены · " + (", ".join(missing) or "всё установлено"),
    ]


def connected(settings: Settings, choices: Choices) -> list[str]:
    from .google_auth import accounts

    codex = settings.home / "codex.json"
    try:
        labels = [a.access() for a in accounts(settings.home).values()]
        google = ", ".join(labels) or "нет профиля"
    except (OSError, ValueError):
        google = "проверьте файлы и права"
    return [
        "Codex · "
        + ("профиль есть" if codex.is_file() and not codex.is_symlink() else "нет профиля"),
        "Telegram · " + ("владелец привязан" if choices.owner else "нет привязки"),
        "Google · " + google,
    ]


async def connect(
    action: int,
    settings: Settings,
    source: Path | None = None,
    *,
    confirmed: str,
    extra: set[str] | None = None,
    binding: Choices | None = None,
) -> str:
    """Общий замок с работающей службой, без запуска обработчика сообщений."""
    settings.prepare(create=False)
    async with Database(settings.database) as store:
        if action == 0:
            from .direct import login

            await login(settings, lambda text: print(text, flush=True))
            return "Профиль Codex сохранён."
        if action == 1:
            from .service import telegram

            await telegram(store, settings, pair=True)
            return "Владелец Telegram привязан."
        if action == 7:
            from aiogram import Bot

            from .telegram import create_findings_topic

            if not settings.telegram_bot_token or not binding or not binding.owner:
                raise Unavailable("Сначала привяжите Telegram.")
            if await store.run(current) != binding:
                raise Unavailable("Привязка или тема изменились. Проверьте настройки заново.")
            if binding.findings_topic:
                return f"Тема «Находки» №{binding.findings_topic} уже сохранена."
            async with Bot(settings.telegram_bot_token.get_secret_value()) as bot:
                topic = await create_findings_topic(bot, store, settings)
            return f"Создана тема «Находки» №{topic}. Её можно выбрать для собственного времени."
        if action == 2:
            from .google_auth import desktop_login

            account = await desktop_login(
                settings.home, source, lambda url: print(url, flush=True), extra=extra
            )
            return f"Подключено · {account.access()} · {account.email}"
        if action == 4:
            from .codex_cli import device_login

            if await device_login(settings):
                return "Codex CLI подтвердил вход по подписке."
            return "Codex CLI не подтвердил доступ. Проверьте профиль и вход по коду устройства."
        from .direct import Router, probe
        from .routing import selected

        route = await store.run(lambda db: selected(db, settings, "chat"))
        if route != confirmed:
            raise Unavailable("Модель беседы изменилась. Подтвердите пробу заново.")
        async with Router(settings, store) as router:
            return await probe(router, route)


class Wizard:
    def __init__(self, screen: Terminal, config: Installation):
        self.screen = screen
        self.changes: dict[str, Any] = {}
        self.routes: dict[str, str] = {}
        self.open(config)

    def open(self, config: Installation) -> None:
        from . import snapshots

        snapshots.reviewed(config.home)
        lines = environment(config.home)
        settings = config.settings()
        choices = preview(settings)
        self.lines, self.settings, self.choices, self.config = lines, settings, choices, config
        self.changes.clear()
        self.routes.clear()

    def model(self, profile: str) -> str:
        default = self.settings.model if profile == "chat" else self.settings.background_model
        return self.routes.get(profile, self.choices.models.get(profile, default or ""))

    def edit(self, name: str, *hints: str) -> None:
        secret = name in KEYS
        if secret:
            hints = (*hints, "Минус отключит ключ. Enter сохранит прежний.")
        value = self.screen.field(LABELS[name], *hints, secret=secret)
        if not value:
            return
        new: Any = value
        if value == "-" and (
            secret
            or name
            in {
                "telegram_owner_id",
                "pi_model",
                "image_model",
                "google_client_id",
                "google_redirect_uri",
            }
        ):
            new = None
        elif name in ("tariffs", "parallel_rates"):
            new = json_object(value)
        elif name == "image_model":
            provider, model = split_model(value)
            if provider != "openrouter" or "/" not in model:
                raise Unavailable("Нужен ID изображения в OpenRouter.")
        self.change(**{name: new})

    def change(self, **updates: Any) -> None:
        for key in updates:
            if exported(key):
                raise Unavailable(f"Параметр {variable(key)} задан в окружении.")
        settings = self.config.settings(self.changes | updates)
        check_bot(self.choices, settings)
        self.settings = settings
        self.changes.update(updates)

    def choose_model(self, profile: str) -> None:
        value = self.screen.field(
            LABELS[profile],
            "Выбрано · " + (self.model(profile) or "выключено"),
            "Пример · openai-codex:gpt-6.3-astra",
            "Для API введите провайдера и ID. Для OpenRouter укажите также автора модели.",
            "Беседа будет передаваться выбранному поставщику. API платный.",
            "Чтобы отключить фон, введите off." if profile == "background" else "",
        )
        if not value:
            return
        if profile == "background" and value == "off":
            value = ""
        else:
            provider, name = split_model(value)
            if provider == "openrouter" and "/" not in name:
                raise Unavailable("Укажите полный ID модели OpenRouter.")
        self.routes[profile] = value

    def voice(self) -> None:
        n = self.screen.menu(
            "Голосовые сообщения",
            [
                "Выключить",
                "Передать звук модели беседы",
                f"OpenAI STT · {self.settings.stt_model} · платная расшифровка",
            ],
            "Для проверки записи нужен ffmpeg. Скрытого перехода на STT нет.",
        )
        if n == 1:
            current = self.settings.native_audio_models or self.model("chat")
            value = self.screen.field(
                "Нативный звук",
                "Полные маршруты через запятую.",
                "Enter выберет " + current,
                "Оригинал получит выбранная модель.",
            )
            if value is not None:
                models = [m.strip() for m in (value or current).split(",")]
                if any(split_model(m)[0] == "anthropic" for m in models):
                    raise Unavailable("Этот адаптер не передаёт звук в Anthropic.")
                self.change(voice_mode="native", native_audio_models=",".join(models))
        elif n is not None:
            self.change(voice_mode="stt" if n == 2 else "off")

    def options(self) -> None:
        names = [
            "chat",
            "background",
            "background_budget_usd",
            "voice_mode",
            "image_model",
            "parallel_region",
            "parallel_rates",
            "tariffs",
            "timezone",
            "local_shell",
            "coder",
            "pi_model",
            "coding_seconds",
            "evolution",
        ]
        index = 0
        while True:
            items = []
            for name in names:
                value = (
                    self.model(name)
                    if name in ("chat", "background")
                    else getattr(self.settings, name)
                )
                if isinstance(value, dict):
                    value = f"{len(value)} записей"
                items.append(
                    f"{LABELS[name]}  ·  {value if value is not None and value != '' else 'выкл.'}"
                )
            choice = self.screen.menu(
                "Разговор и возможности",
                items,
                "Запросы к платным API разрешаются выбором маршрута.",
                "Платный фон требует тарифа и отдельного лимита.",
                start=index,
            )
            if choice is None:
                return
            index = choice
            name = names[choice]
            if name in ("chat", "background"):
                self.choose_model(name)
            elif name == "voice_mode":
                self.voice()
            elif name == "local_shell":
                trusted = self.screen.menu(
                    "Команды Bash в беседе и собственном времени",
                    ["Изоляция в управляемой установке", "Ваши права · домашняя папка и CLI"],
                    "Ganesha получит всё, что доступно вашему пользователю, включая ключи, входы в CLI и файлы службы.",
                    "Поручения Codex и Pi, самосовершенствование и проверки сборок останутся в изоляции.",
                )
                if trusted is not None:
                    self.change(local_shell=bool(trusted))
            elif name == "evolution":
                mode = self.screen.menu(
                    "Самосовершенствование",
                    ["Выключить", "Разрешить Codex открывать PR с улучшениями"],
                    "Ganesha сможет сам поручать правки. Codex опубликует ветку и PR без вопросов.",
                    "Нужны bubblewrap и отдельные входы в evolution-cli, см. docs/operations.md.",
                    "Слияние PR и выпуск остаются за вами. У Codex отдельный расход.",
                )
                if mode is not None:
                    self.change(evolution=bool(mode))
            elif name == "coder":
                kind = self.screen.menu(
                    "Исполнитель для разработки",
                    ["Codex CLI", "Pi RPC", "Выключить"],
                    "У каждого свой профиль. Режим выключения запрещает оба CLI.",
                    "Выберите Pi только после настройки отдельного доступа и модели.",
                )
                if kind is not None:
                    self.change(coder=("codex", "pi", "off")[kind])
            elif name == "parallel_region":
                region = self.screen.menu("Регион Parallel", ["США", "Европа · без advanced"])
                if region is not None:
                    self.change(parallel_region="eu" if region else "us")
            else:
                hints = {
                    "timezone": "Зона IANA, например Europe/Vienna.",
                    "coding_seconds": "От 10 до 86 400 секунд.",
                    "pi_model": "Провайдер/модель. Отдельный биллинг Pi. Минус выключит.",
                    "image_model": "Полный платный маршрут openrouter:автор/модель. Минус выключит.",
                    "background_budget_usd": "USD за 24 часа. Ноль запрещает платный фон.",
                    "tariffs": 'Заменит таблицу. JSON по образцу {"openai:ID":{"context":64000,"input":1,"output":5}}. Укажите проверенные пределы и ставки за миллион токенов.',
                    "parallel_rates": 'Заменит таблицу. В USD за Search до 10 результатов, каждый результат сверх 10 и один URL Extract. Например {"search:fast":"0.001","search:extra":"0.001","extract:fast":"0.001"}. Сверьте текущий тариф.',
                }
                self.edit(name, hints[name])

    def credentials(self) -> None:
        names = [k for k in KEYS if k != "google_client_secret"] + ["telegram_owner_id"]
        index = 0
        while True:
            items = [
                LABELS[k] + ("  ·  задано" if getattr(self.settings, k) else "  ·  —")
                for k in names
            ]
            choice = self.screen.menu(
                "Ключи API и Telegram",
                items
                + [
                    "Google Web · вход из Telegram",
                    f"MCP · ключи для {len(self.settings.mcp_tokens)} адресов",
                    f"A2A · участники · {len(self.settings.a2a_peers)}",
                    "A2A · сервер · " + ("настроен" if self.settings.a2a_server else "выключен"),
                ],
                "Ключи необязательны. Наличие ключа не подтверждает доступ.",
                "Используйте отдельного бота. Для Codex по подписке ключ не нужен.",
                start=index,
            )
            if choice is None:
                return
            index = choice
            if choice == len(names):
                self.web_settings()
            elif choice == len(names) + 1:
                self.mcp_key()
            elif choice in (len(names) + 2, len(names) + 3):
                self.agent_profile("a2a_peers" if choice == len(names) + 2 else "a2a_server")
            else:
                name = names[choice]
                self.edit(name, "Введите " + variable(name) + ".")

    def agent_profile(self, name: str) -> None:
        value = self.screen.field(
            LABELS[name],
            "Вставьте JSON целиком по образцу " + variable(name) + " в .env.example.",
            "Минус отключит. Enter оставит прежнюю настройку.",
            "Сервер использует модель и бюджет фона."
            if name == "a2a_server"
            else "Только доверенные текстовые помощники.",
            secret=True,
        )
        if value:
            self.change(
                **{
                    name: json_object(value)
                    if value != "-"
                    else ({} if name == "a2a_peers" else None)
                }
            )

    def mcp_key(self) -> None:
        from .mcp_wire import endpoint

        address = self.screen.field(
            "Адрес MCP",
            "Точный HTTPS-адрес публичного сервера без параметров и ключей.",
            "Запись заменит таблицу из .env. Другие адреса из мастера сохранятся.",
        )
        if not address:
            return
        try:
            if endpoint(address).host == "github.com":
                raise ValueError
        except ValueError:
            raise Unavailable(
                "Для ключа нужен публичный адрес MCP по HTTPS без параметров."
            ) from None
        value = self.screen.field(
            "Ключ MCP · " + address,
            "Введите отдельный Bearer без префикса. Минус удалит ключ для этого адреса.",
            secret=True,
        )
        if not value:
            return
        saved = self.changes.get("mcp_tokens", self.config.saved.get("mcp_tokens", {})).copy()
        if value == "-":
            saved.pop(address, None)
        else:
            saved[address] = value
        self.change(mcp_tokens=saved)

    def web_settings(self) -> None:
        names = ["google_client_id", "google_client_secret", "google_redirect_uri", "google_port"]
        while True:
            choice = self.screen.menu(
                "Вход Google из Telegram",
                [LABELS[k] + (" · задано" if getattr(self.settings, k) else " · —") for k in names],
                "Нужно приложение Google Cloud типа Web application и HTTPS через обратный прокси.",
                "URI вида https://ваш-домен/oauth/google должен совпадать с настройками приложения. Минус отключит URI.",
                f"Прокси должен передавать исходный Host на 127.0.0.1:{self.settings.google_port}.",
            )
            if choice is None:
                return
            key = names[choice]
            self.edit(key, "Введите " + variable(key) + ".")

    def summary(self) -> list[str]:
        s = self.settings
        chat = self.model("chat")
        background = self.model("background")
        names = [LABELS[k] for k in self.changes | self.routes]
        lines = [
            str(s.home),
            f"Часовой пояс · {s.timezone}",
            f"Беседа · {chat} · {payment(chat)}",
            "Фон · " + (f"{background} · {payment(background)}" if background else "выключен"),
            f"Фон за сутки · {s.background_budget_usd} USD",
            s.tracing_status(),
            "Голос · "
            + {
                "off": "выключен",
                "native": s.native_audio_models,
                "stt": f"платный STT OpenAI · {s.stt_model}",
            }[s.voice_mode],
            "Поиск · "
            + (
                f"Parallel {s.parallel_region.upper()}"
                if s.parallel_api_key
                else "без ключа Parallel"
            ),
            "Команды · "
            + (
                "с правами пользователя, без изоляции"
                if s.local_shell
                else "изоляция в управляемой установке"
            ),
            f"Исполнитель · {s.coder} · {s.coding_seconds} с · Pi {s.pi_model or 'выкл.'}",
            "Изменения · " + (", ".join(names) or "только проверка и инициализация"),
        ]
        for key in KEYS:
            if key in self.changes:
                lines.append(
                    LABELS[key]
                    + (" · сохранить ключ" if self.changes[key] else " · отключить ключ")
                )
        if s.a2a_server:
            lines.append(
                f"A2A · сервер на 127.0.0.1, порт {s.a2a_server.port}. Использует модель фона."
                if background
                else "A2A · для ответов сервера выберите модель фона."
            )
        if s.voice_mode == "native" and chat not in {
            m.strip() for m in s.native_audio_models.split(",")
        }:
            lines.append("Для текущей модели звук не разрешён. Выберите её в настройках голоса.")
        if s.voice_mode == "stt" and not s.openai_api_key:
            lines.append("Для STT нужен ключ OpenAI.")
        if s.voice_mode != "off" and not shutil.which("ffmpeg"):
            lines.append("Для голоса установите ffmpeg.")
        if s.google_redirect_uri:
            from .google_login import application
            from .tools import ToolFailure

            try:
                application(s)
            except ToolFailure as exc:
                raise Unavailable(str(exc)) from None
            lines.append(
                f"Вход Google из Telegram · {s.google_redirect_uri} → 127.0.0.1:{s.google_port}"
            )
        for name in ("telegram_owner_id", "image_model", "parallel_region"):
            if name in self.changes:
                lines.append(f"{LABELS[name]} · {getattr(s, name) or 'выкл.'}")
        for name in ("tariffs", "parallel_rates"):
            if name in self.changes:
                lines.append(f"{LABELS[name]} · {self.changes[name]}")
        if s.database.exists():
            lines.append("Существующая база. Перед обновлением схемы сохраните копию данных.")
        else:
            lines.append("Будут созданы приватные папки, база и стартовые заметки.")
        return lines

    def daily_access(self) -> None:
        from .google_api import profile_id
        from .google_auth import accounts
        from .schedule import ScheduleJob

        settings = self.settings
        found = list(accounts(settings.home).items())
        if not self.choices.owner or not found:
            self.screen.pause("Сначала подключите Telegram и Google.")
            return
        which = self.screen.menu(
            "Ежедневная проверка доступа",
            [account.email for _, account in found],
            "Только обновление доступа. Без модели, чтения писем и событий.",
        )
        if which is None:
            return
        key = profile_id(found[which][0])
        value = self.screen.field(
            "Время по зоне " + settings.timezone, "Укажите часы и минуты, например 09:30."
        )
        if not value:
            return
        import re

        if not re.fullmatch(r"(?:[01]?[0-9]|2[0-3]):[0-5][0-9]", value):
            self.screen.pause("Укажите местное время в формате ЧЧ:ММ.")
            return
        h, m = map(int, value.split(":"))
        if not self.screen.confirm(
            "Создать задание",
            f"{found[which][1].email} · {value} · {settings.timezone}",
            "Об ошибке сообщу в личку Telegram. Расписание меняется через /jobs.",
            action="Создать",
        ):
            return

        self.template(
            ScheduleJob(action="create", kind="google_access", body=key, rule=f"{m} {h} * * *"),
            "google:" + key,
        )

    def own_time(self) -> None:
        from .schedule import ScheduleJob
        from .telegram import Address
        from .timetable import INTERVAL

        model = self.model("background")
        if not self.choices.owner or not model:
            self.screen.pause("Сначала подключите Telegram и выберите модель фона.")
            return
        interval = (
            self.screen.field(
                "Собственное время",
                "Интервал от окончания хода, например 2h или 30m. Enter оставит всё как есть.",
            )
            or ""
        ).strip()
        if not interval:
            return
        rule = "every " + interval
        if not INTERVAL.fullmatch(rule):
            self.screen.pause("Укажите число и единицу времени, например 2h.")
            return
        route = "local"
        destination = "Основная личка Telegram"
        topic = self.choices.findings_topic
        if self.choices.bot and topic:
            title = f"Тема «Находки» №{topic}"
            choice = self.screen.menu("Куда присылать находки", [title, destination])
            if choice is None:
                return
            if choice == 0:
                route = Address(self.choices.bot, self.choices.owner).route(topic)
                destination = title
        if self.screen.confirm(
            "Создать задание",
            f"{model} · {payment(model)} · интервал {interval} · лимит платного фона {self.settings.background_budget_usd} USD за сутки",
            "Видны общая память и история. Разрешены рабочая среда, календарь на чтение и веб. Работа с почтой запрещена.",
            destination + ". Для другого адреса создайте задание в нужной теме через /jobs wake.",
            action="Создать",
        ):
            self.template(
                ScheduleJob(action="create", kind="wake", body="Собственное время", rule=rule),
                "own-time",
                route,
            )

    def template(self, change: "ScheduleJob", key: str, route: str = "local") -> None:
        from .schedule import describe
        from .tools import ToolFailure

        settings = self.settings

        async def create() -> str:
            async with Database(settings.database) as store:

                def apply(db: sqlite3.Connection) -> str:
                    if current(db) != self.choices:
                        raise Unavailable("Установка изменилась. Выберите задание заново.")
                    return describe(
                        change.change(db, settings, route, None, int(time.time()), template=key)
                    )

                return await store.run(apply)

        try:
            self.screen.pause(asyncio.run(create()))
        except ToolFailure as exc:
            self.screen.pause(str(exc))

    def integrations(self) -> None:
        if self.changes or self.routes or not self.settings.database.exists():
            self.screen.pause("Сначала примените локальные настройки.")
            return
        current = self.settings
        route = self.model("chat")
        n = self.screen.menu(
            "Подключения",
            [
                "Войти в Codex по подписке",
                "Привязать Telegram",
                "Войти в Google · выбрать права",
                "Проба беседы · " + payment(route),
                "Войти в Codex CLI · исполнитель",
                "Расписание · проверять доступ Google раз в сутки",
                "Расписание · собственное время Ganesha",
                "Темы Telegram · создать «Находки»",
            ],
            *connected(current, self.choices),
            "Для входа нужен приватный терминал.",
        )
        if n is None:
            return
        if n == 6:
            self.own_time()
            return
        if n == 5:
            self.daily_access()
            return
        if n == 7:
            if not self.choices.owner or not current.telegram_bot_token:
                self.screen.pause("Сначала привяжите Telegram.")
                return
            if self.choices.findings_topic:
                self.screen.pause(f"Сохранена тема «Находки» №{self.choices.findings_topic}.")
                return
            if self.choices.findings_topic == 0:
                answer = self.screen.field(
                    "Проверьте Telegram",
                    "Ответ на создание темы потерян. Если она появилась, настройте в ней /jobs wake.",
                    "Только если вы проверили, что темы нет, введите «нет темы».",
                )
                if (answer or "").strip().casefold() != "нет темы":
                    return
        source = None
        extra: set[str] = set()
        rights = "только чтение"
        if n == 2:
            from . import google_auth as google

            profile = self.screen.menu(
                "Права Google для этого входа",
                ["Только чтение", "Отправка писем", "Черновики и отправка писем"],
                "Во всех случаях подключается чтение почты и календаря.",
                "Если уже были выданы дополнительные права, выберите их повторно.",
            )
            if profile is None:
                return
            if profile:
                extra.add(google.SEND if profile == 1 else google.COMPOSE)
            events = self.screen.menu(
                "Календарь Google", ["Только чтение", "Чтение и изменение событий"]
            )
            if events is None:
                return
            if events:
                extra.add(google.EDIT)
            if extra:
                rights = ", ".join(
                    label for scope, label in google.RIGHTS.items() if scope in extra
                )
        if n == 2 and not (current.home / "google" / "client.json").exists():
            path = self.screen.field(
                "Приложение Google Desktop",
                "Создайте личное приложение в Google Cloud, скачайте JSON Desktop.",
                "Укажите путь к файлу на этой машине. Его содержимое вводить не нужно.",
            )
            if not path:
                return
            source = Path(path)
        prompt = {
            0: "Вход по коду устройства заменит прежний профиль Ganesha. Настройки Codex CLI сохранятся.",
            1: "Для привязки будут получены обновления отдельного бота. Понадобится код из терминала.",
            2: f"Google · чтение Gmail и календаря. Выбор · {rights}. Любое действие требует согласия в чате. На VPS нужен SSH-туннель до порта на 127.0.0.1.",
            3: f"{route} · {payment(route)}. Два запроса с искусственным словом, без личных данных. Требуется GANESHA_LIVE_TESTS и для API лимит с тарифом.",
            4: "Отдельный вход для разработки по подписке. Он заменит авторизацию исполнителя. Профиль беседы сохранится.",
            7: "Включить темы в личках этого бота, разрешить пользователям создавать и удалять свои темы и создать «Находки» у вас. Действующие расписания сохранят свои адреса.",
        }[n]
        if not self.screen.confirm("Подтверждение подключения", prompt, action="Начать"):
            return
        try:
            print("  Подключение…", flush=True)
            result = asyncio.run(
                connect(n, current, source, confirmed=route, extra=extra, binding=self.choices)
            )
        except Unavailable as issue:
            result = str(issue)
        except Exception as exc:  # noqa: BLE001 — SDK может включить токен и URL в текст
            result = f"Вход не завершён ({type(exc).__name__}). Проверьте сеть и профиль."
        self.choices = preview(current)
        self.screen.pause(result)

    def run(self) -> None:
        index = 0
        while True:
            items = [
                "Проверка системы      ·  SQLite и FTS5 готовы",
                "Папка и часовой пояс  ·  " + self.settings.timezone,
                "Модели, голос и поиск ·  " + self.settings.voice_mode,
                "Ключи и бот           ·  "
                + str(sum(bool(getattr(self.settings, k)) for k in KEYS))
                + " задано",
                "Применить настройки",
                "Входы и проверка доступа",
                "Завершить",
            ]
            dirty = self.routes or self.changes
            state = (
                "Правки ожидают подтверждения"
                if dirty
                else ("Установка найдена" if self.settings.database.exists() else "Новая установка")
            )
            n = self.screen.menu(
                state,
                items,
                str(self.settings.home),
                "Беседа · " + self.model("chat"),
                mark=True,
                start=index,
                back="Выход",
            )
            if n in (None, 6):
                if not dirty or self.screen.confirm(
                    "Есть несохранённые изменения",
                    "Они будут потеряны.",
                    action="Выйти без сохранения",
                ):
                    return
                continue
            assert n is not None
            index = n
            try:
                if n == 0:
                    self.screen.intro(
                        "Проверка без сети", self.lines + connected(self.settings, self.choices)
                    )
                    self.screen.pause("Для входов и привязки используйте пункт 6.")
                elif n == 1:
                    if dirty:
                        self.screen.pause("Сначала примените правки в этой установке.")
                        continue
                    path = self.screen.field(
                        "Папка данных",
                        str(self.settings.home),
                        "Укажите отдельный абсолютный путь. Для нового пути .env проекта отключается.",
                    )
                    if path is None:
                        continue
                    if path:
                        try:
                            self.open(Installation.load(Path(path)))
                        except RuntimeError as err:
                            self.screen.pause(str(err))
                            continue
                    self.edit("timezone", "Сейчас · " + self.settings.timezone)
                elif n == 2:
                    self.options()
                elif n == 3:
                    self.credentials()
                elif n == 4:
                    if self.screen.confirm(
                        "Проверка настроек", *self.summary(), action="Применить"
                    ):
                        asyncio.run(install(self.config, self.choices, self.changes, self.routes))
                        self.open(
                            Installation.load(self.config.home if self.config.standalone else None)
                        )
                        self.screen.pause(
                            "База готова, настройки применены. Служба ещё не запущена."
                        )
                        index = 5
                else:
                    self.integrations()
            except (Unavailable, Invalid) as issue:
                self.screen.pause(str(issue))
            except (OSError, RuntimeError, ValueError, TypeError, sqlite3.Error) as exc:
                why = (
                    "некорректное значение"
                    if isinstance(exc, (ValueError, TypeError))
                    else type(exc).__name__
                )
                self.screen.pause(
                    f"Настройка не завершена ({why}). Проверьте ввод, права и состояние службы."
                )


def setup(config: Installation, check: bool) -> None:
    if check:
        settings = config.settings()
        for line in environment(settings.home) + connected(settings, preview(settings)):
            print(printable(line))
        return
    wizard = Wizard(Terminal(), config)

    def command() -> str:
        args = [sys.executable, "-m", "ganesha.cli"]
        if wizard.config.standalone:
            args.extend(["--home", str(wizard.settings.home)])
        return shlex.join(args)

    try:
        wizard.run()
    except (KeyboardInterrupt, EOFError):
        print(printable(f"Вернуться · {command()} setup"), flush=True)
        raise
    if wizard.settings.database.exists():
        base = command()
        print(printable(f"Диагностика · {base} status"))
        managed = (wizard.settings.releases / "current").exists()
        launch = "release run" if managed else "serve"
        if (wizard.settings.home / "manager/gate.pyz").is_file():
            launch = "service start"
        print(printable(f"Запуск · {base} {launch}"))

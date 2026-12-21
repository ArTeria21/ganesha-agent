# Ganesha

Личный собеседник для исследований и повседневных дел. [Согласованный объём первого выпуска](docs/requirements.md) и [приёмочные сценарии](docs/scenarios.md).

## Локальный запуск

Нужны uv, Python 3.13 и SQLite с FTS5 на Linux или macOS. Запускайте из корня проекта.

```sh
uv sync --locked
# Для первой настройки, если .env ещё нет
(umask 077 && cp -n .env.example .env)
uv run --locked ganesha init
uv run --locked ganesha status
```

По умолчанию в `~/.ganesha` появятся `workspace` и `state`. Задать другой отдельный приватный каталог можно через `GANESHA_HOME`. Повторный `init` сохраняет данные. Укажите часовой пояс IANA в `GANESHA_TIMEZONE`. Переменные окружения приоритетнее файла `.env`. Секреты храните вне репозитория или в исключённом из Git файле `.env` с правами 600.

Пока доступны инициализация, офлайн-диагностика и внутренний приём пакета заданий. Остальные поля [шаблона](.env.example) предназначены для следующих этапов. Ни одна из этих команд не подключается к Telegram, модели или личным сервисам. Папка с данными сохраняется при удалении окружения Python.

## Проверки

```sh
uv lock --check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest
```

uv_build собирает пакет и консольную команду. При замене сборщика проверить установку команды из колеса. Ruff, mypy и pytest с pytest-asyncio нужны только разработчику. Без группы dev работает тот же пакет (`uv sync --locked --no-dev`).

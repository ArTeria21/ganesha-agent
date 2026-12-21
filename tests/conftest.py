import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from ganesha.config import Settings
from ganesha.db import Database


@pytest.fixture(autouse=True)
def isolate_installation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Не открывать настоящий профиль даже из тестов начальной настройки.
    aliases = {field.validation_alias for field in Settings.model_fields.values()}
    for key in tuple(os.environ):
        if key.upper().startswith("GANESHA_") or key.upper() in aliases:
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    config = Settings(home=tmp_path / "test", timezone="UTC", model="openai-codex:gpt-6.3-astra")
    config.prepare()
    return config


@pytest.fixture
async def store(settings: Settings) -> AsyncIterator[Database]:
    async with Database(settings.database, create=True) as db:
        yield db

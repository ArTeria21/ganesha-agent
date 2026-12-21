from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from ganesha.config import Settings
from ganesha.db import Database


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)
    config = Settings(home=tmp_path / "test", timezone="UTC", model="openai-codex:gpt-6.3-astra")
    config.prepare()
    return config


@pytest.fixture
async def store(settings: Settings) -> AsyncIterator[Database]:
    async with Database(settings.database, create=True) as db:
        yield db

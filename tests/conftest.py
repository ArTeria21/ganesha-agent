import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from ganesha import limits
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


# Подмена systemd-run записывает запуск и передаёт управление. Сверку cgroup выполняет настоящий код.
SYSTEMD_RUN = """
import json,os,sys
from pathlib import Path
here=Path(__file__).parent
assert os.path.isdir(os.environ['XDG_RUNTIME_DIR'])
split=sys.argv.index('--')
command=sys.argv[split+1:]
with (here/'scopes').open('a') as f: f.write(json.dumps(sys.argv[1:split])+'\\n')
os.execvpe(command[0],command,os.environ)
"""


@pytest.fixture
def server_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Сервер с запасом памяти и работающим systemd --user. Файлы папки меняют его состояние."""
    folder = tmp_path / "systemd"
    folder.mkdir()
    (folder / "self").write_text("0::/app.slice/run-test.scope\n")
    scope = folder / "cgroup/app.slice/run-test.scope"
    scope.mkdir(parents=True)
    names = ("memory.max", "memory.swap.max", "cpu.max", "pids.max")
    for name, value in zip(names, limits.APPLIED, strict=True):
        (scope / name).write_text(value + "\n")
    (folder / "meminfo").write_text("MemTotal: 8000000 kB\nMemAvailable:    5000000 kB\n")
    program = folder / "systemd-run"
    program.write_text(f"#!{sys.executable}\n{SYSTEMD_RUN}")
    program.chmod(0o700)
    monkeypatch.setattr(limits, "SCOPE", (str(program), *limits.SCOPE[1:]))
    monkeypatch.setattr(limits, "CGROUP", (str(folder / "self"), str(folder / "cgroup")))
    monkeypatch.setattr(limits, "MEMINFO", folder / "meminfo")
    monkeypatch.setenv(limits.SESSION, str(folder))
    return folder


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    config = Settings(home=tmp_path / "test", timezone="UTC", model="openai-codex:gpt-6.3-astra")
    config.prepare()
    return config


@pytest.fixture
async def store(settings: Settings) -> AsyncIterator[Database]:
    async with Database(settings.database, create=True) as db:
        yield db

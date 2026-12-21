import os
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GANESHA_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    _workspace_id: os.stat_result | None = None
    home: Path = Path("~/.ganesha")
    model: str = "openai-codex:gpt-6.3-astra"
    timezone: str = "Europe/Vienna"
    telegram_bot_token: SecretStr | None = None
    telegram_owner_id: int | None = Field(default=None, gt=0)

    @field_validator("home")
    @classmethod
    def absolute(cls, path: Path) -> Path:
        home = path.expanduser()
        if not home.is_absolute() or home in (Path.home(), home.parent) or ".." in home.parts:
            raise ValueError("Укажите отдельный абсолютный путь к данным Ganesha")
        return home

    @field_validator("timezone")
    @classmethod
    def valid_zone(cls, name: str) -> str:
        try:
            ZoneInfo(name)
        except ZoneInfoNotFoundError as e:
            raise ValueError("Неизвестная часовая зона") from e
        return name

    def prepare(self, *, create: bool = True) -> None:
        for folder in (self.home, self.home / "state", self.home / "workspace"):
            if create:
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not folder.exists():
                raise FileNotFoundError("Нет каталога данных. Выполните ganesha init")
            if (
                folder.is_symlink()
                or not folder.is_dir()
                or folder.stat().st_mode & 0o777 != 0o700
                or not os.access(folder, os.R_OK | os.W_OK | os.X_OK)
            ):
                raise PermissionError(f"Нужен приватный каталог с правами 700: {folder}")

        self._workspace_id = self.workspace.lstat()

    def project_root(self) -> Path:
        root = self.home.resolve(strict=True) / "workspace"
        if self._workspace_id is None or not os.path.samestat(root.lstat(), self._workspace_id):
            raise PermissionError("Рабочий каталог подменён")
        return root

    @property
    def workspace(self) -> Path:
        return self.home / "workspace"

    @property
    def database(self) -> Path:
        return self.home / "state" / "ganesha.sqlite3"

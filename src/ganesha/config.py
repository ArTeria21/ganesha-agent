import os
import re
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Tariff(BaseModel):
    """Проверенные верхние ставки в USD за миллион токенов для одного точного ID."""

    model_config = ConfigDict(extra="forbid")
    context: int = Field(gt=0)
    input: Decimal = Field(gt=0)
    output: Decimal = Field(gt=0)
    request: Decimal = Field(default=Decimal(0), ge=0)


class ModelLimits(BaseModel):
    """Подтверждённые границы для точного маршрута модели в токенах."""

    model_config = ConfigDict(extra="forbid", strict=True)
    total: int | None = Field(default=None, gt=0)
    input: int | None = Field(default=None, gt=0)
    output: int | None = Field(default=None, gt=0)
    working: int = Field(default=0, ge=0)


type AgentName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]


def bearer(value: SecretStr) -> SecretStr:
    token = value.get_secret_value()
    if not 10 <= len(token) <= 8192 or not re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", token):
        raise ValueError("Нужен отдельный ключ Bearer без префикса")
    return value


type AgentToken = Annotated[SecretStr, AfterValidator(bearer)]


class Endpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, frozen=True)
    url: str

    @field_validator("url")
    @classmethod
    def exact_url(cls, value: str) -> str:
        from .public_web import public_url

        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9]\d{0,4})/[a-zA-Z0-9_/-]+", value)
        if match and 1024 <= int(match[1]) <= 65535:
            return value
        url = public_url(value)
        if url.scheme != "https" or "?" in value or "#" in value or str(url) != value:
            raise ValueError("Нужен точный HTTPS-адрес участника A2A")
        return value


class Peer(Endpoint):
    token: AgentToken


class AgentServer(Endpoint):
    port: int = Field(default=8766, ge=1024, le=65535)
    clients: dict[AgentName, AgentToken] = Field(min_length=1)

    @model_validator(mode="after")
    def check_local(self) -> "AgentServer":
        if self.url.startswith("http:") and self.url != f"http://127.0.0.1:{self.port}/rpc":
            raise ValueError("Укажите для локального A2A адрес /rpc с тем же портом")
        return self

    @field_validator("clients")
    @classmethod
    def distinct(cls, values: dict[str, SecretStr]) -> dict[str, SecretStr]:
        if len(set(values.values())) != len(values):
            raise ValueError("Нужны разные ключи участников A2A")
        return values


def repository(folder: Path) -> bool:
    """Песочница Codex закрывает отсутствующий .git пустым каталогом без права записи. Это не Git."""
    git = folder / ".git"
    if git.is_symlink() or not git.is_dir() or os.access(git, os.W_OK):
        return git.exists()
    try:
        return any(git.iterdir())
    except OSError:
        return True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GANESHA_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    _workspace_id: os.stat_result | None = None
    _build: str = ""
    _managed: bool = False
    home: Path = Path("~/.ganesha")
    model: str = "openai-codex:gpt-6.3-astra"
    background_model: str | None = None
    background_budget_usd: Decimal = Field(default=Decimal(0), ge=0)
    live_tests: str = ""
    live_budget_usd: Decimal = Field(default=Decimal(0), ge=0)
    langfuse_public_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_PUBLIC_KEY"
    )
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_base_url: str | None = Field(default=None, validation_alias="LANGFUSE_BASE_URL")
    langfuse_enabled: bool = Field(default=True, validation_alias="LANGFUSE_TRACING_ENABLED")
    langfuse_environment: str = Field(
        default="production", validation_alias="LANGFUSE_TRACING_ENVIRONMENT"
    )
    langfuse_release: str | None = Field(default=None, validation_alias="LANGFUSE_RELEASE")
    max_tokens: int = Field(default=8192, gt=0, le=1_000_000)
    windows: dict[str, ModelLimits] = Field(default_factory=dict)
    tariffs: dict[str, Tariff] = Field(default_factory=dict)
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openrouter_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENROUTER_API_KEY"
    )
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    google_client_id: str | None = Field(default=None, validation_alias="GOOGLE_CLIENT_ID")
    google_client_secret: SecretStr | None = Field(
        default=None, validation_alias="GOOGLE_CLIENT_SECRET"
    )
    google_redirect_uri: str | None = Field(default=None, validation_alias="GOOGLE_REDIRECT_URI")
    google_port: int = Field(default=8765, ge=1, le=65535)
    parallel_api_key: SecretStr | None = Field(default=None, validation_alias="PARALLEL_API_KEY")
    parallel_region: Literal["us", "eu"] = "us"
    parallel_rates: dict[str, Decimal] = Field(default_factory=dict)
    source_days: int = Field(default=30, ge=1)
    chromium: Path | None = None
    local_shell: bool = False
    sandbox_image: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    mcp_tokens: dict[str, SecretStr] = Field(default_factory=dict)
    a2a_peers: dict[AgentName, Peer] = Field(default_factory=dict)
    a2a_server: AgentServer | None = None
    codex_cli: str = "codex"
    coder: Literal["codex", "pi", "off"] = "codex"
    pi_cli: str = "pi"
    pi_model: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9/._:+-]+$")
    evolution: bool = False
    coding_seconds: int = Field(default=1800, ge=10, le=86400)
    voice_mode: Literal["off", "stt", "native"] = "off"
    stt_model: str = "gpt-transcribe"
    native_audio_models: str = ""
    album_wait: float = Field(default=0.8, ge=0, le=10)
    image_model: str | None = None
    timezone: str = "Europe/Vienna"
    # False возвращает старые ответы из других бесед целиком.
    shorten_answers: bool = True
    telegram_bot_token: SecretStr | None = None
    telegram_owner_id: int | None = Field(default=None, gt=0)

    @property
    def tracing_endpoint(self) -> str | None:
        base = self.langfuse_base_url
        if not (
            self.langfuse_enabled and self.langfuse_public_key and self.langfuse_secret_key and base
        ):
            return None
        try:
            url = urlsplit(base)
            if not url.hostname or url.username is not None or url.query or url.fragment:
                return None
            if url.scheme == "https" or (
                url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")
            ):
                return base
        except ValueError:
            pass
        return None

    def tracing_status(self) -> str:
        if self.tracing_endpoint:
            return "Langfuse · настроен экспорт текста, включая историю, память и переписку"
        if self.langfuse_enabled and (self.langfuse_public_key or self.langfuse_secret_key):
            return "Langfuse выключен. Проверьте оба ключа и адрес LANGFUSE_BASE_URL."
        return "Langfuse · выключен"

    def api_key(self, provider: str) -> str:
        key = {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "openrouter": self.openrouter_api_key,
            "google": self.google_api_key,
        }.get(provider)
        if not key:
            raise ValueError(f"Нет отдельного ключа для {provider}")
        return key.get_secret_value()

    @field_validator("mcp_tokens")
    @classmethod
    def valid_mcp(cls, values: dict[str, SecretStr]) -> dict[str, SecretStr]:
        if values:
            from .mcp_wire import endpoint

            for address, secret in values.items():
                token = secret.get_secret_value()
                if (
                    endpoint(address).host == "github.com"
                    or not token
                    or len(token) > 8192
                    or not re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", token)
                ):
                    raise ValueError("Проверьте адрес и ключ MCP")
        return values

    @field_validator("home")
    @classmethod
    def absolute(cls, path: Path) -> Path:
        home = path.expanduser()
        if not home.is_absolute() or home in (Path.home(), home.parent) or ".." in home.parts:
            raise ValueError("Укажите отдельный абсолютный путь к данным Ganesha")
        destination = home.resolve()
        if any(repository(folder) for folder in (destination, *destination.parents)):
            raise ValueError("Выберите папку данных вне репозитория Git")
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
        self.absolute(self.home)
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
        self._managed = (self.releases / "current").exists()

    @property
    def shell_mode(self) -> Literal["isolated", "direct", "local"]:
        """Права команды по возрастанию. Прямой запуск без изоляции бывает только при разработке."""
        if self.local_shell:
            return "local"
        return "isolated" if self._managed or self._build else "direct"

    @property
    def shell_isolated(self) -> bool:
        return self.shell_mode == "isolated"

    def shell_environment(self) -> dict[str, str]:
        """Всё окружение команды. Ключи, профили и другие переменные процесса не наследуются."""
        path, home = os.environ.get("PATH", os.defpath), str(self.workspace)
        if self.local_shell:
            home = str(Path.home())
            path = f"{home}/.local/bin:{path}"
        elif self.shell_isolated:
            home = "/tmp/user"
        return {"PATH": path, "HOME": home, "LANG": "C.UTF-8"}

    def project_root(self) -> Path:
        root = self.home.resolve(strict=True) / "workspace"
        if self._workspace_id is None or not os.path.samestat(root.lstat(), self._workspace_id):
            raise PermissionError("Рабочий каталог подменён")
        return root

    @property
    def workspace(self) -> Path:
        return self.home / "workspace"

    @property
    def releases(self) -> Path:
        return self.home.resolve() / "releases"

    @property
    def database(self) -> Path:
        return self.home / "state" / "ganesha.sqlite3"

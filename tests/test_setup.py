import asyncio
import base64
import hashlib
import json
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit

import aiohttp
import pytest
from pydantic import ValidationError

from ganesha import google_auth as google
from ganesha.config import Settings
from ganesha.costs import Unavailable
from ganesha.db import Database
from ganesha.installation import Choices, Installation, install, preview
from ganesha.setup import Wizard, connect, connected, setup
from ganesha.tools import bind_source, project_path


async def test_setup_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "корень"
    env = f"GANESHA_HOME={root}\nOPENAI_API_KEY=external\nGANESHA_PARALLEL_RATES='{{\"search:fast\":1}}'\n"
    await asyncio.to_thread((tmp_path / ".env").write_text, env)
    config = Installation.load(None)
    assert config.home == root
    setup(config, True)
    assert not root.exists()
    changes = {
        "anthropic_api_key": "private-value",
        "timezone": "UTC",
        "parallel_rates": {},
        "voice_mode": "native",
        "native_audio_models": "openai-codex:gpt-6.3-astra",
    }
    settings = await install(
        config, Choices(), changes, {"chat": "anthropic:test", "background": ""}
    )
    assert settings.parallel_rates == {}
    assert settings.api_key("openai") == "external"
    assert settings.api_key("anthropic") == "private-value"
    assert (root / "settings.json").stat().st_mode & 0o777 == 0o600
    assert "external" not in (root / "settings.json").read_text()
    assert "private-value" not in repr(config)
    assert settings.timezone == "UTC"
    async with Database(settings.database) as db:
        await db.execute("INSERT INTO telegram VALUES (1,9,10,11,unixepoch(),NULL)")
        await db.execute("UPDATE memories SET body='Предпочтение владельца' WHERE name='identity'")
    identity = root / "memory" / "identity.md"
    identity.write_text("ручная правка")
    (root / "codex.json").write_text("synthetic-oauth")
    again = Installation.load(None)
    choices = preview(settings)
    assert choices == Choices({"chat": "anthropic:test", "background": ""}, 9, 10)
    with pytest.raises(ValueError, match="другому боту"):
        await install(again, choices, {"telegram_bot_token": "22:synthetic"}, {})
    with pytest.raises(ValueError, match="Владелец"):
        await install(again, choices, {"telegram_owner_id": "12"}, {})
    await install(again, choices, {"background_budget_usd": "1.25"}, {})
    latest = Installation.load(None)
    assert preview(latest.settings()) == choices
    setup(latest, True)
    async with Database(settings.database) as db:
        assert (await db.rows("SELECT body FROM current_memory WHERE name='identity'"))[0][
            0
        ] == "Предпочтение владельца"
    assert (root / "codex.json").read_text() == "synthetic-oauth"
    assert identity.read_text() == "ручная правка"
    assert await asyncio.to_thread((tmp_path / ".env").read_text) == env
    out, err = capsys.readouterr()
    assert "FTS5 OK" in out and "владелец привязан" in out
    assert all(
        value not in out + err + repr(latest)
        for value in ("private-value", "synthetic-oauth", "external")
    )
    assert latest.settings().api_key("anthropic") == "private-value"
    with pytest.raises(ValueError, match="Нет отдельного"):
        Installation.load(root).settings().api_key("openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "explicit")
    assert latest.settings().api_key("anthropic") == "explicit"


async def test_local_shell_is_explicit_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "new"
    config = Installation.load(home)
    await install(config, preview(config.settings()), {"timezone": "UTC"}, {})
    config = Installation.load(home)
    assert not config.settings().local_shell

    answers = iter(["Команды с правами", "Ваши права", None])

    def choose(title: str, items: list[str], *lines: str, start: int = 0) -> int | None:
        word = next(answers)
        return None if word is None else next(i for i, item in enumerate(items) if word in item)

    wizard = Wizard(Mock(menu=choose), config)
    wizard.options()
    assert wizard.changes == {"local_shell": True}
    assert "Команды · с правами пользователя, без изоляции" in wizard.summary()
    await install(config, wizard.choices, wizard.changes, {})
    assert Installation.load(home).settings().local_shell
    monkeypatch.setenv("GANESHA_LOCAL_SHELL", "false")
    assert not Installation.load(home).settings().local_shell


async def test_setup_stale_or_invalid(tmp_path: Path) -> None:
    root = tmp_path / "root"
    config = Installation.load(root)
    with pytest.raises(ValidationError):
        await install(config, Choices(), {"timezone": "Nowhere/Country"}, {})
    assert not root.exists()
    await install(config, Choices(), {"timezone": "UTC"}, {})
    saved = Installation.load(root)
    await install(saved, Choices(), {"timezone": "Europe/Paris"}, {})
    with pytest.raises(ValueError):
        await install(saved, Choices(), {"timezone": "UTC"}, {"chat": "openai:test"})
    assert not preview(saved.settings()).models
    assert Installation.load(root).settings().timezone == "Europe/Paris"
    (root / "settings.json").chmod(0o644)
    with pytest.raises(PermissionError):
        Installation.load(root)


def client(tmp_path: Path) -> Path:
    source = tmp_path / "desktop.json"
    source.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "test.apps.googleusercontent.com",
                    "client_secret": "demo-only",
                    "auth_uri": "https://wrong.invalid/",
                    "token_uri": "https://wrong.invalid/",
                }
            }
        )
    )
    return source


@pytest.mark.parametrize("extra", [set(), {google.SEND}, {google.COMPOSE, google.EDIT}])
async def test_google_desktop(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: set[str]
) -> None:
    scopes = google.READ | extra
    hits = []
    challenge = ""

    def respond(session: Any, request: Any, **kw: Any) -> Mock:
        assert session.trust_env is False
        assert session.max_redirects == 0
        hits.append(request.url)
        if request.url == google.TOKEN:
            form = parse_qs(request.body)
            assert form["code"] == ["one-use"]
            verifier = form["code_verifier"][0]
            assert (
                base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
                .decode()
                .rstrip("=")
                == challenge
            )
            assert form["client_secret"] == ["demo-only"]
            data = {
                "access_token": "sensitive",
                "refresh_token": "refresh-only",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": " ".join(sorted(scopes)),
            }
        else:
            assert request.url == google.IDENTITY
            assert request.headers["Authorization"] == "Bearer sensitive"
            data = {"email_verified": True, "sub": "11", "email": "a@example.net"}
        return Mock(
            status_code=200, headers={}, request=request, text=json.dumps(data), json=lambda: data
        )

    monkeypatch.setattr("requests.sessions.Session.send", respond)
    result: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    async with asyncio.timeout(8), asyncio.TaskGroup() as tasks:
        login = tasks.create_task(
            google.desktop_login(settings.home, client(tmp_path), result.set_result, extra=extra)
        )
        start = await result
        assert start.startswith("http://127.0.0.1:")
        async with aiohttp.ClientSession() as session:
            async with session.get(
                start, headers={"Host": "wrong.invalid"}, allow_redirects=False
            ) as response:
                assert response.status == 404
            async with session.get(start, allow_redirects=False) as response:
                url = response.headers["Location"]
                assert url.startswith(google.AUTH + "?")
                info = parse_qs(urlsplit(url).query)
                assert info["code_challenge_method"] == ["S256"] and "code_verifier" not in info
                challenge = info["code_challenge"][0]
                assert set(info["scope"][0].split()) == scopes
                callback = info["redirect_uri"][0]
            async with session.get(
                callback, params={"state": "other", "code": "unexpected"}
            ) as response:
                assert response.status == 400 and not hits
            async with session.get(
                callback, params={"state": info["state"][0], "code": "one-use"}
            ) as response:
                assert response.status == 200 and "one-use" not in await response.text()
    assert (settings.home / "google/client.json").is_file()
    assert hits == [google.TOKEN, google.IDENTITY]
    account = login.result()
    assert "sensitive" not in repr(account) and "refresh-only" not in repr(account)
    assert set(account.scope) == scopes
    if not extra:
        assert account.access() == "Gmail и Календарь"
    for scope in extra:
        assert google.RIGHTS[scope] in account.access()
    saved = google.accounts(settings.home)
    assert list(saved.values()) == [account]
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in (settings.home / "google").iterdir())
    google.save(settings.home, account.model_copy(update={"expires_at": 1}))
    assert google.accounts(settings.home).keys() == saved.keys()
    with pytest.raises(ValueError):
        google.save(settings.home, account.model_copy(update={"scope": [google.GMAIL]}))
    lines = repr(connected(settings, Choices()))
    assert "Gmail" in lines and "example.net" not in lines and "sensitive" not in lines


@pytest.mark.parametrize("reason", ["unverified", "scopes", "no_refresh"])
def test_failed_account_never_installed(reason: str) -> None:
    flow = Mock()
    token: dict[str, Any] = {"scope": list(google.READ), "refresh_token": "private"}
    if reason == "scopes":
        token["scope"].append(google.SCOPE + "gmail.send")
    elif reason == "no_refresh":
        token.pop("refresh_token")
    flow.fetch_token.return_value = token
    reply = flow.oauth2session.get.return_value
    reply.status_code = 200
    reply.json.return_value = {"email_verified": False}
    with pytest.raises((ValueError, PermissionError)):
        google.exchange(flow, "synthetic", google.READ)
    assert flow.oauth2session.get.call_count == int(reason == "unverified")


@pytest.mark.parametrize("kind", ["narrow", "arrows", "interrupt"])
def test_wizard_terminal(tmp_path: Path, kind: str) -> None:
    import fcntl

    home = tmp_path / "brand new"
    master, terminal = pty.openpty()
    narrow = kind == "narrow"
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 45 if narrow else 84, 0, 0))
    before = termios.tcgetattr(terminal)
    output = bytearray()
    position = 0

    def wait(word: str) -> None:
        nonlocal position
        deadline = time.monotonic() + 12
        phrase = word.encode()
        while output.find(phrase, position) < 0:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([master], [], [], left)[0]:
                pytest.fail(
                    f"{word} не появился в терминале · {output[-490:].decode(errors='replace')}"
                )
            output.extend(os.read(master, 65536))
        position = output.index(phrase, position) + len(phrase)

    def send(text: str) -> None:
        os.write(master, text.encode())

    env = {
        "HOME": str(tmp_path),
        "TERM": "xterm-256color",
        "PATH": os.defpath,
        "LANG": "en_US.UTF-8",
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # Тот же тест запускается из колеса, установленного под временным PYTHONPATH.
    if "PYTHONPATH" in os.environ:
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    try:
        with subprocess.Popen(
            [sys.executable, "-m", "ganesha.cli", "--home", str(home), "setup"],
            env=env,
            cwd=tmp_path,
            stdin=terminal,
            stdout=terminal,
            stderr=terminal,
        ) as process:
            try:
                wait("Новая установка")
                wait("Выход")
                assert not home.exists()
                if not narrow:
                    assert b"G A N E S H A" in output
                    send("\x1bOB")
                    wait("▸ 2")
                    send("\x1b[A")
                    wait("▸ 1")
                send("4\n")
                wait("Ключи API")
                wait("Назад")
                send("1\n")
                wait("Ввод скрыт")
                wait("› ")
                send("test-\x1b[3~never\x1b[D-echo")
                if kind == "interrupt":
                    time.sleep(0.04)
                    process.send_signal(signal.SIGINT)
                    wait("прервана")
                    assert b"--home " in output and b"brand new" in output
                    assert not home.exists()
                else:
                    send("\n")
                    wait("задано")
                    wait("Назад")
                    send("0\n" if narrow else "\x1b")
                    wait("Выход")
                    send("5\n")
                    wait("Проверка настроек")
                    wait("Назад")
                    assert not home.exists()
                    send("1\n")
                    wait("настройки применены")
                    wait("продолжить")
                    send("\n")
                    wait("Выход")
                    send("7\n")
                    wait("Диагностика")
                    assert Installation.load(home).settings().api_key("openai") == "test-never-echo"
                assert process.wait(timeout=6) == (130 if kind == "interrupt" else 0)
                assert b"test-never-echo" not in output
                if narrow:
                    assert b"\x1b[" not in output
                after = termios.tcgetattr(terminal)
                after[3] &= ~getattr(termios, "PENDIN", 0)
                assert before == after
            finally:
                if process.poll() is None:
                    process.kill()
    finally:
        os.close(master)
        os.close(terminal)


async def test_other_installation_keeps_keys_private(settings: Settings, tmp_path: Path) -> None:
    other = Installation.load(tmp_path / "other")
    saved = await install(other, Choices(), {"openai_api_key": "test-key"}, {})
    profile = other.home / "google" / "client.json"
    profile.parent.mkdir()
    profile.write_text("test-only")
    link = settings.workspace / "external"
    link.symlink_to(profile)
    for path in (other.home / "settings.json", profile, link, saved.database):
        with pytest.raises(PermissionError):
            project_path(settings, str(path))
        with pytest.raises(PermissionError):
            project_path(settings, str(path), source=bind_source(settings, str(path)))
    note = saved.workspace / "project"
    note.write_text("ok")
    assert project_path(settings, str(note)).read_text() == "ok"


def test_reject_git_directory_before_installation(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / ".git").mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(project, target_is_directory=True)
    for root in (project, alias):
        with pytest.raises(RuntimeError, match="вне репозитория"):
            Installation.load(root / "private")
    assert not (project / "private").exists()
    with pytest.raises(RuntimeError, match="абсолютный"):
        Installation.load(Path("relative"))


@pytest.mark.parametrize("kind", ["stub", "head", "closed", "file", "link", "above"])
def test_only_empty_sandbox_stub_is_not_git(tmp_path: Path, kind: str) -> None:
    """Codex на Linux кладёт пустой .git 0555 в /tmp и рабочую папку. Всё остальное отклоняем."""
    project = tmp_path / "above/project"
    project.mkdir(parents=True)
    git = project / ".git"
    if kind == "file":
        git.write_text("gitdir: /elsewhere")
    elif kind == "link":
        (tmp_path / "stub").mkdir(mode=0o555)
        git.symlink_to(tmp_path / "stub", target_is_directory=True)
    else:
        git.mkdir()
        if kind == "head":
            (git / "HEAD").write_text("ref: refs/heads/main")
        git.chmod(0 if kind == "closed" else 0o555)
    if kind == "above":
        (project.parent / ".git").mkdir()
    if kind == "stub":
        assert Installation.load(project / "private").home == project / "private"
    else:
        with pytest.raises(RuntimeError, match="вне репозитория"):
            Installation.load(project / "private")


async def test_restart_after_empty_db(settings: Settings) -> None:
    settings.database.touch(mode=0o600)
    config = Installation.load(settings.home)
    assert preview(config.settings()) == Choices()
    await install(config, Choices(), {}, {})
    assert preview(config.settings()) == Choices()
    async with Database(settings.database) as db:
        await db.execute("PRAGMA application_id=0")
    with pytest.raises(RuntimeError, match="другая база"):
        preview(settings)


async def test_stale_probe(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    probe = Mock()
    monkeypatch.setattr("ganesha.direct.probe", probe)
    async with Database(settings.database, create=True) as db:
        await db.execute("INSERT INTO preferences VALUES('chat','openai:paid')")
    with pytest.raises(Unavailable, match="изменилась"):
        await connect(3, settings, confirmed=settings.model)
    probe.assert_not_called()


async def test_cancelled_login_leaves_client_selectable(settings: Settings, tmp_path: Path) -> None:
    start: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    source = client(tmp_path)
    login = asyncio.create_task(google.desktop_login(settings.home, source, start.set_result))
    async with asyncio.timeout(5):
        await start
        login.cancel()
        with pytest.raises(asyncio.CancelledError):
            await login
    assert not (settings.home / "google/client.json").exists()
    source.write_text(source.read_text().replace("test.apps", "other.apps"))
    assert google.desktop(settings.home, source)["installed"]["client_id"].startswith("other.")


@pytest.mark.parametrize("recipient", [0, 1, None])
async def test_findings_topic_in_wizard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipient: int | None
) -> None:
    from aiogram import Bot
    from aiogram.types import ForumTopic
    from test_telegram import ADDRESS, Wire, bind

    from ganesha.setup import Wizard

    config = Installation.load(tmp_path / "home")
    settings = await install(
        config,
        Choices(),
        {
            "telegram_bot_token": "321:synthetic",
            "openai_api_key": "test-key",
            "background_budget_usd": "1",
            "tariffs": {"openai:demo": {"context": 100000, "input": 1, "output": 1}},
        },
        {"background": "openai:demo"},
    )
    async with Database(settings.database) as db:
        await bind(db)
    screen = Mock()
    screen.menu.return_value = 7
    screen.confirm.return_value = False
    me = await Wire().bot.get_me()
    get_me = AsyncMock(return_value=me.model_copy(update={"has_topics_enabled": False}))
    enable = AsyncMock(return_value=True)
    create = AsyncMock(return_value=ForumTopic(message_thread_id=85, name="Находки", icon_color=1))
    monkeypatch.setattr(Bot, "get_me", get_me)
    monkeypatch.setattr(Bot, "set_my_settings", enable)
    monkeypatch.setattr(Bot, "create_forum_topic", create)
    wizard = Wizard(screen, Installation.load(settings.home))
    await asyncio.to_thread(wizard.integrations)
    get_me.assert_not_awaited()
    screen.confirm.return_value = True
    await asyncio.to_thread(wizard.integrations)
    enable.assert_awaited_once_with(has_topics_enabled=True, allows_users_to_create_topics=True)
    create.assert_awaited_once_with(chat_id=42, name="Находки")
    assert preview(settings).findings_topic == 85
    again = Wizard(screen, Installation.load(settings.home))
    await asyncio.to_thread(again.integrations)
    create.assert_awaited_once()
    screen.field.return_value = "2h"
    screen.menu.side_effect = [6, recipient]
    await asyncio.to_thread(again.integrations)
    async with Database(settings.database) as db:
        rows = await db.rows("SELECT route FROM plans")
        assert [row[0] for row in rows] == (
            [] if recipient is None else [ADDRESS.route(85 if recipient == 0 else None)]
        )


async def test_lost_topic_receipt(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from aiogram import Bot
    from test_telegram import Wire, bind

    from ganesha.setup import Wizard

    config = Installation.load(settings.home)
    settings = await install(config, Choices(), {"telegram_bot_token": "321:synthetic"}, {})
    async with Database(settings.database) as db:
        await bind(db)
    me = await Wire().bot.get_me()
    monkeypatch.setattr(
        Bot,
        "get_me",
        AsyncMock(return_value=me.model_copy(update={"allows_users_to_create_topics": True})),
    )
    enable = AsyncMock()
    create = AsyncMock(side_effect=TimeoutError("synthetic-secret"))
    monkeypatch.setattr(Bot, "set_my_settings", enable)
    monkeypatch.setattr(Bot, "create_forum_topic", create)
    screen = Mock()
    screen.menu.return_value = 7
    screen.confirm.return_value = True
    screen.field.return_value = ""
    wizard = Wizard(screen, Installation.load(settings.home))
    await asyncio.to_thread(wizard.integrations)
    assert preview(settings).findings_topic == 0
    assert "synthetic-secret" not in repr(screen.method_calls)
    # Выбор того же пункта после перезапуска не является сверкой.
    wizard = Wizard(screen, Installation.load(settings.home))
    await asyncio.to_thread(wizard.integrations)
    enable.assert_not_awaited()
    create.assert_awaited_once()
    screen.field.return_value = "нет темы"
    await asyncio.to_thread(wizard.integrations)
    assert create.await_count == 2


async def test_migrate_paired_chat_before_configuring_topics(settings: Settings) -> None:
    import sqlite3
    from contextlib import closing

    from ganesha.db import APP_ID
    from ganesha.schema import MIGRATIONS

    with closing(sqlite3.connect(settings.database)) as db:
        db.executescript(
            "".join(MIGRATIONS[:17])
            + f"PRAGMA application_id={APP_ID}; PRAGMA user_version=17;"
            + "INSERT INTO telegram VALUES (1,321,42,11,101);"
            + "INSERT INTO offsets VALUES ('telegram:321',17);"
        )
    settings.database.chmod(0o600)
    choices = preview(settings)
    assert choices == Choices(bot=321, owner=42)
    await install(Installation.load(settings.home), choices, {}, {})
    assert preview(settings) == choices
    async with Database(settings.database) as store:
        assert tuple((await store.rows("SELECT * FROM telegram"))[0]) == (1, 321, 42, 11, 101, None)
        assert tuple((await store.rows("SELECT * FROM offsets"))[0]) == ("telegram:321", 17)


async def test_topics_only_for_confirmed_binding(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiogram import Bot
    from test_telegram import Wire, bind

    config = Installation.load(settings.home)
    settings = await install(config, Choices(), {"telegram_bot_token": "321:synthetic"}, {})
    me = await Wire().bot.get_me()
    get_me = AsyncMock(return_value=me.model_copy(update={"id": 423}))
    enable, create = AsyncMock(), AsyncMock()
    monkeypatch.setattr(Bot, "get_me", get_me)
    monkeypatch.setattr(Bot, "set_my_settings", enable)
    monkeypatch.setattr(Bot, "create_forum_topic", create)
    with pytest.raises(Unavailable, match="привяжите"):
        await connect(7, settings, confirmed="", binding=preview(settings))
    async with Database(settings.database) as store:
        await bind(store)
    old = preview(settings)
    with pytest.raises(RuntimeError, match="проверить бота"):
        await connect(7, settings, confirmed="", binding=old)
    async with Database(settings.database) as store:
        await store.execute("UPDATE telegram SET findings_topic=0")
    with pytest.raises(Unavailable, match="изменились"):
        await connect(7, settings, confirmed="", binding=old)
    get_me.assert_awaited_once()
    create.assert_not_awaited()
    enable.assert_not_awaited()


def test_wizard_cannot_switch_to_unreviewed_copy(settings: Settings, tmp_path: Path) -> None:
    from ganesha import snapshots
    from ganesha.setup import Wizard

    first = Installation.load(tmp_path / "empty")
    wizard = Wizard(Mock(), first)
    (settings.home / snapshots.HOLD).touch()
    with pytest.raises(RuntimeError, match="проверки"):
        wizard.open(Installation.load(settings.home))
    assert wizard.config == first

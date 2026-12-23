import asyncio
import os
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from ganesha import isolation
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.inbox import Input
from ganesha.releases import Invalid
from ganesha.tools import (
    Context,
    ReadFile,
    Rejected,
    Shell,
    ToolFailure,
    WriteFile,
    project_path,
)

# Вместо bubblewrap команда после «--» запускается напрямую.
PASS_THROUGH = [
    sys.executable,
    "-c",
    "import os,sys; a=sys.argv; a=a[a.index('--')+1:]; os.execv(a[0],a)",
]


@pytest.fixture
def ctx(settings: Settings, store: Database) -> Context:
    return Context(
        settings, store, 1, Input(route="local", external_id="1", text="тест", actor="owner")
    )


async def test_write_and_edit_only_current_revision(ctx: Context, tmp_path: Path) -> None:
    external = tmp_path / "project" / "заметка.md"
    name = str(external)
    result = await WriteFile(path=name, text="исходник").execute(ctx)
    assert name in result
    expected = sha256(external.read_bytes()).hexdigest()
    assert expected in await ReadFile(path=name).execute(ctx)
    external.chmod(0o640)
    await WriteFile(path=name, text="готово", previous=expected).execute(ctx)
    assert external.read_text() == "готово"
    assert external.stat().st_mode & 0o777 == 0o640
    external.write_text("правка")
    with pytest.raises(Rejected):
        await WriteFile(path=name, text="опоздал", previous=expected).execute(ctx)
    with pytest.raises(Rejected):
        await WriteFile(path=name, text="опоздал").execute(ctx)
    assert external.read_text() == "правка"
    assert list(external.parent.iterdir()) == [external]


def test_relative_escape_and_secrets(settings: Settings, tmp_path: Path) -> None:
    (settings.workspace / "link").symlink_to(tmp_path, target_is_directory=True)
    for name in (
        "../../outside",
        "link/file",
        str(settings.database),
        ".env",
        str(tmp_path / ".ssh" / "config"),
    ):
        with pytest.raises(PermissionError):
            project_path(settings, name)


async def test_shell_cwd_output_and_environment(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GANESHA_FAKE_TOKEN", "synthetic")
    result = await Shell(command="pwd; printenv GANESHA_FAKE_TOKEN || true").execute(ctx)
    assert "synthetic" not in result and str(ctx.settings.workspace.resolve()) in result
    result = await asyncio.wait_for(Shell(command="seq 1 20000").execute(ctx), timeout=4)
    assert result.startswith("exit=0\n1\n") and "усечён" in result and len(result) < 66000
    with pytest.raises(TimeoutError):
        await Shell(command="sleep 10", timeout=1).execute(ctx)


@pytest.mark.parametrize("mode", ["direct", "managed", "local"])
@pytest.mark.parametrize(
    "params",
    [
        {"cwd": "missing"},
        {"cwd": "~no-such-ganesha-user/x"},
        {"cwd": "bad\0name"},
        {"cwd": "file"},
        {"cwd": "file/sub"},
        {"command": "echo hit >> count \0"},
        {"command": "echo hit >> count #" + "x" * (3 << 20)},
    ],
    ids=["missing", "user", "nul", "file", "in_file", "nul_command", "too_long"],
)
async def test_shell_error_before_start_is_rejected(
    ctx: Context, mode: str, params: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(isolation, "foundation", lambda *, network: PASS_THROUGH)
    ctx.settings._managed = mode != "direct"
    ctx.settings.local_shell = mode == "local"
    (ctx.settings.workspace / "file").write_text("test")
    with pytest.raises(Rejected, match="Команда не запущена"):
        await Shell.model_validate({"command": "echo hit >> count"} | params).execute(ctx)
    assert not (ctx.settings.workspace / "count").exists()


async def test_shell_is_plain_bash(ctx: Context, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = Path.home() / ".bashrc"
    profile.write_text("echo polluted")
    monkeypatch.setenv("BASH_ENV", str(profile))
    result = await Shell(command="echo {1..3}; [[ a == a ]] && cat <(echo sub)").execute(ctx)
    assert result == "exit=0\n1 2 3\nsub\n"
    with pytest.raises(ToolFailure, match=r"^exit=3\nkept\n$"):
        await Shell(command="(echo kept; exit 3) | cat").execute(ctx)
    # Текст в heredoc с кавычками доходит до программы буквально.
    text = "$HOME `id` \\ 'x' \"y\"\n"
    assert await Shell(command=f"cat <<'EOF'\n{text}EOF").execute(ctx) == "exit=0\n" + text


async def test_local_shell_has_user_environment(
    ctx: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = ctx.settings
    settings._managed = True
    assert settings.shell_isolated and settings.shell_environment()["HOME"] == "/tmp/user"
    settings.local_shell = True
    assert not settings.shell_isolated
    # Управляемая установка без bubblewrap. Локальный режим к нему не обращается.
    monkeypatch.setattr(isolation, "foundation", Mock(side_effect=AssertionError))
    for name in ("GH_TOKEN", "OPENAI_API_KEY", "CODEX_HOME", "GH_CONFIG_DIR", "XDG_RUNTIME_DIR"):
        monkeypatch.setenv(name, "synthetic")
    program = tmp_path / ".local/bin/hello"
    program.parent.mkdir(parents=True)
    program.write_text("#!/bin/bash\necho from-cli")
    program.chmod(0o700)
    project = tmp_path / "projects/app"
    project.mkdir(parents=True)

    result = await Shell(command="hello; pwd; echo $HOME; env").execute(ctx)
    home, work = str(tmp_path), str(settings.workspace.resolve())
    assert result.startswith(f"exit=0\nfrom-cli\n{work}\n{home}\n") and "synthetic" not in result
    names = {line.split("=")[0] for line in result.splitlines()[4:]}
    assert names <= settings.shell_environment().keys() | {"PWD", "SHLVL", "_"}
    for folder in ("~/projects/app", str(project)):
        await Shell(command="echo x >> log", cwd=folder).execute(ctx)
    assert (project / "log").read_text() == "x\nx\n"
    assert await Shell(command="cat projects/app/log", cwd="~").execute(ctx) == "exit=0\nx\nx\n"


@pytest.mark.parametrize("known", [True, False])
async def test_local_shell_home_from_system(
    ctx: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known: bool
) -> None:
    import pwd
    from threading import current_thread, main_thread

    def account(uid: int) -> Mock:
        # Обращение к базе пользователей не должно задерживать event loop.
        assert current_thread() is not main_thread()
        if not known:
            raise KeyError(uid)
        return Mock(pw_dir=str(tmp_path / "account"))

    ctx.settings.local_shell = True
    monkeypatch.delenv("HOME")
    monkeypatch.setattr(pwd, "getpwuid", account)
    command = Shell(command="echo $HOME; echo hit >> count")
    if known:
        assert await command.execute(ctx) == f"exit=0\n{tmp_path}/account\n"
    else:
        with pytest.raises(Rejected, match="Команда не запущена"):
            await command.execute(ctx)
    assert (ctx.settings.workspace / "count").exists() == known


async def test_local_shell_keeps_direct_tools_and_coding_bounded(
    ctx: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha import codex_cli, launcher

    settings = ctx.settings
    settings._managed = settings.local_shell = True
    await WriteFile(path="~/Notes/мысль.md", text="ok").execute(ctx)
    await WriteFile(path="~/.config/tool/config.toml", text="ok").execute(ctx)
    assert "ok" in await ReadFile(path=str(tmp_path / "Notes/мысль.md")).execute(ctx)
    for path in (
        settings.home / "settings.json",
        settings.database,
        Path(isolation.__file__),
        launcher.unit_folder() / "ganesha.service",
        tmp_path / ".codex/auth.json",
    ):
        with pytest.raises(Rejected):
            await WriteFile(path=str(path), text="x").execute(ctx)
    monkeypatch.setattr(codex_cli, "environment", lambda settings, runner: {})
    monkeypatch.setattr(isolation, "workspace", Mock(side_effect=Invalid("изоляция")))
    with pytest.raises(Invalid, match="изоляция"):
        async with codex_cli.channel(settings, "codex", [], tmp_path):
            pass


async def test_shell_cancel_kills_descendant(ctx: Context) -> None:
    task = asyncio.create_task(Shell(command="sleep 30 & echo $! > child; wait").execute(ctx))
    child = ctx.settings.workspace / "child"
    async with asyncio.timeout(3):
        while not child.exists() or not child.stat().st_size:  # noqa: ASYNC110 — готовность сообщает дочерний sh
            await asyncio.sleep(0.01)
    pid = int(child.read_text())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=3)
    async with asyncio.timeout(3):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.01)


async def test_file_guard_respects_filesystem(ctx: Context, tmp_path: Path) -> None:
    secret = ctx.settings.home / "codex.json"
    secret.write_text("test")
    alias = tmp_path / ctx.settings.home.name.upper() / "codex.json"
    second = tmp_path / "test-profile"
    os.link(secret, second)
    for path in [secret, second, *([alias] if alias.exists() else [])]:
        with pytest.raises(PermissionError):
            await ReadFile(path=str(path)).execute(ctx)
    with pytest.raises(PermissionError):
        project_path(ctx.settings, ".ENV")


async def test_error_syncing_directory_is_not_rejection(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat

    real = os.fsync

    def no_dir(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise PermissionError
        real(fd)

    monkeypatch.setattr(os, "fsync", no_dir)
    with pytest.raises(OSError):
        await WriteFile(path="written", text="ok").execute(ctx)
    assert (ctx.settings.workspace / "written").read_text() == "ok"

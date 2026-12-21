import asyncio
import os
from hashlib import sha256
from pathlib import Path

import pytest

from ganesha.config import Settings
from ganesha.db import Database
from ganesha.inbox import Input
from ganesha.tools import Context, ReadFile, Rejected, Shell, WriteFile, project_path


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

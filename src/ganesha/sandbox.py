"""Один способ пробы и исполнения Python из проверенной поставки. Нет перехода на shell."""

import asyncio
import os
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import uuid4

from .config import Settings
from .packages import Files, check
from .tools import Rejected, stop_process

LAUNCH = """import os, resource, runpy, sys
for kind, limit in ((resource.RLIMIT_NOFILE, 64), (resource.RLIMIT_FSIZE, 16<<20),
                    (resource.RLIMIT_AS, 384<<20), (resource.RLIMIT_CPU, 15),
                    (resource.RLIMIT_CORE,0)):
    resource.setrlimit(kind,(limit,limit))
sys.argv.pop(0)
sys.path[:0]=[os.path.dirname(sys.argv[0]),"/app"]
runpy.run_path(sys.argv[0],run_name="__main__")
"""


def copy(folder: Path, files: Files) -> None:
    for name, value in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(value)
        path.chmod(0o444)
    # Родительская временная папка остаётся 0700. Контейнер работает под другим UID.
    for root, _, _ in os.walk(folder):
        Path(root).chmod(0o755)


def command(image: str | None, folder: Path, tag: str, script: str, args: list[str]) -> list[str]:
    python = ["-I", "-B", "-u", "-c", LAUNCH, "/app/" + script, *args]
    if image:
        if not (docker := shutil.which("docker")) or "," in str(folder):
            raise Rejected("Проверьте доступность локального Docker и путь временной папки.")
        return [
            docker,
            "--host",
            "unix:///var/run/docker.sock",
            "run",
            "-i",
            "--name",
            tag,
            "--pull=never",
            "--rm",
            "--init",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=48",
            "--cpus=1",
            "--memory=256m",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=32m",
            "-u",
            "10001:10001",
            "--mount",
            f"type=bind,src={folder},dst=/app,readonly",
            "-w",
            "/app",
            "-e",
            "HOME=/tmp",
            "--entrypoint",
            "/usr/bin/timeout",
            image,
            "-s",
            "KILL",
            "75",
            "/usr/local/bin/python",
            *python,
        ]
    bwrap = shutil.which("bwrap")
    if sys.platform != "linux" or not bwrap:
        raise Rejected(
            "Нет изоляции для кода. Нужен bubblewrap на Linux либо GANESHA_SANDBOX_IMAGE."
        )
    libs = [key for d in ("/lib", "/lib64") if Path(d).exists() for key in ("--ro-bind", d, d)]
    return [
        bwrap,
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        *libs,
        "--symlink",
        "usr/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(folder),
        "/app",
        "--clearenv",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--chdir",
        "/app",
        "--",
        "/usr/bin/timeout",
        "-s",
        "KILL",
        "75",
        "/usr/bin/python3",
        *python,
    ]


@asynccontextmanager
async def package(
    settings: Settings, files: Files, script: str, args: list[str]
) -> AsyncIterator[list[str]]:
    check(files)
    if (
        script not in files
        or not script.endswith(".py")
        or len(args) > 32
        or sum(map(len, args)) > 8192
    ):
        raise Rejected("Нужен скрипт Python из проверенного пакета и короткие аргументы.")
    tag = "ganesha-" + uuid4().hex
    with tempfile.TemporaryDirectory() as tmp:
        folder = await asyncio.to_thread(Path(tmp).resolve) / "package"
        creation = asyncio.create_task(asyncio.to_thread(copy, folder, files))
        try:
            await asyncio.shield(creation)
        finally:
            await creation
        cmd = command(settings.sandbox_image, folder, tag, script, args)
        try:
            yield cmd
        finally:
            if settings.sandbox_image:
                # Клиент docker мог оборваться, когда процесс в контейнере оставался жив.
                with suppress(OSError, TimeoutError):
                    process = await asyncio.create_subprocess_exec(
                        *cmd[:3],
                        "rm",
                        "-f",
                        tag,
                        env={"PATH": os.defpath},
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    try:
                        async with asyncio.timeout(5):
                            await process.wait()
                    except TimeoutError:
                        process.kill()
                        await process.wait()


async def run(settings: Settings, files: Files, script: str, args: list[str]) -> str:
    async with package(settings, files, script, args) as cmd:
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *cmd,
                env={"PATH": os.defpath},
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
        )
        try:
            proc = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            await stop_process(await spawn)
            raise
        assert proc.stdout is not None
        try:
            raw = bytearray()
            async with asyncio.timeout(25):
                while block := await proc.stdout.read(8192):
                    raw.extend(block)
                    if len(raw) > 32000:
                        raise Rejected("Скрипт превысил лимит вывода.")
                if await proc.wait() != 0:
                    raise Rejected(
                        "Проба не удалась. Проверьте запуск изоляции, зависимости и аргументы."
                    )
            return raw.decode("utf-8")
        except (UnicodeError, TimeoutError):
            raise Rejected("Скрипт не дал текстовый результат за отведённое время.") from None
        finally:
            if proc.returncode is None:
                await stop_process(proc)

"""Проверка сборки из main перед выпуском. Код запускается без сети и рабочих данных."""

import asyncio
import re
from pathlib import Path

from . import isolation, limits
from .releases import Invalid, require
from .tools import stop_process


async def run(code: Path, venv: Path, seconds: int, *args: str) -> str:
    """Одна проверка с общим пределом нагрузки. Без него она не начинается."""
    with limits.heavy():
        return await isolated(code, venv, seconds, *args)


async def isolated(code: Path, venv: Path, seconds: int, *args: str) -> str:
    """Доступны только код, среда, системные файлы и пустой временный каталог."""
    cmd = limits.limited(await asyncio.to_thread(isolation.check, code, venv))
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *cmd,
            *args,
            cwd=code,
            env={"LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"},
            start_new_session=True,
            stdin=-3,
            stdout=-1,
            stderr=-2,
        )
    )
    try:
        proc = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        await stop_process(await spawn)
        raise
    label = " ".join(args[:2])
    output = bytearray()
    try:
        await limits.entered(proc)
        async with asyncio.timeout(seconds):
            assert proc.stdout
            while chunk := await proc.stdout.read(8192):
                output.extend(chunk)
                require(len(output) <= 256_000, "Слишком длинный ответ проверки " + label)
            status = await proc.wait()
    except TimeoutError as exc:
        raise Invalid("Время проверки истекло · " + label) from exc
    finally:
        if proc.returncode is None:
            await stop_process(proc)
    value = output.decode(errors="replace").strip()
    if status:
        detail = "".join(c if c.isprintable() or c == "\n" else "?" for c in value[-1200:])
        if limits.killed(status):
            detail = limits.KILLED + "\n" + detail
        raise Invalid(f"Проверка {label} завершилась с кодом {status}.\n{detail}")
    return value


async def regressions(folder: Path, venv: Path) -> int:
    text = await run(
        folder,
        venv,
        900,
        "python",
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "--maxfail=3",
    )
    result = re.search(r"\b([1-9]\d*) passed\b", text.splitlines()[-1] if text else "")
    if not result:
        raise Invalid("Нет пройденных проверок pytest")
    return int(result[1])


async def quality(folder: Path, venv: Path) -> int:
    await run(folder, venv, 180, "ruff", "check", "--no-cache", ".")
    await run(folder, venv, 180, "ruff", "format", "--check", "--no-cache", ".")
    await run(folder, venv, 480, "python", "-m", "mypy", "--cache-dir=/tmp/types")
    return await regressions(folder, venv)

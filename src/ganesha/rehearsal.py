"""Проверки вне копии исполнителя. Все запуски кода проводятся на синтетических данных."""

import asyncio
import re
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from . import isolation, releases
from .releases import Build, Invalid, Sources, require
from .tools import stop_process

PROTECTED = {
    "consent",
    "appointments",
    "mail",
    "cli",
    "coding",
    "coding_worker",
    "coding_protocol",
    "codex_cli",
    "files",
    "google_actions",
    "releases",
    "rehearsal",
    "isolation",
    "evolution",
    "rollout",
    "snapshots",
    "service",
    "telegram",
    "telegram_sessions",
    "tools",
    "launcher",
    "update",
    "schema",
    "installation",
    "config",
    "db",
}
Description = Annotated[str, Field(min_length=1, max_length=600)]


class Experiment(BaseModel):
    """Одно наблюдение до и после. Проба должна напечатать результат даже на исходной версии."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    hypothesis: Description
    alternative: Description = Field(description="Почему недостаточно настройки, памяти или навыка")
    files: list[str] = Field(min_length=1, max_length=16)
    probe: str = Field(
        min_length=1,
        max_length=8000,
        description="Python. Импортируй ganesha, используй искусственный пример и print наблюдаемого результата. Без сети, файлов пользователя и pytest.",
    )
    observed: Description = Field(description="Точный ожидаемый вывод пробы при исходном сбое")
    expected: Description = Field(description="Точный желаемый вывод этой пробы")
    risk: Description
    rollback: Description

    def validate_paths(self, old: Sources) -> None:
        for path in self.files:
            module = re.fullmatch(r"src/ganesha/([a-z][a-z0-9_]*)\.py", path)
            require(
                (module and module[1] not in PROTECTED)
                or re.fullmatch(r"src/ganesha/prompts/[\w-]+\.md", path)
                or (re.fullmatch(r"tests/test_[a-z0-9_]+\.py", path) and path not in old)
                or path in ("pyproject.toml", "uv.lock"),
                f"Файл {path[:100]} не входит в область автоматической правки",
            )


@dataclass(frozen=True)
class Result:
    files: Sources
    checks: dict[str, Any]
    patch: str
    tree: str
    runtime: str
    env: str


async def run(code: Path, venv: Path, seconds: int, *args: str) -> str:
    """Доступны только код, среда, системные файлы и пустой временный каталог."""
    cmd = await asyncio.to_thread(isolation.check, code, venv)
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *cmd,
            *args,
            cwd=code,
            env={"LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"},
            start_new_session=True,
            stdin=-3,
            stdout=-1,
            # Диагностика в stderr не может служить измеренным значением.
            stderr=-3 if args[:2] == ("python", "-c") else -2,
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
        raise Invalid(f"Проверка {label} завершилась с кодом {status}.\n{detail}")
    return value


async def observe(folder: Path, venv: Path, plan: Experiment) -> str:
    value = await run(folder, venv, 180, "python", "-c", plan.probe)
    require(0 < len(value) <= 600, "Нужен краткий измеримый результат")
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


def freeze(
    root: Path,
    base: Build,
    folder: Path,
    lab: Path,
    spec: Experiment,
    cancelled: Event | None = None,
) -> Result:
    require(releases.current(root) == base, "Исходная сборка уже сменилась")
    old = base.verify(root)
    spec.validate_paths(old)
    items = releases.tree(lab, scratch=True)
    changed = {name for name in old.keys() | items.keys() if old.get(name) != items.get(name)}
    require(changed, "Исполнитель не изменил ни одного файла")
    require(changed <= set(spec.files), "Есть правки вне спецификации")
    for path in changed:
        data = items.get(path, b"")
        require(b"\0" not in data, "Двоичный файл вместо текста")
        data.decode()
    releases.dependencies(old, items)
    tree, patch = releases.stage(root, base.revision, old, items)
    releases.materialize(folder, items)
    runtime = releases.runtime_id(items)
    env = (
        base.env
        if base.runtime == runtime
        else releases.sync(root, folder, runtime, offline=True, cancelled=cancelled)
    )
    return Result(items, {"changed": sorted(changed)}, patch, tree, runtime, env)


async def verify(root: Path, base: Build, lab: Path, plan: Experiment) -> Result:
    with tempfile.TemporaryDirectory(dir=root / "builds") as tmp:
        folder = Path(tmp)
        stop = Event()
        worker = asyncio.create_task(asyncio.to_thread(freeze, root, base, folder, lab, plan, stop))
        try:
            item = await asyncio.shield(worker)
        except asyncio.CancelledError:
            # Временные каталоги нужны до выхода потока и дочернего uv.
            stop.set()
            await asyncio.gather(worker, return_exceptions=True)
            raise
        old, env = base.folder(root), base.venv(root)
        new_env = root / "envs" / item.runtime
        before = await observe(old, env, plan)
        require(
            before == plan.observed and before != plan.expected,
            f"Дефект не воспроизводится на рабочей версии. Получено {before}",
        )
        after = await observe(folder, new_env, plan)
        require(after == plan.expected, f"Гипотеза не подтверждена. Получено {after}")
        now = await quality(folder, new_env)
        was = await regressions(old, env)
        require(now >= was, "Пройдено меньше исходных тестов")
        item.checks.update(before=before, after=after, baseline=was, passed=now)
        return item


def commit(root: Path, base: Build, plan: Experiment, item: Result) -> Build:
    """Ни одного чтения из дерева CLI после проверки."""
    require(releases.current(root) == base, "Рабочая версия сменилась")
    base.verify(root)
    require(releases.export(root, item.tree) == item.files, "Изменилось проверенное дерево")
    require(releases.environment(root / "envs" / item.runtime) == item.env, "Среда изменилась")
    rev = (
        releases.git(
            root,
            "commit-tree",
            item.tree,
            "-p",
            base.revision,
            data=("Ganesha · " + plan.hypothesis + "\n").encode(),
        )
        .decode()
        .strip()
    )
    build = Build(
        rev,
        base.key,
        releases.content(item.files),
        sha256(item.files["uv.lock"]).hexdigest(),
        item.runtime,
        item.env,
        base.schema,
        {"plan": plan.model_dump(), "checks": item.checks},
        item.patch,
    )
    with tempfile.TemporaryDirectory(dir=root / "builds") as tmp:
        releases.materialize(Path(tmp), item.files)
        build.save(root, Path(tmp))
    return build

"""Проверенные исходники, окружения и локальная история. В переключателе нужен только stdlib."""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Any

from .files import atomic_write, checksum, read_regular

type Sources = dict[str, bytes]
GIT_FILES = ("src", "tests", "pyproject.toml", "uv.lock")
CACHE = {".ruff_cache", ".pytest_cache", ".mypy_cache", "__pycache__"}
LIMIT = 16 << 20
REMOTE = "https://github.com/ArTeria21/ganesha-agent.git"
MAIN = "refs/remotes/origin/main"


class Invalid(RuntimeError):
    pass


def require(ok: object, reason: str) -> None:
    if not ok:
        raise Invalid(reason)


def encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode()


def tree(path: Path, *, scratch: bool = False) -> Sources:
    """Отобрать байты после выхода CLI. Нет обхода по ссылкам, специальных файлов и усечения."""
    items: Sources = {}
    remaining = LIMIT

    def fail(error: OSError) -> None:
        raise error

    require(path.is_dir() and not path.is_symlink(), "Подменён каталог исходников")
    for folder, dirs, names in path.walk(on_error=fail):
        if scratch:
            dirs[:] = [name for name in dirs if name not in CACHE]
        for name in names:
            file = folder / name
            info = file.lstat()
            require(
                stat.S_ISREG(info.st_mode) and not info.st_mode & 0o7111 and info.st_nlink == 1,
                "В исходниках допускаются только обычные файлы без права исполнения",
            )
            data = read_regular(file, remaining)
            remaining -= len(data)
            require(
                remaining >= 0 and len(items) < 4000,
                "Превышен размер исходников или число файлов",
            )
            items[file.relative_to(path).as_posix()] = data
    return items


def materialize(target: Path, items: Sources) -> None:
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, data in items.items():
        path = target / name
        require(not Path(name).is_absolute() and ".." not in path.parts, "Неверный путь к файлу")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, data)


def content(items: Sources) -> str:
    return sha256(
        encode({name: sha256(data).hexdigest() for name, data in items.items()})
    ).hexdigest()


def environment(path: Path) -> str:
    """Сверяем не только lock, но и фактические файлы, права и интерпретатор."""
    require(path.is_dir() and not path.is_symlink(), "Нет окружения версии")
    records: dict[str, tuple[int, str]] = {}

    def fail(error: OSError) -> None:
        raise error

    for folder, dirs, names in path.walk(on_error=fail):
        for name in (*dirs, *names):
            file = folder / name
            records[str(file.relative_to(path))] = entry(path, file)
    require("bin/python" in records, "Нет Python в окружении")
    return sha256(encode(records)).hexdigest()


def entry(path: Path, file: Path) -> tuple[int, str]:
    if file == path / "lib64" and file.is_symlink() and file.readlink() == Path("lib"):
        return file.lstat().st_mode, "lib"
    mode = file.lstat().st_mode
    if stat.S_ISDIR(mode):
        value = ""
    elif stat.S_ISLNK(mode):
        require(file.parent == path / "bin" and file.is_file(), "Проверьте ссылки окружения")
        value = str(file.resolve()) + " " + checksum(file)
    else:
        require(stat.S_ISREG(mode), "Специальный файл в окружении")
        value = checksum(file)
    return mode, value


def git(root: Path, *args: str, data: bytes = b"", index: Path | None = None) -> bytes:
    env = {
        "PATH": os.defpath,
        "LANG": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_DIR": str(root / "history.git"),
    }
    if index:
        env["GIT_INDEX_FILE"] = str(index)
    try:
        return subprocess.run(
            [
                "git",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "user.name=Ganesha",
                "-c",
                "user.email=ganesha@localhost",
                *args,
            ],
            cwd=root,
            env=env,
            input=data,
            capture_output=True,
            check=True,
            timeout=90,
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        raise Invalid(f"Не удалось выполнить локальную операцию Git ({args[0]})") from exc


def export(root: Path, rev: str) -> Sources:
    """Только выбранные объекты Git. Игнорируемые файлы и рабочий каталог сюда не попадают."""
    names: dict[str, bytes] = {}
    for record in git(root, "ls-tree", "-rz", rev, "--", *GIT_FILES).split(b"\0"):
        if record:
            attrs, raw_name = record.split(b"\t", 1)
            mode, kind, oid = attrs.split()
            require((mode, kind) == (b"100644", b"blob"), "Недопустимый объект в сборке")
            names[raw_name.decode()] = oid
    batch = git(root, "cat-file", "--batch", data=b"\n".join(names.values()) + b"\n")
    require(len(batch) <= LIMIT, "Слишком большая сборка")
    result: Sources = {}
    pos = 0
    for name, oid in names.items():
        end = batch.index(b"\n", pos)
        actual, kind, length = batch[pos:end].split()
        require(kind == b"blob" and oid == actual, "Не совпали объекты Git")
        pos = end + 1 + int(length)
        result[name] = batch[end + 1 : pos]
        pos += 1
    require(
        all(name in result for name in ("uv.lock", "pyproject.toml", "src/ganesha/cli.py")),
        "Нужны исходники Ganesha с uv.lock",
    )
    return result


def contains(root: Path, tip: str, revision: str) -> bool:
    return not git(root, "rev-list", "--max-count=1", revision, "^" + tip)


def diff(root: Path, old: str, new: str, limit: int = 256_000) -> str:
    patch = git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--binary",
        old,
        new,
        "--",
        *GIT_FILES,
    )
    require(0 < len(patch) <= limit, f"Нет изменений или diff больше {limit // 1000} КБ")
    return patch.decode()


def stage(root: Path, base: str, old: Sources, items: Sources) -> tuple[str, str]:
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        index = Path(tmp) / "index"
        git(root, "read-tree", base, index=index)
        for path, body in items.items():
            if body != old.get(path):
                oid = git(root, "hash-object", "-w", "--stdin", data=body).decode().strip()
                git(root, "update-index", "--add", "--cacheinfo", "100644", oid, path, index=index)
        if removed := old.keys() - items.keys():
            records = b"".join(
                b"0 " + b"0" * len(base) + b"\t" + path.encode() + b"\0" for path in removed
            )
            git(root, "update-index", "-z", "--index-info", data=records, index=index)
        tree_id = git(root, "write-tree", index=index).decode().strip()
    require(export(root, tree_id) == items, "Проверка содержимого Git не прошла")
    return tree_id, diff(root, base, tree_id)


def runtime_id(items: Sources) -> str:
    return content({name: items[name] for name in ("pyproject.toml", "uv.lock")})


def dependencies(old: Sources, items: Sources) -> None:
    """Разрешаем через тот же цикл только зависимости PyPI. Правила сборки остаются у хоста."""
    for name in ("pyproject.toml", "uv.lock"):
        require(name in items, "Не хватает сведений о зависимостях")
    before = tomllib.loads(old["pyproject.toml"].decode())
    after = tomllib.loads(items["pyproject.toml"].decode())
    before["project"].pop("dependencies")
    declared = after.get("project", {}).pop("dependencies", None)
    require(before == after and isinstance(declared, list), "Изменены правила сборки или проверки")
    require(
        all(isinstance(dep, str) and "@" not in dep for dep in declared),
        "В зависимостях допускаются только имена пакетов PyPI",
    )
    for pkg in tomllib.loads(items["uv.lock"].decode())["package"]:
        if pkg["name"] == "ganesha-agent" and pkg["source"] == {"editable": "."}:
            continue
        require(
            pkg["source"] == {"registry": "https://pypi.org/simple"}, "Сменился источник пакета"
        )
        for wheel in pkg.get("wheels", []):
            require(
                wheel["url"].startswith("https://files.pythonhosted.org/")
                and re.fullmatch("sha256:[a-f0-9]{64}", wheel["hash"]),
                "Нужны колёса PyPI с контрольными суммами",
            )


def sync(
    root: Path, code: Path, runtime: str, *, offline: bool, cancelled: Event | None = None
) -> str:
    path = root / "envs" / runtime
    stamp = root / "envs" / (runtime + ".sha256")
    if path.exists():
        digest = environment(path)
        require(
            stamp.exists() and read_regular(stamp, 64) == digest.encode(),
            "Окружение повреждено или не было достроено. Проверьте releases/envs.",
        )
        return digest
    if stamp.exists():
        raise Invalid("Пропало зафиксированное окружение. Восстановите сборку целиком")
    uv = shutil.which("uv")
    require(uv, "Для подготовки окружения нужен uv")
    env = {k: os.environ[k] for k in ("PATH", "HOME", "UV_CACHE_DIR") if k in os.environ}
    env["UV_PROJECT_ENVIRONMENT"] = str(path)
    # Нет editable-установки, сборки произвольного пакета и общих hardlink с кэшем.
    try:
        require(not cancelled or not cancelled.is_set(), "Подготовка отменена")
        with subprocess.Popen(
            [
                str(uv),
                "sync",
                "--locked",
                "--no-install-project",
                "--no-build",
                "--link-mode",
                "copy",
                "--no-python-downloads",
                "--python",
                str(Path(sys.executable).resolve()),
                "--no-config",
                *(["--offline"] if offline else []),
            ],
            cwd=code,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as process:
            deadline = time.monotonic() + 600
            try:
                while process.poll() is None:
                    require(time.monotonic() < deadline, "Истекло время сборки окружения")
                    if cancelled:
                        require(not cancelled.wait(0.1), "Подготовка отменена")
                    else:
                        process.wait(timeout=600)
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, "uv")
            finally:
                if process.poll() is None:
                    process.kill()
        digest = environment(path)
        require(not cancelled or not cancelled.is_set(), "Подготовка отменена")
        atomic_write(stamp, digest.encode())
        return digest
    except BaseException as exc:
        # Прерванное с терминала окружение без контрольной суммы закрыло бы повтор.
        shutil.rmtree(path, ignore_errors=True)
        if not isinstance(exc, (OSError, subprocess.SubprocessError)):
            raise
        raise Invalid(
            "Не удалось собрать окружение uv. Проверьте lock и кэш готовых колёс."
        ) from exc


@dataclass(frozen=True)
class Build:
    revision: str
    parent: str
    files: str
    lock: str
    runtime: str
    env: str
    schema: int
    evidence: dict[str, Any]
    patch: str

    @property
    def key(self) -> str:
        return sha256(encode(asdict(self))).hexdigest()

    def folder(self, root: Path) -> Path:
        return root / "builds" / self.key

    def venv(self, root: Path) -> Path:
        return root / "envs" / self.runtime

    def verify(self, root: Path) -> Sources:
        files = tree(self.folder(root))
        require(
            self.files == content(files)
            and self.runtime == runtime_id(files)
            and self.lock == sha256(files["uv.lock"]).hexdigest(),
            "Исходники или lock-файл изменились. Требуется новая проверка",
        )
        require(environment(self.venv(root)) == self.env, "Изменилось проверенное окружение")
        return files

    def save(self, root: Path, folder: Path) -> None:
        require(tree(folder) == export(root, self.revision), "Зафиксирован другой набор файлов")
        target = self.folder(root)
        if not target.exists():
            folder.rename(target)
        self.verify(root)
        file = root / "manifests" / self.key
        if not file.exists():
            atomic_write(file, encode(asdict(self)))
        require(load(root, self.key) == self, "Не удалось подтвердить манифест")
        git(root, "update-ref", "refs/ganesha/" + self.key, self.revision)


def load(root: Path, key: str) -> Build:
    require(re.fullmatch("[a-f0-9]{64}", key), "Укажите полный идентификатор сборки")
    raw = read_regular(root / "manifests" / key, 8 << 20)
    require(sha256(raw).hexdigest() == key, "Манифест изменился")
    build = Build(**json.loads(raw))
    require(build.key == key, "Проверьте кодировку манифеста")
    return build


def current(root: Path) -> Build:
    return load(root, read_regular(root / "current", 64).decode())


def released(root: Path, build: Build) -> Sources:
    """Рабочей становится только ревизия общей main, проверенная командой обновления."""
    checks = build.evidence.get("checks", {})
    require(
        build.evidence.get("source") == REMOTE and contains(root, MAIN, build.revision),
        "Локальный опыт не выпускается напрямую. Перенесите правку в main через PR "
        "и выполните на сервере ganesha update.",
    )
    numbers = checks.get("pytest"), checks.get("ci")
    require(
        checks.get("ruff") == checks.get("mypy") == "passed"
        and all(type(number) is int and number > 0 for number in numbers),
        "Нет результатов Ruff, mypy, pytest и CI для этой сборки",
    )
    files = export(root, build.revision)
    require(content(files) == build.files, "Сборка не совпадает со своим коммитом main")
    return files


def initialize(root: Path, repo: Path, schema: int, *, offline: bool = False) -> Build:
    """Первая точка возврата. Рабочий каталог и индекс пользователя не читаем."""
    for folder in (root, root / "builds", root / "envs", root / "manifests"):
        folder.mkdir(exist_ok=True, mode=0o700)
        require(
            not folder.is_symlink() and not folder.stat().st_mode & 0o077,
            "Нужен приватный каталог сборок",
        )
    require(not (root / "current").exists(), "Рабочая версия уже выбрана")
    repo = repo.resolve(strict=True)
    require((repo / ".git").exists(), "Укажите локальный корень Git с нужной версией")
    try:
        rev = (
            subprocess.check_output(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=repo,
                timeout=15,
                stderr=-3,
                env={
                    "PATH": os.defpath,
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_CONFIG_NOSYSTEM": "1",
                },
            )
            .decode()
            .strip()
        )
    except subprocess.SubprocessError as exc:
        raise Invalid("Не удалось определить исходную ревизию") from exc
    fmt = "sha256" if len(rev) == 64 else "sha1"
    git(
        root,
        "init",
        "--bare",
        "--initial-branch=main",
        f"--object-format={fmt}",
        str(root / "history.git"),
    )
    git(
        root,
        "fetch",
        "--no-tags",
        "--no-recurse-submodules",
        "--no-write-fetch-head",
        "--depth=1",
        str(repo),
        rev,
    )
    files = export(root, rev)
    dependencies(files, files)
    runtime = runtime_id(files)
    with tempfile.TemporaryDirectory(dir=root / "builds") as tmp:
        folder = Path(tmp)
        materialize(folder, files)
        env = sync(root, folder, runtime, offline=offline)
        build = Build(
            rev,
            "",
            content(files),
            sha256(files["uv.lock"]).hexdigest(),
            runtime,
            env,
            schema,
            {},
            "",
        )
        build.save(root, folder)
    atomic_write(root / "current", build.key.encode())
    return build


def enter(root: Path, key: str, schema: int) -> str:
    build = current(root)
    require(
        key == build.key
        and build.schema == schema
        and Path(__file__).resolve().parents[2] == build.folder(root)
        and Path(sys.prefix).resolve() == build.venv(root),
        "Нужно запустить именно выбранную сборку",
    )
    build.verify(root)
    return key


def launch(root: Path) -> None:
    build = current(root)
    build.verify(root)
    program = str(build.venv(root) / "bin/python")
    code = "import sys; sys.path.insert(0,sys.argv.pop(1)); from ganesha.cli import main; main()"
    os.environ["MONTY_BIN"] = str(build.venv(root) / "bin/monty")
    os.execv(
        program,
        [
            program,
            "-IB",
            "-c",
            code,
            str(build.folder(root) / "src"),
            "--home",
            str(root.parent),
            "serve",
            "--build",
            build.key,
        ],
    )


def show(root: Path, key: str) -> str:
    build = load(root, key) if key else current(root)
    build.verify(root)
    data = asdict(build)
    diff = data.pop("patch")
    # Не интерпретировать управляющие символы неподтверждённой заплатки в терминале.
    safe = "".join(c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in diff)
    return f"Сборка {build.key}\n" + json.dumps(data, ensure_ascii=False, indent=2) + "\n" + safe

"""Сверка рабочего проекта до и после поручения. Репозиторий Git не обязателен."""

import difflib
import json
import stat
import zlib
from hashlib import sha256
from pathlib import Path

from .config import Settings
from .files import read_regular
from .tools import Rejected, project_path

SKIP = {
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".cache",
    ".ssh",
    ".codex",
    ".aws",
    ".gnupg",
    ".pi",
    "credentials.json",
    "auth.json",
    "settings.json",
    "codex.json",
}
SENSITIVE = {
    ".npmrc",
    ".pypirc",
    ".netrc",
    "_netrc",
    ".git-credentials",
    ".htpasswd",
    ".yarnrc",
    ".yarnrc.yml",
    ".pgpass",
    "pip.conf",
    "pip.ini",
    "secrets.toml",
    "secrets.json",
    "tokens.json",
    "token.json",
    "client_secret.json",
}
Snapshot = dict[str, tuple[str, str | None]]


def project(settings: Settings, folder: str) -> tuple[Path, str]:
    try:
        path = project_path(settings, folder)
        release = Path(__file__).resolve().parents[1]
        if release.name == "src" and (release.parent / "pyproject.toml").is_file():
            release = release.parent
        if (
            not path.is_dir()
            or settings.home.resolve().is_relative_to(path)
            or Path.home().resolve().is_relative_to(path)
            or release.is_relative_to(path)
            or path.is_relative_to(release)
            or any(p.samefile(release) for p in (path, *path.parents))
        ):
            raise PermissionError
        info = path.stat()
        return path, f"{info.st_dev}:{info.st_ino}"
    except (ValueError, RuntimeError, OSError) as exc:
        raise Rejected("Нужна отдельная папка проекта вне работающего релиза и профилей.") from exc


def snapshot(folder: Path) -> Snapshot:
    files: Snapshot = {}
    remaining = 128 << 20
    preview = 4 << 20

    def fail(error: OSError) -> None:
        raise error

    for directory, children, names in folder.walk(on_error=fail):
        if (directory / "state/ganesha.sqlite3").is_file():
            raise Rejected("В проекте обнаружено служебное хранилище.")
        children[:] = sorted(n for n in children if n.casefold() not in SKIP)
        for name in sorted(names):
            if name.casefold() in SKIP or name.casefold().startswith(".env"):
                continue
            path = directory / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                continue
            if len(files) >= 10000 or info.st_size > remaining:
                raise Rejected("Для сверки выберите меньший проект (до 10 000 файлов, 128 МиБ).")
            data = read_regular(path, remaining)
            if len(data) > remaining:
                raise Rejected("Проект вырос во время сверки.")
            remaining -= len(data)
            body = None
            private = name.casefold() in SENSITIVE or name.casefold().endswith(
                (".key", ".pem", ".p12", ".pfx")
            )
            if not private and len(data) <= min(64000, preview) and b"\0" not in data:
                body = data.decode(errors="replace")
                preview -= len(data)
            digest = sha256(data).hexdigest() + f" {info.st_mode & 0o777:o}"
            files[str(path.relative_to(folder))] = (digest, body)
    return files


def fingerprint(files: Snapshot) -> str:
    data = json.dumps({key: value[0] for key, value in files.items()}, sort_keys=True)
    return sha256(data.encode()).hexdigest()


def baseline(folder: Path) -> tuple[bytes, str]:
    files = snapshot(folder)
    return zlib.compress(json.dumps(files, ensure_ascii=False).encode()), fingerprint(files)


def compare(folder: Path, prior: bytes) -> tuple[str, str]:
    old: Snapshot = json.loads(zlib.decompress(prior))
    new = snapshot(folder)
    names = []
    patch = ""
    for path in sorted(old.keys() | new.keys()):
        was, before = old.get(path, ("", ""))
        now, after = new.get(path, ("", ""))
        if was == now:
            continue
        names.append(f"{'M' if was and now else 'A' if now else 'D'} {path} {now or was}")
        if len(patch) < 32000 and before is not None and after is not None:
            patch += (
                "\n".join(
                    difflib.unified_diff(
                        before.splitlines(),
                        after.splitlines(),
                        "a/" + path,
                        "b/" + path,
                        lineterm="",
                    )
                )
                + "\n"
            )
    report = "\n".join(names[:120])
    if len(names) > 120:
        report += f"\n… всего изменено {len(names)} файлов."
    if len(patch) > 32000:
        patch = patch[:32000] + "\n… фрагмент diff."
    return fingerprint(new), (report[:24000] + "\n" + patch).strip()

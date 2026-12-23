"""Файлы, которые видят процессы управляемой установки. Рабочие данные и systemd не монтируются."""

import os
import shutil
import sys
from pathlib import Path

from .releases import require


def foundation(*, network: bool) -> list[str]:
    app = shutil.which("bwrap")
    require(sys.platform == "linux" and app, "Нужны Linux и работающий bubblewrap")
    args = [
        str(app),
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/user",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for name in ("bin", "sbin", "lib", "lib64"):
        if (Path("/") / name).exists():
            args.extend(["--ro-bind", "/" + name, "/" + name])
    for name in ("localtime", "ld.so.cache", "fonts", "alternatives"):
        args.extend(["--ro-bind-try", "/etc/" + name, "/etc/" + name])
    if network:
        args.append("--share-net")
        for name in ("resolv.conf", "hosts", "nsswitch.conf", "ssl/certs"):
            args.extend(["--ro-bind-try", "/etc/" + name, "/etc/" + name])
    return args


def bind(args: list[str], path: Path, *, writable: bool = False) -> None:
    require(path.is_absolute() and not path.is_symlink(), "Нужен абсолютный путь без ссылки")
    args.extend(["--bind" if writable else "--ro-bind", str(path), str(path)])


def programs(args: list[str], *names: str, helper: str = "") -> None:
    """helper — исполняемый файл рядом с настоящим файлом программы. Остальной каталог закрыт."""
    for binary in names:
        if path := shutil.which(binary):
            resolved = Path(path).resolve()
            if not resolved.is_relative_to("/usr"):
                if resolved.parent.name == "bin" and resolved.parents[1].name.startswith("v"):
                    bind(args, resolved.parents[1])
                else:
                    bind(args, resolved)
                    near = resolved.parent / helper
                    if helper and near.is_file() and os.access(near, os.X_OK):
                        bind(args, near)
                if Path(path) != resolved:
                    args.extend(["--symlink", str(resolved), path])


def workspace(home: Path, cwd: Path, *, runner: str = "", executable: str = "") -> list[str]:
    root = home.resolve()
    folder = cwd.resolve(strict=True)
    require(not root.is_relative_to(folder), "Нужна отдельная папка проекта")
    if folder.is_relative_to(root):
        require(folder.is_relative_to(root / "workspace"), "Служебные каталоги недоступны")
        folder = root / "workspace"
    args = foundation(network=True)
    bind(args, folder, writable=True)
    if runner:
        # Единственный приватный каталог CLI — профиль самого исполнителя.
        bind(args, root / (runner + "-cli"), writable=True)
        programs(args, executable, "node")
    return [*args, "--setenv", "HOME", "/tmp/user", "--chdir", str(cwd), "--"]


def improvement(home: Path, cwd: Path, executable: str) -> list[str]:
    """Самосовершенствование. Из данных Ganesha видны временная папка и отдельный вход gh.

    Другой песочницы у Codex здесь нет, см. sandboxPolicy в coding_protocol."""
    root = home.resolve()
    folder = cwd.resolve(strict=True)
    require(folder.parent == root / "lab", "Нужна отдельная папка самосовершенствования")
    args = foundation(network=True)
    bind(args, folder, writable=True)
    bind(args, root / "evolution-cli/gh")
    python = Path(sys.executable).resolve()
    if not python.is_relative_to("/usr"):
        bind(args, python.parents[1])
    programs(args, executable, helper="codex-code-mode-host")
    programs(args, "node", "git", "gh", "uv")
    values = {
        "HOME": folder / "home",
        "GH_CONFIG_DIR": root / "evolution-cli/gh",
        "UV_PYTHON": python,
    }
    for name, value in values.items():
        args.extend(["--setenv", name, str(value)])
    return [*args, "--chdir", str(folder), "--"]


def check(code: Path, venv: Path) -> list[str]:
    args = foundation(network=False)
    python_home = (venv / "bin/python").resolve(strict=True).parents[1]
    if not python_home.is_relative_to("/usr"):
        require((python_home / "lib/python3.13").is_dir(), "Проверьте окружение Python")
        bind(args, python_home)
    bind(args, venv)
    return [
        *args,
        "--ro-bind",
        str(code),
        "/app",
        "--chdir",
        "/app",
        "--setenv",
        "PATH",
        str(venv / "bin") + ":" + os.defpath,
        "--setenv",
        "PYTHONPATH",
        "/app/src",
        "--setenv",
        "HOME",
        "/tmp/user",
        "--setenv",
        "MONTY_BIN",
        str(venv / "bin/monty"),
        "--",
    ]

"""Файлы, которые видят процессы управляемой установки. Рабочие данные и systemd не монтируются."""

import os
import shutil
import sys
from pathlib import Path

from .releases import Invalid, require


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


def workspace(home: Path, cwd: Path, *, runner: str = "", executable: str = "") -> list[str]:
    root = home.resolve()
    folder = cwd.resolve(strict=True)
    require(not root.is_relative_to(folder), "Нужна отдельная папка проекта")
    if folder.is_relative_to(root):
        if folder.is_relative_to(root / "workspace"):
            folder = root / "workspace"
        elif not runner or not folder.is_relative_to(root / "lab"):
            raise Invalid("Служебные каталоги недоступны")
    args = foundation(network=True)
    bind(args, folder, writable=True)
    if runner:
        # Единственный приватный каталог CLI — профиль самого исполнителя.
        bind(args, root / (runner + "-cli"), writable=True)
        for binary in (executable, "node"):
            if path := shutil.which(binary):
                resolved = Path(path).resolve()
                if not resolved.is_relative_to("/usr"):
                    if resolved.parent.name == "bin" and resolved.parents[1].name.startswith("v"):
                        bind(args, resolved.parents[1])
                    else:
                        bind(args, resolved)
                    if Path(path) != resolved:
                        args.extend(["--symlink", str(resolved), path])
    return [*args, "--setenv", "HOME", "/tmp/user", "--chdir", str(cwd), "--"]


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

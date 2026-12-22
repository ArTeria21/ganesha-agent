def package_version() -> str:
    import tomllib
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    try:
        return version("ganesha-agent")
    except PackageNotFoundError:
        # Управляемая сборка загружается из закреплённого дерева исходников.
        project = Path(__file__).resolve().parents[2] / "pyproject.toml"
        return str(tomllib.loads(project.read_text())["project"]["version"])

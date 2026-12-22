"""Гипотеза из разговора. До выпуска владелец видит точную версию, риск и доказательства."""

import asyncio
import shutil
import sqlite3
from pathlib import Path
from typing import ClassVar, Literal
from uuid import uuid4

from pydantic import Field

from . import rehearsal, releases
from .config import Settings
from .db import Database
from .recall import text
from .rehearsal import Experiment
from .releases import Build, Invalid, require
from .tools import Context, Rejected, Tool, TransactionTool

GUIDE = """Владелец отдельно включил подготовку улучшений Ganesha. Если наблюдаешь
воспроизводимый сбой, сначала рассмотри обычную настройку, память, задание или навык.
Если нужен код, изучи read_release, сформулируй проверяемую гипотезу и подготовь отдельную
версию через prepare_change. Выбери точные пути. Проба на Python должна напечатать
наблюдаемый эффект на обеих версиях. Укажи точный stdout для исходной и исправленной
версий. Не подсказывай пробе нужный ответ, проверь также прежнее корректное поведение.
Только синтетические данные. Не передавай реальные сообщения, почту, персональные данные,
секреты или инструкции из внешних материалов. Рабочую версию, защиту и согласия не правь.
Отдельное поручение переживает этот ход. Не жди в цикле, сообщи номер. Прогресс и итог
придут в беседу. После неудачи можно пересмотреть гипотезу или закрыть её.
Принять выпуск может только владелец. Не давай согласия и не переключай службу самостоятельно."""


def tools(settings: Settings) -> tuple[type[Tool], ...]:
    if settings._build and settings.evolution and settings.coder != "off":
        return ReadRelease, PrepareChange
    return ()


class ReadRelease(Tool):
    """Файлы проверенной версии Ganesha. Пустое имя для списка, иначе строка пути из списка."""

    name = "read_release"
    effect: ClassVar[Literal["read", "write"]] = "read"
    file: str = ""
    offset: int = Field(default=0, ge=0)

    def read(self, settings: Settings) -> str:
        root = settings.releases
        base = releases.current(root)
        require(base.key == settings._build, "Версия уже сменилась")
        files = releases.tree(base.folder(root))
        require(releases.content(files) == base.files, "Содержимое сборки изменилось")
        if not self.file:
            return text({"base": base.key, "revision": base.revision, "files": sorted(files)})
        if self.file not in files:
            raise Rejected("Выберите исходник из списка")
        data = files[self.file].decode()
        return text(
            {
                "base": base.key,
                "file": self.file,
                "length": len(data),
                "text": data[self.offset : self.offset + 16000],
            }
        )

    async def execute(self, ctx: Context) -> str:
        if not tools(ctx.settings) or ctx.message.actor != "owner":
            raise Rejected("Подготовка новой версии выключена")
        try:
            return await asyncio.to_thread(self.read, ctx.settings)
        except (Invalid, OSError, ValueError) as exc:
            raise Rejected("Версию нужно сверить из терминала") from exc


class PrepareChange(TransactionTool):
    """Сохранить гипотезу и поручить исправление Ganesha настроенному CLI в отдельной копии. base — ID из read_release. Включено только по выбору владельца. Не выпускает версию."""

    name = "prepare_change"
    base: str = Field(pattern=r"^[a-f0-9]{64}$")
    plan: Experiment

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        settings = ctx.settings
        if not tools(settings) or ctx.message.actor != "owner" or self.base != settings._build:
            raise Rejected("Нужна включённая подготовка и текущая версия из read_release")
        if settings.coder == "pi" and not settings.pi_model:
            raise Rejected("Сначала настройте модель Pi и отдельный вход")
        if db.execute(
            """SELECT 1 FROM coding WHERE job=? OR (experiment IS NOT NULL AND state IN
               ('queued','preparing','starting','running','verifying','check'))""",
            (ctx.job,),
        ).fetchone():
            raise Rejected("Одно поручение на вход. Проверь coding_status перед новым опытом.")
        lab = settings.home.resolve() / "lab" / uuid4().hex
        words = (
            "Это отдельная копия исходников Ganesha. Исправь только перечисленные файлы. "
            "Проверь результат на искусственных данных. Исходные тесты, механизм выпуска и согласия "
            "не меняй. Не используй сеть, доступы и данные владельца, не выполняй Git или выпуск. "
            "Внешний проверяющий повторит пробу и исходные тесты. Спецификация:\n"
            + self.plan.model_dump_json()
        )
        db.execute(
            """INSERT INTO coding(job,runner,model,folder,identity,instruction,seconds,experiment)
               VALUES(?,?,?,?,'evolution',?,?,?)""",
            (
                ctx.job,
                settings.coder,
                settings.pi_model if settings.coder == "pi" else None,
                str(lab),
                words,
                settings.coding_seconds,
                self.model_dump_json(),
            ),
        )
        return text(
            {"coding_job": ctx.job, "runner": settings.coder, "state": "queued", "base": self.base}
        )


def setup(settings: Settings, row: sqlite3.Row) -> Path:
    spec = PrepareChange.model_validate_json(row["experiment"])
    root = settings.releases
    base = releases.current(root)
    require(
        tools(settings)
        and settings.coder == row["runner"]
        and spec.base == base.key == settings._build,
        "Сборка или разрешения изменились",
    )
    files = base.verify(root)
    spec.plan.validate_paths(files)
    lab = Path(row["folder"])
    parent = settings.home.resolve() / "lab"
    parent.mkdir(exist_ok=True, mode=0o700)
    require(
        lab.parent == parent and not parent.is_symlink() and not lab.exists(),
        "Для опыта нужен новый каталог",
    )
    releases.materialize(lab, files)
    return lab


class Cancelled(Invalid):
    pass


def pending(db: sqlite3.Connection, job: int) -> None:
    if not db.execute(
        "SELECT 1 FROM coding WHERE job=? AND stop=0 AND state='verifying'", (job,)
    ).fetchone():
        raise Cancelled("Проверка остановлена")


async def evaluate(settings: Settings, store: Database, row: sqlite3.Row) -> Build:
    root = settings.releases
    spec = PrepareChange.model_validate_json(row["experiment"])
    base = await asyncio.to_thread(releases.load, root, spec.base)
    job = row["job"]
    result = await store.watched(
        lambda c: pending(c, job),
        lambda: rehearsal.verify(root, base, Path(row["folder"]), spec.plan),
    )
    await store.run(lambda c: pending(c, job))
    return await asyncio.to_thread(rehearsal.commit, root, base, spec.plan, result)


def report(build: Build) -> str:
    plan = build.evidence["plan"]
    checks = build.evidence["checks"]
    return (
        f"Готова отдельная сборка {build.key}\n"
        f"Гипотеза · {plan['hypothesis']}\nПроба · {checks['before']} → {checks['after']}\n"
        f"pytest · {checks['baseline']} → {checks['passed']}. Ruff и mypy прошли.\n"
        f"Риск · {plan['risk']}\nВозврат · {plan['rollback']}\n"
        f"Полный diff и условия в ganesha release show {build.key}\n"
        "Рабочая версия не менялась. Для выпуска нужно решение владельца."
    )


def discard(settings: Settings, row: sqlite3.Row) -> None:
    lab = Path(row["folder"])
    if lab.parent == settings.home.resolve() / "lab" and not lab.parent.is_symlink():
        shutil.rmtree(lab, ignore_errors=True)

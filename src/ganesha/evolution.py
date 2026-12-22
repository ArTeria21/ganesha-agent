"""Гипотеза из разговора. До выпуска владелец видит точную версию, риск и доказательства."""

import asyncio
import re
import shutil
import sqlite3
from pathlib import Path
from typing import ClassVar, Literal
from uuid import uuid4

from pydantic import Field

from . import rehearsal, releases, rollout
from .config import Settings
from .db import Database
from .inbox import Input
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
Проверенный опыт не выпускается напрямую. Владелец переносит правку в main через PR
и обновляет службу командой ganesha update на сервере. Не давай согласия и не переключай
службу самостоятельно."""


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
        "Рабочая версия не менялась. Опыт не выпускается напрямую. Проверьте полный diff "
        "в файле, перенесите правку в main через PR и выполните на сервере ganesha update.\n"
        f"Отказаться · /release reject {build.key}"
    )


def discard(settings: Settings, row: sqlite3.Row) -> None:
    lab = Path(row["folder"])
    if lab.parent == settings.home.resolve() / "lab" and not lab.parent.is_symlink():
        shutil.rmtree(lab, ignore_errors=True)


RELEASE = re.compile(r"/release (approve|reject) ([a-f0-9]{64})")


CARD = """SELECT n.run,card.id,a.body FROM inbox i JOIN routes r USING(route,session,generation)
           JOIN inbox card USING(route,session,generation)
           JOIN coding_notes n ON n.job=card.id JOIN coding c ON c.job=n.run
           JOIN outbox a ON a.job=card.id AND a.part=0 AND a.kind='coding'
           JOIN outbox b ON b.job=card.id AND b.part=1 AND b.kind='answer'
           WHERE i.id=? AND card.id<i.id AND card.source=i.source AND n.kind='result' AND c.state='done'
           AND c.candidate=? AND json_extract(c.experiment,'$.base')=?"""


def redisplay(db: sqlite3.Connection, settings: Settings, job: int, item: Input) -> bool:
    """Повторить обе сохранённые части в исходной беседе, без нового опыта или решения."""
    from .work import finish

    match = re.fullmatch(r"/release show ([a-f0-9]{64})", item.text)
    if not match or not item.unquoted or not settings.evolution or not settings._build:
        return False
    card = db.execute(
        CARD + " ORDER BY card.id DESC LIMIT 1",
        (job, match[1], settings._build),
    ).fetchone()
    if not card:
        return False
    run, prior, title = card
    finish(db, job, "done", title)
    db.execute("UPDATE outbox SET kind='coding' WHERE job=?", (job,))
    db.execute(
        """INSERT INTO outbox(job,part,route,kind,body)
           SELECT ?,part,route,kind,body FROM outbox WHERE job=? AND part=1""",
        (job, prior),
    )
    db.execute("INSERT INTO coding_notes(job,run,kind) VALUES(?,?,'result')", (job, run))
    return True


def ordered(db: sqlite3.Connection, settings: Settings, job: int, item: Input) -> bool:
    """Решение возможно только после доставки обеих частей хостом в ту же беседу."""
    match = RELEASE.fullmatch(item.text)
    if not match or not item.unquoted or not item.external_id.isdigit() or not settings.evolution:
        return False
    return bool(
        settings._build
        and db.execute(
            CARD
            + """
             AND a.state IN ('sent','verified') AND b.state='sent'
             AND CAST(b.message_id AS INTEGER)>0 AND CAST(b.message_id AS INTEGER)<?
             AND (a.state='verified' OR CAST(a.message_id AS INTEGER)<CAST(b.message_id AS INTEGER))
             AND (? IS NULL OR ?=card.id)""",
            (job, match[2], settings._build, int(item.external_id), item.reply_to, item.reply_to),
        ).fetchone()
    )


async def release(store: Database, settings: Settings, job: int, item: Input) -> str:
    """Во время переключения команда лежит в очереди. Новая служба доставляет итог."""
    match = RELEASE.fullmatch(item.text)
    assert match
    key = match[2]
    home = settings.releases.parent
    service = rollout.Systemd(home)
    try:
        if not await asyncio.to_thread((home / "manager/gate.pyz").is_file):
            return "Для выпуска установите службу через ganesha service install."
        state = await asyncio.to_thread(rollout.read, home)
        if key not in state.entries:
            if not await store.run(lambda db: ordered(db, settings, job, item)):
                return "Показ или разрешение уже не действуют."
            approved = match[1] == "approve"
            if approved and await store.rows(
                """SELECT 1 FROM inbox WHERE id>? AND route=? AND status='queued'
                   AND actor='control' AND json_extract(payload,'$.text')=?""",
                job,
                item.route,
                "/release reject " + key,
            ):
                return "Получен последующий отказ."
            await asyncio.to_thread(rollout.decide, home, settings._build, key, job, approved)
            state = await asyncio.to_thread(rollout.read, home)
        if state.entries[key]["stage"] == "queued":
            # Запрос обрабатывает другой unit. Остановленный poller ему не нужен.
            try:
                await asyncio.to_thread(service.run, "start", "--no-block", service.gate)
                while state.entries[key]["stage"] in rollout.PENDING:
                    await asyncio.sleep(0.5)
                    state = await asyncio.to_thread(rollout.read, home)
                    if state.entries[key]["stage"] in rollout.PENDING:
                        running = await asyncio.to_thread(
                            service.run, "is-active", service.gate, check=False
                        )
                        if running not in ("active", "activating"):
                            state = await asyncio.to_thread(rollout.abandon, home, key)
                            break
            except Invalid:
                state = await asyncio.to_thread(rollout.abandon, home, key)
        return state.outcome(key)
    except Invalid as exc:
        return str(exc)
    except (OSError, ValueError):
        return "Не удалось подтвердить выпуск. Проверьте ganesha service status."

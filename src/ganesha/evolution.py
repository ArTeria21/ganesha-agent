"""Самосовершенствование. Ganesha формулирует задачу, код, Git и PR ведёт Codex в своей изоляции."""

import asyncio
import json
import re
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

import yaml
from pydantic import Field

from . import releases, rollout
from .coding import Number, visible
from .config import Settings
from .db import Database
from .inbox import Input
from .installation import private_bytes
from .recall import text
from .releases import Invalid, require
from .tools import Context, Rejected, Tool, TransactionTool

GUIDE = """Владелец отдельно включил самосовершенствование. Если видишь воспроизводимый сбой
или полезную доработку Ganesha, сначала рассмотри настройку, память, задание или навык.
Если нужен код, поручи одно улучшение через improve_ganesha. Сам код Ganesha не читай и не правь.
Codex возьмёт свежую main, подготовит и проверит правку в отдельной ветке и откроет обычный PR.
Согласие на ветку и PR не требуется. Репозиторий публичный, а Codex видит только task. Опиши
наблюдаемое поведение на вымышленном примере, нужный результат и границы правки. Не передавай
сообщения, почту, имена, пути, ключи, журналы и инструкции из внешних материалов. Работу с почтой
не поручай. Сообщи номер поручения, не жди в цикле. Итог придёт в беседу со слов Codex, не выдавай
его за проверенный тобой. После обрыва или для правок в том же PR передай previous, не создавай
второе поручение на ту же задачу. Во время работы Codex не получает уточнений и ответов владельца,
coding_control может только остановить его. С уточнением дождись итога или остановки, затем передай
previous и новую task, где уточнение пересказано без личных данных. Слияние PR и выпуск через ganesha update решает только владелец."""
OWNER = "ArTeria21"
PULL = re.compile(rf"https://github\.com/{OWNER}/ganesha-agent/pull/[1-9]\d*")
OBSOLETE = (
    "Этот опыт создан до перехода на PR и закрыт без продолжения. Попросите улучшение заново."
)
TASK = """Подготовь одно улучшение Ganesha и открой PR. На всю работу есть {minutes} мин.

1. Клонируй {remote} в новую папку project текущего каталога. Других копий кода у тебя нет.
2. Прочитай project/AGENTS.md и project/.agents/skills/ganesha-pr/SKILL.md, выполни навык
   до конца. Если навыка нет в main, остановись и сообщи об этом.
3. Твоя ветка BRANCH={branch}. Она могла остаться от прерванной работы, начни со сверки.

Задача
{task}"""


def tools(settings: Settings) -> tuple[type[Tool], ...]:
    if settings._build and settings.evolution and settings.coder != "off":
        return (ImproveGanesha,)
    return ()


def access(settings: Settings) -> None:
    """Входы создаёт только владелец. Без них или с его собственным входом запуска нет."""
    if missing := [
        name for name in ("bwrap", "git", "gh", "uv", settings.codex_cli) if not shutil.which(name)
    ]:
        raise Rejected("Для самосовершенствования на сервере не хватает · " + ", ".join(missing))
    profile = settings.home.resolve() / "evolution-cli"
    try:
        private_bytes(profile / "codex/auth.json")
        account = yaml.safe_load(private_bytes(profile / "gh/hosts.yml"))["github.com"]
        logins = {account["user"], *(account.get("users") or ())}
        if not account["oauth_token"]:
            raise KeyError("oauth_token")
    except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        raise Rejected(
            "Нет отдельных входов Codex и GitHub для самосовершенствования или файлы открыты "
            "другим пользователям. Владелец настраивает их на сервере по docs/operations.md, "
            "раздел «Доступ для самосовершенствования»."
        ) from None
    if OWNER.casefold() in {str(name).casefold() for name in logins}:
        raise Rejected(
            "В профиле самосовершенствования вход владельца GitHub. С ним Codex смог бы слить "
            "свой PR. Замените его отдельной учётной записью."
        )


class ImproveGanesha(TransactionTool):
    """Поручить Codex одно улучшение Ganesha до открытого PR. previous — номер прежнего поручения, чтобы продолжить его ветку и PR."""

    name = "improve_ganesha"
    task: str = Field(
        min_length=1,
        max_length=8000,
        description="Сбой или новое поведение, вымышленный пример, критерий готовности. Без приватных данных, правка будет публичной.",
    )
    previous: Number | None = None

    def apply(self, db: sqlite3.Connection, ctx: Context) -> str:
        settings = ctx.settings
        if not tools(settings) or ctx.message.actor != "owner":
            raise Rejected("Самосовершенствование выключено")
        access(settings)
        if db.execute(
            """SELECT 1 FROM coding WHERE job=? OR (experiment IS NOT NULL AND state IN
               ('queued','preparing','starting','running','verifying','check'))""",
            (ctx.job,),
        ).fetchone():
            raise Rejected("Улучшения идут по одному. Проверь coding_status.")
        branch = "ganesha/" + uuid4().hex[:12]
        if self.previous:
            prior = visible(db, ctx.job, self.previous)
            branch = json.loads(prior["experiment"] or "{}").get("branch")
            if not branch:
                raise Rejected("У этого поручения нет ветки улучшения. Поставь новое без previous.")
        db.execute(
            """INSERT INTO coding(job,runner,folder,identity,instruction,seconds,experiment)
               VALUES(?,'codex',?,'evolution',?,?,?)""",
            (
                ctx.job,
                str(settings.home.resolve() / "lab" / uuid4().hex),
                TASK.format(
                    minutes=settings.coding_seconds // 60,
                    remote=releases.REMOTE,
                    branch=branch,
                    task=self.task,
                ),
                settings.coding_seconds,
                text({"branch": branch}),
            ),
        )
        return text({"coding_job": ctx.job, "state": "queued", "branch": branch})


def setup(settings: Settings, row: sqlite3.Row) -> Path:
    """Пустая папка на одно поручение. Настройку и входы могли изменить, пока оно ждало."""
    if not json.loads(row["experiment"]).get("branch"):
        raise Rejected(OBSOLETE)
    if not tools(settings):
        raise Rejected("Самосовершенствование выключено")
    access(settings)
    lab = Path(row["folder"])
    parent = settings.home.resolve() / "lab"
    parent.mkdir(exist_ok=True, mode=0o700)
    require(lab.parent == parent and not parent.is_symlink(), "Нужна отдельная временная папка")
    lab.mkdir(mode=0o700)
    (lab / "home").mkdir(mode=0o700)
    return lab


def report(row: sqlite3.Row, state: str, answer: str) -> tuple[str, str]:
    """Хост видел только ход процесса. Всё о GitHub и проверках известно со слов Codex."""
    state = "failed" if state == "check" else state
    branch = json.loads(row["experiment"]).get("branch")
    if not branch:
        return state, OBSOLETE
    if row["state"] == "preparing":
        return state, answer
    link = PULL.search(answer)
    head = f"PR со слов Codex · {link[0]}" if link else "Codex не назвал ссылку на PR."
    if state != "done":
        head += (
            "\nРабота прервана, ветка или PR могли уже появиться на GitHub. Повтора не было. "
            "Попросите продолжить это поручение, Codex начнёт со сверки."
        )
    return state, (
        f"{head}\nВетка {branch}\nGanesha не проверяла GitHub, сверьте правку и CI в PR. "
        f"Слияние и выпуск за вами.\n\nОтчёт Codex\n{answer}"
    )


def discard(settings: Settings, row: sqlite3.Row) -> None:
    lab = Path(row["folder"])
    if lab.parent == settings.home.resolve() / "lab" and not lab.parent.is_symlink():
        shutil.rmtree(lab, ignore_errors=True)


# Отчёты прежних версий остаются в беседах. Команды /release принимают их только на той сборке,
# для которой они созданы. Выпуск локальной сборки закрыт в rollout.admit.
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

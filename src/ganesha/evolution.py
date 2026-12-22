"""Самосовершенствование. Ganesha формулирует задачу, код, Git и PR ведёт Codex в своей изоляции."""

import json
import re
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

import yaml
from pydantic import Field

from . import releases
from .coding import Number, visible
from .config import Settings
from .installation import private_bytes
from .recall import text
from .releases import require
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
previous и новую task, где уточнение пересказано без личных данных. Слияние PR и выпуск командой /update решает только владелец."""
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

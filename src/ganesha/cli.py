import argparse
import asyncio
import json
import re
import sqlite3
import time
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from . import package_version
from .config import Settings
from .db import Database
from .inbox import Input, accept
from .schema import VERSION
from .work import recover, resolve


def check_build(root: Path) -> str:
    """По запросу владельца повторить проверку с диска, не запуская код сборки."""
    from . import releases

    try:
        build = releases.current(root)
        if not re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", build.revision):
            raise ValueError
    except (OSError, ValueError, TypeError, releases.Invalid):
        raise RuntimeError("Проверьте указатель current и манифест сборки.") from None
    try:
        build.verify(root)
    except (OSError, KeyError, TypeError, ValueError, releases.Invalid) as exc:
        reason = str(exc) if isinstance(exc, releases.Invalid) else type(exc).__name__
        # Имена незарегистрированных файлов и их содержимое могут быть приватными.
        try:
            actual = releases.tree(build.folder(root))
            expected = releases.export(root, build.revision)
        except (OSError, ValueError, releases.Invalid):
            reason += ". Не удалось сверить дерево с локальной историей Git"
        else:
            changed = {k for k in expected if k in actual and actual[k] != expected[k]}
            missing = expected.keys() - actual.keys()
            extra = actual.keys() - expected.keys()
            if changed or missing or extra:
                reason += (
                    f". Относительно Git изменено {len(changed)}, отсутствует {len(missing)}, "
                    f"лишних {len(extra)}"
                )
                for name in ("uv.lock", "pyproject.toml"):
                    if name in changed or name in missing:
                        reason += f" · проверьте {name}"
        raise RuntimeError(f"Сборка {build.key} · {reason}") from None
    if build.schema != VERSION:
        raise RuntimeError(f"Схема сборки {build.schema} не совпадает с версией CLI {VERSION}.")
    return f"Сборка {build.key} · исходники, uv.lock и окружение совпадают с манифестом"


def status(db: sqlite3.Connection, *, busy: bool | None = None) -> str:
    from .telegram_status import describe

    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise RuntimeError("Ошибка проверки SQLite")
    counts = db.execute("SELECT status,count(*) FROM inbox GROUP BY status")
    jobs = ", ".join(f"{key}={count}" for key, count in counts) or "нет"
    pending = db.execute(
        "SELECT count(*) FROM outbox WHERE state NOT IN ('sent','verified','cancelled')"
    ).fetchone()[0]
    unknown = [
        str(r[0])
        for r in db.execute(
            "SELECT job FROM calls JOIN turns ON turns.id=calls.turn WHERE state='unknown' AND resolution IS NULL"
        )
    ]
    coding = [
        f"{r['job']} {r['runner']} · {r['state']}"
        for r in db.execute(
            "SELECT job,runner,state FROM coding WHERE state IN ('queued','preparing','starting','running','verifying','check')"
        )
    ]
    incoming = [
        f"event:{r[0]}"
        for r in db.execute(
            """SELECT task FROM inbox WHERE actor='peer' AND status!='forgotten'
                 GROUP BY task ORDER BY max(id) DESC LIMIT 10"""
        )
    ]
    delivery_status = {
        "sending": "жду подтверждения",
        "unknown": "исход неизвестен, нужна сверка",
        "failed": "доставка отклонена",
        "pending": "ожидается повтор доставки",
    }
    delivery = [
        f"{r['job']}/{r['part'] + 1} {r['state']} · {delivery_status[r['state']]}"
        for r in db.execute(
            """SELECT job,part,state FROM outbox WHERE state IN ('sending','unknown') OR (state='pending' AND retry_at>0)
               UNION ALL SELECT * FROM (SELECT job,part,state FROM outbox WHERE state='failed'
                                         ORDER BY job DESC,part LIMIT 10)"""
        )
    ]
    from .timetable import local

    scheduled = db.execute("SELECT count(*) FROM runs WHERE ended IS NULL").fetchone()[0]
    upcoming = db.execute(
        """SELECT id,next_at,zone FROM plans p WHERE state='on' AND next_at IS NOT NULL
           AND NOT EXISTS (SELECT 1 FROM runs WHERE plan=p.id AND ended IS NULL)
           ORDER BY next_at,p.id LIMIT 1"""
    ).fetchone()
    queue = f"Расписания · в работе {scheduled}"
    if upcoming:
        number, due, zone = upcoming
        queue += f" · ближайшее №{number} · {local(due, zone)} {zone}"
    seen = db.execute("""SELECT received,position FROM telegram JOIN offsets
                        ON source='telegram:'||bot""").fetchone()
    waiting, delivered = db.execute(
        """SELECT count(*) FILTER (WHERE state NOT IN ('sent','verified','cancelled')),
                  max(delivered) FILTER (WHERE state='sent')
           FROM outbox WHERE route LIKE 'telegram:%' AND kind NOT IN ('progress','summary')"""
    ).fetchone()
    last = (
        f"последняя квитанция {int(time.time() - delivered)} с назад"
        if delivered
        else "квитанций нет"
    )
    return (
        f"Ganesha {package_version()} · SQLite {sqlite3.sqlite_version} · "
        f"схема {VERSION} · FTS5 OK\nЗадания: {jobs} · Без подтверждения доставки: {pending}"
        f"\n{queue}\n{describe(db, busy=busy)}"
        f"\nДоставка Telegram · без подтверждения {waiting} · {last}"
        + ("\nПоследние входящие A2A · " + ", ".join(incoming) if incoming else "")
        + ("\nПоручения CLI (ganesha inspect) · " + ", ".join(coding) if coding else "")
        + ("\nНужна сверка (ganesha inspect): " + ", ".join(unknown) if unknown else "")
        + ("\nДоставка (задание/часть): " + ", ".join(delivery) if delivery else "")
        + (f"\nTelegram · следующий offset {seen['position']}" if seen else "")
    )


async def show_local(store: Database) -> bool:
    rows = await store.rows(
        """SELECT o.*,i.status FROM outbox o JOIN inbox i ON o.job=i.id
           WHERE o.route='local' AND o.state='pending' ORDER BY job,part"""
    )
    for row in rows:
        print(row["body"], flush=True)
        await store.execute(
            "UPDATE outbox SET state='sent', delivered=? WHERE job=? AND part=?",
            time.time(),
            row["job"],
            row["part"],
        )
    return all(r["status"] == "done" for r in rows)


async def local_chat(
    store: Database, settings: Settings, text: str | None, *, quiet: bool = False
) -> None:
    from .direct import Router
    from .engine import Engine
    from .memory_files import refresh
    from .tracing import exporting

    if text is not None and not text.strip():
        raise ValueError("Пустая реплика")
    await store.run(recover)
    if text is not None:
        item = Input(external_id=uuid4().hex, route="local", actor="owner", text=text)
        await accept(store, "terminal", [item], settings=settings)
    previous_ok = await show_local(store)
    jobs = await store.rows(
        "SELECT id,task FROM inbox WHERE route='local' AND status='queued' ORDER BY id"
    )
    complete = True
    if jobs:
        async with Router(settings, store) as model, exporting(settings):
            from . import a2a, office, research, schedule
            from .mcp_tools import MCP_TOOLS
            from .memory import MEMORY_TOOLS
            from .skills import SKILL_TOOLS
            from .terminal_progress import progress
            from .tools import LOCAL_TOOLS

            engine = Engine(
                settings,
                store,
                model,
                (
                    *LOCAL_TOOLS,
                    *MEMORY_TOOLS,
                    *SKILL_TOOLS,
                    *MCP_TOOLS,
                    *schedule.TOOLS,
                    *a2a.tools(settings),
                    *office.owner_tools(),
                    *research.tools(settings),
                ),
            )
            for row in jobs:
                async with progress(store, row["task"], quiet=quiet):
                    await engine.run(row["id"])
            complete = await show_local(store)
    await refresh(store, settings.home)
    if not complete or (text is None and not previous_ok):
        raise SystemExit(1)


async def memory_command(args: argparse.Namespace, store: Database, settings: Settings) -> None:
    from . import memory_files
    from .forget import forget
    from .recall import find, index, read, text
    from .tools import ToolFailure

    name = args.action
    try:
        if name == "list":
            for row in await store.rows(
                "SELECT id,name,archived,verdict FROM current_memory ORDER BY name"
            ):
                print(f"memo:{row[0]} · {row[1]} · {row[3] or ('архив' if row[2] else 'текущая')}")
        elif name == "read":
            print(text(await store.run(lambda db: read(db, args.address, None))))
        elif name == "find":
            print(
                text(await store.run(lambda db: find(db, args.query, "all", args.exact, 10, None)))
            )
        elif name == "forget":
            print(await store.run(lambda db: forget(db, store.path, args.address, args.confirm)))
        elif name == "rebuild":
            await store.run(lambda db: index(db, rebuild=True))
            print("Индекс перестроен")
        else:
            if name == "import":
                print(
                    await store.run(
                        lambda db: memory_files.import_file(db, settings.home, args.key)
                    )
                )
            print(await store.run(lambda db: memory_files.export(db, settings.home, args.key)))
    except ToolFailure as exc:
        raise RuntimeError(str(exc)) from None


async def run(args: argparse.Namespace, settings: Settings) -> None:
    command = args.command
    create = command == "init"
    await asyncio.to_thread(settings.prepare, create=create)
    if command == "serve" and settings._managed and not args.build:
        raise RuntimeError("Установлена проверенная версия. Используйте ganesha release run")
    if command == "serve" and args.build:
        from .releases import enter

        settings._build = await asyncio.to_thread(enter, settings.releases, args.build, VERSION)
    async with Database(settings.database, create=create) as store:
        if command == "serve" and settings._build and (settings.home / "manager/gate.pyz").exists():
            from .service import local_probe

            await local_probe(store, settings)
        if command in {"init", "chat", "continue", "serve"}:
            from .sources import expire

            await asyncio.to_thread(expire, settings.home, settings.source_days)
        if command == "release":
            from .releases import initialize

            build = await asyncio.to_thread(
                initialize, settings.releases, args.repo, VERSION, offline=args.offline
            )
            print(f"Исходная сборка {build.key} · Git {build.revision}. Служба не запущена.")
            return
        if create:
            from .memory_files import start_files

            await store.run(lambda db: start_files(db, settings.home))
        if command == "google":
            from .google_api import disconnect, profile_id
            from .google_auth import accounts

            if args.action == "disconnect":
                print(await disconnect(store, settings, args.profile))
            else:
                for path, account in (await asyncio.to_thread(accounts, settings.home)).items():
                    print(f"{profile_id(path)} · {account.email} · {account.access()}")
            return
        if command == "memory":
            await memory_command(args, store, settings)
        elif command in {"pair", "serve"}:
            from .service import telegram

            await telegram(store, settings, pair=command == "pair")
        elif command in {"chat", "continue"}:
            await local_chat(store, settings, getattr(args, "text", None), quiet=args.quiet)
        elif command in {"inspect", "resolve", "retry-delivery"}:
            from .turns import arguments, decode

            await store.run(recover)
            if command == "retry-delivery":
                from .delivery import retry_delivery

                await store.run(
                    lambda c: retry_delivery(
                        c, args.job, received=args.received, missing=args.missing
                    )
                )
                print("Состояние доставки обновлено. Для досылки запустите ganesha serve.")
                return
            if command == "resolve":
                await store.run(lambda c: resolve(c, args.job, args.outcome))
                print("Результат сверки сохранён. Никаких действий не выполнялось.")
                return
            rows = await store.rows(
                """SELECT t.*,c.ordinal,c.resolution FROM calls c JOIN turns t ON t.id=c.turn
                    WHERE job=? AND state='unknown'""",
                args.job,
            )
            from .coding import summary

            remote = await store.rows(
                """SELECT d.job,root,peer,method,message_id AS messageId,remote AS taskId,
                     context AS contextId,d.state,json_extract(i.payload,'$.text') AS request
                     FROM delegations d JOIN inbox i ON i.id=d.job
                     WHERE d.job=?1 OR root=?1 ORDER BY d.job""",
                args.job,
            )
            for record in remote:
                print("A2A", json.dumps(dict(record), ensure_ascii=False))
            runs = await store.rows("SELECT * FROM coding WHERE job=?", args.job)
            for run in runs:
                print(
                    json.dumps(
                        {
                            **summary(run),
                            "changes": run["changes"],
                            "pid": run["pid"],
                            "thread": run["thread"],
                            "turn": run["turn"],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            changes = await store.rows(
                """SELECT position,state,receipt,marker FROM actions WHERE job=? ORDER BY position""",
                args.job,
            )
            for change in changes:
                print(
                    f"Операция {change['position'] + 1} · {change['state']} · {change['marker']} · {change['receipt'] or '—'}"
                )
            parts = await store.rows(
                """SELECT part,kind,state,message_id,error,body FROM outbox
                WHERE job=? AND route LIKE 'telegram:%' ORDER BY part""",
                args.job,
            )
            views = await store.rows(
                """SELECT id,model,preferred,mode,reason,state,metrics,forms,input_tokens,output_tokens
                   FROM context_views WHERE job=? ORDER BY id""",
                args.job,
            )
            for view in views:
                data = json.loads(view["metrics"])
                changes = json.loads(view["forms"])
                print(
                    f"Контекст {view['id']} · {view['model']} · {view['preferred']} → {view['mode']} "
                    f"({view['reason']}) · {view['state']} · {data['wire']} Б · вход ≈ {data['estimate']}, "
                    f"резерв {data['reserve']}, факт {view['input_tokens'] or '—'}/{view['output_tokens'] or '—'}"
                )
                if changes:
                    print("Короткие формы", ", ".join(f"{step} {key}" for step, key in changes))
            if not rows and not parts and not views and not changes and not runs and not remote:
                raise RuntimeError("У задания нет действий с неизвестным результатом или доставки")
            for row in rows:
                if not row["response"]:
                    print("Содержание действия удалено", row["resolution"] or "нужна сверка")
                    continue
                call = decode(row).tool_calls[row["ordinal"]]
                params = "" if call.tool_name == "a2a_action" else repr(arguments(call)) + " "
                print(call.tool_name, params + (row["resolution"] or "нужна сверка"))
            for part in parts:
                label = "Текст"
                if not part["body"]:
                    label = "Содержимое удалено"
                elif part["kind"] in ("document", "answer"):
                    from .artifacts import document_info

                    file = document_info(part["kind"], part["body"])
                    label = f"{file.name!r} · {file.size} Б · SHA-256 {file.digest}"
                print(
                    f"{part['part'] + 1}. {label} · {part['state']} · {part['message_id'] or part['error'] or '—'}"
                )
        elif command == "jobs":
            from .inbox import insert
            from .schedule import menu

            def manage(db: sqlite3.Connection) -> str:
                words = " ".join(args.words)
                job, _ = insert(
                    db,
                    "terminal",
                    Input(
                        actor="control",
                        route="jobs",
                        text="/jobs " + words,
                        external_id=uuid4().hex,
                    ),
                )
                result = menu(db, settings, "local", job, words)
                db.execute("UPDATE inbox SET status='done' WHERE id=?", (job,))
                return result

            print(await store.run(manage))
        elif command == "model":
            from .catalog import refresh_all
            from .routing import model_menu

            if args.words == ["refresh"]:
                for result in await refresh_all(store, settings):
                    print(result)
            else:
                print(await store.run(lambda db: model_menu(db, settings, " ".join(args.words))))
        elif command == "probe" and args.route == "parallel":
            from .research import probe_parallel

            print(await probe_parallel(settings, store))
        elif command == "probe":
            from .direct import Router, probe

            async with Router(settings, store) as router:
                print(await probe(router, args.route))
        elif command == "resolve-cost":
            from .costs import reconcile

            await store.run(lambda db: reconcile(db, args.number, args.amount))
            print("Стоимость сверена.")
        elif command == "login":
            from .direct import login

            await login(settings, print)
            print("Профиль Codex сохранён.")
        else:
            print(await store.run(lambda db: status(db, busy=False)))
            print(settings.tracing_status())
            print(f"Рабочая папка: {settings.workspace}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="ganesha")
    parser.add_argument("--home", type=Path, help="отдельная установка без файла .env проекта")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="мастер установки и входа").add_argument(
        "--check", action="store_true", help="проверка без записи и сети"
    )
    release = commands.add_parser("release", help="локальные сборки").add_subparsers(
        dest="action", required=True
    )
    seed = release.add_parser("init", help="первая установка из локального Git HEAD")
    seed.add_argument("repo", type=Path)
    seed.add_argument("--offline", action="store_true")
    release.add_parser("show").add_argument("key", nargs="?", default="")
    release.add_parser("run", help="запуск проверенной версии в терминале")
    commands.add_parser("update", help="обновить службу до общей main").add_argument(
        "--check", action="store_true", help="сравнить с main без изменения службы"
    )
    service = commands.add_parser("service", help="управление systemd --user").add_subparsers(
        dest="action", required=True
    )
    for action in ("install", "start", "restart", "stop", "status", "remove"):
        service.add_parser(action)
    service.add_parser("recover").add_argument("key")
    backup = commands.add_parser("backup", help="закрытая копия данных").add_subparsers(
        dest="action", required=True
    )
    backup.add_parser("create").add_argument("destination", type=Path)
    restore = backup.add_parser("restore")
    restore.add_argument("archive", type=Path)
    restore.add_argument("destination", type=Path)
    restore.add_argument("--journal", type=Path, help="актуальный каталог удалений при утрате базы")
    commands.add_parser("serve").add_argument("--build", help=argparse.SUPPRESS)
    commands.add_parser("status").add_argument(
        "--build", action="store_true", help="сверить файлы и окружение выбранной сборки"
    )
    for command in ("init", "login", "pair"):
        commands.add_parser(command)
    chat = commands.add_parser("chat")
    chat.add_argument("text")
    for conversation in (chat, commands.add_parser("continue")):
        conversation.add_argument(
            "-q", "--quiet", action="store_true", help="Без прогресса в терминале"
        )
    google = commands.add_parser("google").add_subparsers(dest="action", required=True)
    google.add_parser("list")
    google.add_parser("disconnect").add_argument("profile")
    memory = commands.add_parser("memory").add_subparsers(dest="action", required=True)
    for action in ("list", "rebuild"):
        memory.add_parser(action)
    for action in ("export", "import"):
        memory.add_parser(action).add_argument("key")
    memory.add_parser("read").add_argument("address")
    find = memory.add_parser("find")
    find.add_argument("query")
    find.add_argument("--exact", action="store_true")
    purge = memory.add_parser("forget")
    purge.add_argument("address")
    purge.add_argument("--confirm")
    commands.add_parser("model").add_argument("words", nargs="*")
    commands.add_parser("jobs").add_argument("words", nargs="*")
    commands.add_parser("probe").add_argument("route")
    cost = commands.add_parser("resolve-cost")
    cost.add_argument("number", type=int)
    cost.add_argument("amount", type=Decimal)
    commands.add_parser("inspect").add_argument("job", type=int)
    retry = commands.add_parser("retry-delivery")
    retry.add_argument("job", type=int)
    check = retry.add_mutually_exclusive_group()
    check.add_argument("--received", type=int, metavar="PART")
    check.add_argument("--missing", type=int, metavar="PART")
    mark = commands.add_parser("resolve")
    mark.add_argument("job", type=int)
    mark.add_argument("outcome", choices=("applied", "absent"))
    args = parser.parse_args()
    if args.command == "chat" and not args.text.strip():
        parser.error("Нужна непустая реплика. Для продолжения выполните ganesha continue.")
    try:
        from . import snapshots
        from .installation import Installation

        if args.command == "service" and args.action != "install":
            # Аварийный стоп не зависит от исправности настроек, базы и текущей сборки.
            from . import launcher

            home = (args.home or Settings().home).expanduser().resolve()
            print(launcher.command(home, args.action, getattr(args, "key", "")))
            return
        config = Installation.load(args.home)
        home = config.home.resolve()
        if args.command != "status":
            snapshots.reviewed(home)
        if args.command == "backup":
            destination = Settings.absolute(args.destination.absolute()).resolve()
            if args.action == "restore" and args.journal:
                counts = snapshots.restore(
                    home,
                    args.archive.resolve(strict=True),
                    destination,
                    VERSION,
                    journal=args.journal.resolve(strict=True),
                )
            else:
                with snapshots.stopped(home):
                    if args.action == "create":
                        if destination.is_relative_to(home):
                            raise RuntimeError("Выберите отдельное место для копии")
                        counts = snapshots.create(home, destination, VERSION)
                    else:
                        counts = snapshots.restore(
                            home, args.archive.resolve(strict=True), destination, VERSION
                        )
            print("Закрытая копия. Автозапуск выключен. " + json.dumps(counts))
        elif args.command == "status":
            from contextlib import closing

            if args.build:
                print(check_build(home / "releases"))
            if not (home / snapshots.HOLD).exists():
                try:
                    asyncio.run(run(args, config.settings()))
                    return
                except BlockingIOError:
                    pass  # Работающая служба уже применила журнал удалений.
            with closing(snapshots.connect(home)) as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN")
                snapshots.inspect(db, VERSION)
                print(status(db, busy=not (home / snapshots.HOLD).exists()))
                if (home / snapshots.HOLD).exists():
                    print("Восстановленная копия. Исполнение, доставка и таймеры выключены.")
        elif args.command == "service":
            from . import launcher
            from .installation import check_bot, preview

            settings = config.settings()
            settings.prepare(create=False)
            pairing = preview(settings)
            check_bot(pairing, settings)
            if not pairing.owner or not settings.telegram_bot_token:
                raise RuntimeError("Сначала настройте отдельного бота и выполните ganesha pair.")
            print(launcher.command(home, "install"))
        elif args.command == "update":
            from .update import update

            update(home, check=args.check)
        elif args.command == "setup":
            from .setup import setup

            setup(config, args.check)
        elif args.command == "release" and args.action in ("run", "show"):
            from . import releases

            root = config.settings().releases
            if args.action == "run":
                if (home / "manager/gate.pyz").exists():
                    raise RuntimeError("Для запуска используйте ganesha service start")
                releases.launch(root)
            else:
                print(releases.show(root, args.key))
        else:
            asyncio.run(run(args, config.settings()))
    except BlockingIOError:
        parser.exit(1, "База занята действующим процессом Ganesha.\n")
    except ValidationError as error:
        fields = ", ".join(str(item["loc"][0]) for item in error.errors() if item["loc"])
        parser.exit(2, f"Проверьте настройки Ganesha ({fields}).\n")
    except (OSError, sqlite3.Error, RuntimeError) as error:
        parser.exit(1, f"Ошибка Ganesha: {error}\n")
    except (KeyboardInterrupt, EOFError):
        if args.command == "setup":
            parser.exit(
                130,
                "Настройка прервана. Применённые изменения сохранены.\n",
            )
        if args.command == "update":
            parser.exit(
                130, "Прервано. Принятое решение и версию покажет ganesha service status.\n"
            )
        parser.exit(130, "Прервано. Для продолжения локальной работы выполните ganesha continue.\n")
    except Exception as error:  # noqa: BLE001 — сервис может включить токен в текст ошибки
        parser.exit(
            1, f"Ошибка подключения ({type(error).__name__}). Проверьте профиль и модель.\n"
        )


if __name__ == "__main__":
    main()

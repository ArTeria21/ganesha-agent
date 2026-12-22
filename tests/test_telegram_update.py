"""Обновление с телефона. Служба, Git и доставка настоящие, GitHub, systemd и проверки на подменах."""

import asyncio
import fcntl
import re
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx2
import pytest
from aiogram.types import BufferedInputFile, Update
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_delivery import Documents
from test_engine import Script, final
from test_evolution import NEW, OLD, PATH
from test_improvement import LINK, TASK, GitHub, with_skill
from test_improvement import github as github_fixture
from test_skills import call
from test_telegram import ADDRESS, bind, message
from test_update import BOT, SUPPLY, Server, install
from test_update import server as server_fixture

from ganesha import coding, evolution, limits, rehearsal, releases, rollout, update
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.direct import Direct
from ganesha.engine import Engine
from ganesha.releases import Invalid
from ganesha.service import serve

server = server_fixture
github = github_fixture
WORKING = "отвечаю во время проверки"
# Формат Git уже проверен в test_update. Здесь важен полный путь, а не ещё один прогон.
one_format = pytest.mark.parametrize("server", ["sha256"], indirect=True)


@pytest.fixture
def base() -> None:
    """Сборку для совместного сценария ставим из той же main, куда Codex открывает PR."""


class Phone(Documents):
    """Личка владельца. Номера сообщений у обеих сторон общие, как в Telegram."""

    def say(self, text: str, topic: int = 7, **change: Any) -> None:
        self.ident += 1
        event = {"update_id": self.ident, "message": message(self.ident, text, topic, **change)}
        self.input.put_nowait([Update.model_validate(event)])

    async def read(self, words: str, topic: int = 7) -> str:
        while words not in (sent := await self.sent.get()).text:
            pass
        assert sent.message_thread_id == topic
        return sent.text

    async def show(self, key: str) -> str:
        """Повтор отчёта о закрытом решении. Приглашения в нём уже нет."""
        self.say(f"/release show {key}")
        while f"Сборка {key}" not in (text := (await self.sent.get()).text):
            assert "ждёт решения" not in text
        await self.sending.wait()
        self.sending.clear()
        assert "ждёт решения" not in text and "/release approve" not in text
        return text

    async def report(self) -> tuple[str, str]:
        """Карточка и файл. Команды берём так же, как владелец, касанием."""
        card = await self.read("/release approve")
        key = re.findall(r"^/release approve ([a-f0-9]{64})$", card, re.MULTILINE)[0]
        assert f"Сборка {key}\n" in card and f"/release reject {key}" in card
        await self.sending.wait()
        self.sending.clear()
        file = self.documents[-1]
        assert file.message_thread_id == 7 and isinstance(file.document, BufferedInputFile)
        text = file.document.data.decode()
        assert text.startswith("Сборка " + key)
        return key, text


class Checks:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.allowed = asyncio.Event()
        self.allowed.set()
        self.stopped: asyncio.Queue[None] = asyncio.Queue()

    async def __call__(self, folder: Path, venv: Path, seconds: int, *args: str) -> str:
        assert (folder / PATH).is_file()
        self.started.set()
        try:
            await self.allowed.wait()
        except asyncio.CancelledError:
            self.stopped.put_nowait(None)
            raise
        return "2 passed in 0.1s" if "pytest" in args else ""


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Checks:
    if "server" in request.fixturenames:
        request.getfixturevalue("server")
    result = Checks()
    monkeypatch.setattr(rehearsal, "run", result)
    return result


async def talk(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse([TextPart(WORKING)], finish_reason="stop")


@asynccontextmanager
async def online(
    settings: Settings, phone: Phone, model: Script | None = None
) -> AsyncIterator[Database]:
    """Один запуск службы на выбранной сборке."""
    settings._build = releases.current(settings.releases).key
    async with Database(settings.database) as store:
        if not await store.rows("SELECT 1 FROM telegram"):
            await bind(store)
        direct = model.direct if model else Direct("synthetic:probe", FunctionModel(talk))
        engine = Engine(settings, store, direct, (*coding.CODING_TOOLS, *evolution.tools(settings)))
        task = asyncio.create_task(serve(engine, phone.bot, ADDRESS, "synthetic_bot"))
        try:
            async with asyncio.timeout(20):
                yield store
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def until(ready: Callable[[], object]) -> None:
    while not ready():  # noqa: ASYNC110 — запрос службе приходит из другого потока
        await asyncio.sleep(0.01)


def clean(server: Server) -> bool:
    """Не осталось временных папок и занятого места для тяжёлой работы."""
    with limits.heavy():
        return not [p for p in (server.root / "builds").iterdir() if len(p.name) != 64]


@pytest.fixture
def topic() -> dict[str, Any]:
    # В личке номер сообщения о создании темы отличается от номера самой темы.
    return {
        "is_topic_message": True,
        "reply_to_message": message(
            91,
            "",
            7,
            is_topic_message=True,
            forum_topic_created={"name": "Тема", "icon_color": 123},
        ),
    }


@one_format
async def test_update_from_phone(
    settings: Settings, server: Server, checks: Checks, topic: dict[str, Any]
) -> None:
    assert not settings.evolution
    phone, home = Phone(), server.home
    server.remote.commit("Разработчик", {BOT: "retry = 3\n"})
    target = server.remote.commit("Месяц `03`", {PATH: NEW})
    checks.allowed.clear()
    async with online(settings, phone):
        phone.say(
            "/update check", entities=[{"type": "bot_command", "offset": 0, "length": 7}], **topic
        )
        assert "Сверяю" in (await phone.sent.get()).text
        shown = await phone.read("Проверить сборку и получить отчёт · /update")
        assert f"Работает сборка {server.base.key}\nGit {server.base.revision}" in shown
        assert "Обновлений ещё не было" in shown and target in shown and "Разработчик" in shown
        assert not checks.started.is_set()

        phone.say("/update", **topic)
        await phone.read("Остановить · /stop")
        await checks.started.wait()
        # Беседа в той же теме и в соседней не ждёт проверку.
        phone.say("Что нового?")
        await phone.read(WORKING)
        phone.say("А здесь?", topic=8)
        await phone.read(WORKING, topic=8)
        phone.say("/update", topic=8)
        await phone.read("уже проверяется", topic=8)
        phone.say("/stop", topic=8)
        await phone.read("Активной работы в этой теме нет", topic=8)
        later = server.remote.commit("D", {BOT: "retry = 4\n"})
        assert server.untouched()
        checks.allowed.set()
        key, report = await phone.report()
        assert "+retry = 3" in report and "{m:02}" in report and "retry = 4" not in report
        assert releases.load(server.root, key).revision == target and server.untouched()

        # Решение принимается только в исходной теме, отдельной точной командой.
        phone.say(f"/release approve {key}", topic=8)
        await phone.read("Нужна точная команда", topic=8)
        phone.say(f"/release approve {target}")
        await phone.read("Нужна точная команда")
        phone.say(f"/release approve {key}", reply_to_message=message(9, "Вопрос", 7))
        await phone.read("Нужна точная команда")
        assert server.untouched()
        phone.say(f"/release approve {key}", **topic)
        await until(lambda: server.requested)
    assert rollout.read(home).stage == "queued"
    rollout.apply(home, server.units)

    async with online(settings, phone):
        done = await phone.read("Работает новая версия")
        assert key in done and settings._build == key
        phone.say(f"/release approve {key}")
        assert key in await phone.read("Работает новая версия")
        phone.say("/check", **topic)
        assert "Сверяю" in (await phone.sent.get()).text
        shown = await phone.read("Проверить сборку")
        assert f"Работает сборка {key}\nGit {target}" in shown and later in shown
        assert "Последнее обновление\nРаботает новая версия" in shown
    assert server.requested == 1 and server.units.actions == ["stop", "start"]
    assert releases.current(server.root).verify(server.root)[PATH] == NEW.encode()


@one_format
async def test_stop_restart_and_repeat(settings: Settings, server: Server, checks: Checks) -> None:
    phone = Phone()
    server.remote.commit("B", {PATH: NEW})
    checks.allowed.clear()
    async with online(settings, phone):
        for stop in ("/stop", "/new"):
            checks.started.clear()
            phone.say("/update")
            await checks.started.wait()
            phone.say(stop)
            await phone.read("Останавливаю проверку обновления")
            await checks.stopped.get()
        checks.started.clear()
        phone.say("/update")
        await checks.started.wait()
    # Служба остановилась посреди проверки. После запуска сама её не повторяет.
    checks.stopped.get_nowait()
    assert clean(server) and server.untouched()
    checks.started.clear()
    checks.allowed.set()
    async with online(settings, phone) as store:
        await phone.read("прервана перезапуском")
        phone.say("Как дела?")
        await phone.read(WORKING)
        assert not checks.started.is_set() and not phone.documents
        phone.say("/update")
        key, _ = await phone.report()
        phone.say(f"/release reject {key}")
        await phone.read("Выпуск отклонён")
        phone.say(f"/release approve {key}")
        assert "новое обновление · /update" in await phone.read("Выпуск отклонён")
        shown = await phone.show(key)
        assert "Выпуск отклонён" in shown and server.base.key in shown
        assert not await store.rows("SELECT 1 FROM inbox WHERE status='queued'")
    assert not server.requested and releases.current(server.root) == server.base


@one_format
async def test_failed_start_then_new_attempt(
    settings: Settings, server: Server, checks: Checks
) -> None:
    phone, keys = Phone(), []
    target = server.remote.commit("B", {PATH: NEW})
    server.units.errors = iter(["dead"])
    for outcome in ("Прежняя версия ответила после возврата", "Работает новая версия"):
        async with online(settings, phone):
            phone.say("/update")
            key, _ = await phone.report()
            keys.append(key)
            phone.say(f"/release approve {key}")
            await until(lambda: server.requested == len(keys))
        rollout.apply(server.home, server.units)
        async with online(settings, phone):
            assert key in await phone.read(outcome)
            if len(keys) == 1:
                assert releases.current(server.root) == server.base
                phone.say(f"/release approve {key}")
                await phone.read(outcome)
                shown = await phone.show(key)
                assert outcome in shown and "новое обновление · /update" in shown
                assert f"Сейчас работает сборка {server.base.key}" in shown
    assert keys[0] != keys[1] and server.requested == 2
    assert releases.current(server.root).revision == target


@one_format
async def test_stop_during_fetch(
    settings: Settings, server: Server, checks: Checks, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Начатый запрос завершается сам, но следующие шаги отменённой проверки не идут."""
    phone, fetch, github = Phone(), update.fetch, Mock(side_effect=server.github)
    entered, finish = threading.Semaphore(0), threading.Event()

    def slow(root: Path) -> str:
        entered.release()
        assert finish.wait(10)
        return fetch(root)

    monkeypatch.setattr(update, "fetch", slow)
    monkeypatch.setattr(httpx2, "get", github)
    server.remote.commit("B", {PATH: NEW})
    async with online(settings, phone):
        phone.say("/update")
        assert await asyncio.to_thread(entered.acquire, timeout=5)
        phone.say("/stop")
        await phone.read("запрос к GitHub может ещё завершаться")
        phone.say("/update")
        await phone.read("Остановить · /stop")
        phone.say("Как дела?")
        await phone.read(WORKING)
        assert not entered.acquire(blocking=False)
        finish.set()
        await phone.report()
    github.assert_called_once()
    assert clean(server) and server.untouched()


@one_format
@pytest.mark.parametrize("action", ["approve", "reject"])
async def test_decision_after_rejected_markup(
    settings: Settings, server: Server, checks: Checks, action: str
) -> None:
    phone = Phone()
    server.remote.commit("B", {PATH: NEW})
    async with online(settings, phone):
        phone.parse_error, phone.block = True, asyncio.Event()
        phone.say("/update")
        assert (await phone.sent.get()).entities is None
        styled, plain = await phone.sent.get(), await phone.sent.get()
        assert styled.entities and not plain.entities and styled.text == plain.text
        key = re.findall(r"^/release approve (\w{64})$", plain.text, re.MULTILINE)[0]
        await phone.sending.wait()
        phone.say(f"/release {action} {key}")
        phone.block.set()
        await phone.read("Нужна точная команда")
        assert server.untouched()
        phone.sending.clear()

        if action == "reject":  # Решение работает и по первой карточке, и после повтора.
            phone.say(f"/release show {key}")
            await phone.report()
        phone.say(f"/release {action} {key}")
        if action == "reject":
            await phone.read("Выпуск отклонён")
        else:
            await until(lambda: server.requested)
    assert rollout.read(server.home).entries[key]["stage"] == (
        "rejected" if action == "reject" else "queued"
    )


@one_format
async def test_old_reports_name_real_version(
    settings: Settings, server: Server, checks: Checks
) -> None:
    phone, keys = Phone(), []
    for number in (1, 2):
        server.remote.commit(f"Выпуск {number}", {BOT: f"retry = {number}\n"})
        async with online(settings, phone):
            if number == 1:
                phone.say("/update")
                unused, _ = await phone.report()
            phone.say("/update")
            key, _ = await phone.report()
            keys.append(key)
            phone.say(f"/release approve {key}")
            await until(lambda: server.requested == len(keys))
        rollout.apply(server.home, server.units)
        async with online(settings, phone):
            assert "новое обновление" not in await phone.read("Работает новая версия")
    first, second = keys
    async with online(settings, phone):
        phone.say(f"/release approve {first}")
        told = await phone.read("уже была выпущена")
        assert f"Сборка {first}" in told and f"Сейчас работает сборка {second}" in told
        assert told in await phone.show(first)
        for action in ("approve", "reject"):
            phone.say(f"/release {action} {unused}")
            assert f"Сейчас работает сборка {second}" in await phone.read("Отчёт устарел")
        phone.say(f"/release show {unused}")
        assert "/release" not in await phone.read("Отчёт устарел")
    assert server.requested == 2 and releases.current(server.root).key == second
    assert set(rollout.read(server.home).entries) == set(keys)


@one_format
@pytest.mark.parametrize("text", ["/update", "/update check", "/check"])
async def test_quoted_command_starts_nothing(
    settings: Settings, server: Server, checks: Checks, text: str, topic: dict[str, Any]
) -> None:
    phone = Phone()
    server.remote.commit("B", {PATH: NEW})
    async with online(settings, phone) as store:
        quote = {"type": "blockquote", "offset": 0, "length": len(text)}
        phone.say(text, entities=[quote], **topic)
        await phone.read("без цитаты")
        phone.say(text, quote={"text": "Тема", "position": 0}, **topic)
        await phone.read("без цитаты")
        assert not await store.rows("SELECT 1 FROM inbox WHERE route='update'")
    assert not checks.started.is_set() and server.untouched()


@one_format
@pytest.mark.parametrize(
    ("event", "message"),
    [
        ("same", "Обновлений нет"),
        ("docs", "Перезапуск не нужен"),
        ("diff", "diff больше"),
        ("ci", "CI ещё выполняется"),
        ("gate", "Программа переключения"),
        ("offline", "Последняя удачная сверка"),
        ("stop", "аварийная остановка"),
        ("busy", "Уже идёт"),
        ("memory", "отложена, повторите позже"),
        ("tests", "Сломан чат"),
        ("defect", "Ошибка проверки · KeyError"),
    ],
)
async def test_no_offer_without_checked_build(
    settings: Settings,
    server: Server,
    checks: Checks,
    server_limits: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
    message: str,
) -> None:
    phone = Phone()
    other = (server_limits / "ganesha-heavy.lock").open("a")
    if event == "docs":
        # У правки документации CI может ещё идти, для службы это неважно.
        server.answer = 200, {"status": "in_progress"}
        server.remote.commit("Документы", {"docs/note": "новое"})
    elif event != "same":
        change = {"src/ganesha/rollout.py": "pass\n"} if event == "gate" else {PATH: NEW}
        server.remote.commit("B", change)
    if event == "diff":
        monkeypatch.setattr(update, "PATCH", 10)
    elif event == "ci":
        server.answer = 200, {"status": "in_progress"}
    elif event == "offline":
        server.remote.path.rename(server.remote.path.with_name("offline"))
    elif event == "stop":
        (server.home / "manager/STOP").touch()
    elif event == "busy":
        fcntl.flock(other, fcntl.LOCK_EX)
    elif event == "memory":
        (server_limits / "meminfo").write_text("MemAvailable: 1000000 kB\n")
    elif event in ("tests", "defect"):
        error = Invalid("Сломан чат") if event == "tests" else KeyError("неожиданное")
        monkeypatch.setattr(rehearsal, "run", Mock(side_effect=error))
    async with online(settings, phone) as store:
        phone.say("/update")
        await phone.read("Остановить · /stop")
        text = await phone.read(message)
        assert server.base.key in text and "/release approve" not in text
        assert ("Повторить · /update" in text) == (event not in ("same", "docs"))
        phone.say("Как дела?")
        await phone.read(WORKING)
        assert not await store.rows("SELECT 1 FROM outbox WHERE part=1")
    other.close()
    (server_limits / "meminfo").write_text("MemAvailable: 5000000 kB\n")
    assert not checks.started.is_set() and not phone.documents
    assert server.untouched() and clean(server)


@one_format
async def test_long_list_fits_one_card(settings: Settings, server: Server, checks: Checks) -> None:
    phone = Phone()
    for i in range(30):
        server.remote.commit(f"Правка {i} " + "🌿" * 60, {BOT: f"retry = {i + 1}\n"})
    async with online(settings, phone):
        phone.say("/update")
        card = await phone.read("/release approve")
        assert "список сокращён" in card and len(card.encode("utf-16-le")) // 2 <= 4096
        await phone.sending.wait()
    file = phone.documents[0].document
    assert isinstance(file, BufferedInputFile) and "Правка 0 " in file.data.decode()


@pytest.fixture
def shared(settings: Settings, github: GitHub, monkeypatch: pytest.MonkeyPatch) -> Server:
    """GitHub, куда Codex открывает PR, и сервер, установленный из той же main."""
    github.remote.commit("Поставка", SUPPLY)
    github.remote.git("push", "-q", str(github.hub), "main")
    return install(settings, github.remote, monkeypatch)


@with_skill
async def test_improvement_reaches_service(
    settings: Settings, github: GitHub, shared: Server, checks: Checks
) -> None:
    """Просьба в чате, PR от Codex, слияние владельцем и выпуск вместе с правкой разработчика."""
    phone, git = Phone(), github.remote.git
    model = Script(call("improve_ganesha", "go", task=TASK), final())
    async with online(settings, phone, model):
        phone.say("В дате пропал ноль. Исправь это у себя.")
        assert LINK in await phone.read("PR со слов Codex")
        (pull,) = github.pulls()
        phone.say("/update")
        await phone.read("Обновлений нет")

        github.remote.commit("Разработчик", {BOT: "retry = 3\n"})
        git("fetch", "-q", str(github.hub), pull["head"])
        git("merge", "-q", "--squash", "FETCH_HEAD")
        target = github.remote.commit(pull["title"], {})
        git("push", "-q", str(github.hub), "main")
        phone.say("/update")
        key, report = await phone.report()
        assert pull["title"] in report and "Разработчик" in report
        assert "+retry = 3" in report and "{m:02}" in report
        assert shared.untouched() and shared.base.verify(shared.root)[PATH] == OLD.encode()
        phone.say(f"/release approve {key}")
        await until(lambda: shared.requested)
    rollout.apply(shared.home, shared.units)
    async with online(settings, phone):
        await phone.read("Работает новая версия")
    build = releases.current(shared.root)
    assert (build.key, build.revision) == (key, target)
    files = build.verify(shared.root)
    assert files[PATH] == NEW.encode() and files[BOT] == b"retry = 3\n"
    assert "tests/test_label.py" in files and len(github.pulls()) == 1

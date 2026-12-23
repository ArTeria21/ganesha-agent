"""Процесс с настоящими stdin/stdout, ответы модели и транспорт Telegram в памяти."""

import asyncio
import sqlite3
import time
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from test_engine import Script, final
from test_skills import call
from test_telegram import ADDRESS, BOT, Wire, bind, message, packet, update, wait_db

from ganesha import codex_cli, coding, coding_files, coding_worker, isolation, limits
from ganesha.coding_protocol import Dialogue
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.delivery import deliver
from ganesha.engine import Engine
from ganesha.forget import forget
from ganesha.inbox import Input
from ganesha.releases import Invalid
from ganesha.tools import Rejected
from ganesha.work import resolve

CLI = r"""#!/usr/bin/env python3
import json,sys,os,subprocess
from pathlib import Path
assert not set(os.environ).intersection({'SYNTHETIC_TOKEN','OPENAI_API_KEY','GANESHA_HOME','GH_CONFIG_DIR'})
if '--version' in sys.argv:
    print("0.177.4")
    sys.exit(0)
pi = '--mode' in sys.argv
assert os.environ["PI_CODING_AGENT_DIR" if pi else "CODEX_HOME"].endswith("-cli")
assert Path.cwd().name=='work'
def emit(**p):
    print(json.dumps(p),flush=True)
def event(name,**p):
    emit(method=name,params=dict(threadId="thread",**p))
def item(**data):
    event('item/completed',turnId='turn',item=data)
def done(status='completed'):
    item(type='agentMessage',text='TEST-OK')
    event('turn/completed',turn={'id':'turn','status':status})
def write(words):
    with open('log','a') as f:f.write(words+'\n')
for raw in sys.stdin:
    obj=json.loads(raw)
    if pi:
        cmd=obj['type']
        result={}
        if cmd=='get_state':
            result={'sessionId':'thread','isStreaming':False,'pendingMessageCount':0,
                    'sessionFile':os.environ['PI_CODING_AGENT_DIR']+'/runs/test.jsonl',
                    'model':{'provider':'demo','id':'sample'}}
        elif cmd=='prompt':
            write(obj['message'])
            result={'disposition':'started'}
        elif cmd in ('abort','steer'):
            if cmd=='steer':
                write(obj['message'])
                result={'disposition':'queued'}
            emit(type='message_end',message={'role':'assistant','stopReason':'stop',
                'content':[{'type':'text','text':'Pi finished'}]})
            emit(type='agent_end')
            emit(type='agent_settled',aborted=cmd=='abort')
        else:raise ValueError
        emit(type="response",id=obj['id'],command=cmd,success=True,data=result)
        continue
    if 'method' not in obj:
        assert obj['id']==91
        write(json.dumps(obj['result']))
        done()
        continue
    method=obj['method']
    params=obj['params']
    if method=='initialized': continue
    def answer(**data):
        emit(id=obj['id'],result=data)
    if method=='initialize':
        print("warning outside protocol"*8000,file=sys.stderr,flush=True)
        answer()
    elif method=='account/read':
        assert params=={'refreshToken':False}
        answer(account={'type':'chatgpt'})
    elif method in ('thread/start','thread/resume'):
        assert params['sandbox']=='workspace-write' and params['approvalsReviewer']=='user'
        assert "почтой" in params['developerInstructions']
        assert params['approvalPolicy']=='on-request'
        assert params['config']=={'sandbox_workspace_write.network_access':False}
        answer(thread={'id':'thread'},cwd=params['cwd'],approvalPolicy='on-request',
            approvalsReviewer='user',sandbox={'type':'workspaceWrite','networkAccess':False,'writableRoots':[]})
    elif method=='thread/read':
        answer(thread={'id':'thread','cwd':str(Path.cwd())})
    elif method=='thread/turns/list':
        answer(data=[{'id':'turn','status':'completed'}])
    elif method=='turn/start':
        assert 'sandboxPolicy' not in params
        mode=params['input'][0]['text']
        write(mode)
        if mode=='lost':
            sys.exit(2)
        if mode=='child':
            kid=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'])
            Path("child").write_text(str(kid.pid))
        item(type='fileChange',status='completed')
        answer(turn={'id':'turn'})
        if mode=='done':done()
        if mode=='slow':
            done()
            import time
            time.sleep(1.3)
        if mode=='area':
            emit(id=91,method="item/fileChange/requestApproval",params=dict(threadId='thread',turnId='turn',itemId='f1'))
        if mode=='broken':done('inProgress')
        if mode in ('failed','interrupted'):
            done(mode)
            sys.exit(2)
        if mode=='async':
            item(type="agentMessage",id="q",delivery="async",questions=[{"title":"Colour?", "options":["red","blue"]}])
        if mode=='input':
            emit(id=91,method="item/tool/requestUserInput",params=dict(threadId="thread",turnId="turn",
                questions=[{"id":"q", "question":"Colour?","options":[{"label":"red"},{"label":"blue"}]}]))
        if mode in ('permission','spoof','unknown'):
            emit(id=91,method="item/commandExecution/requestApproval" if mode!='unknown' else 'item/permissions/requestApproval',
                params=dict(threadId='thread',turnId='wrong' if mode=='spoof' else 'turn',itemId='i1',
                    kind='command',command='printf -- TEST',cwd=str(Path.cwd()),availableDecisions=['accept','cancel']))
    elif method=='turn/steer':
        assert params['expectedTurnId']=='turn' and params['threadId']=='thread'
        if mode=='late':
            done()
            emit(id=obj['id'],error={'code':-32600,'message':'gone'})
        else:
            write(params['input'][0]['text'])
            answer(turnId='turn')
            if mode=='colors':
                color = Path('color')
                second = color.exists()
                color.write_text(params['input'][0]['text'].split()[-1])
                if second: done()
            else: done()
    elif method=='turn/interrupt':
        if mode=='child':
            kid.terminate()
            kid.wait()
        done('interrupted')
        answer()
    else: raise ValueError(method)
"""


@pytest.fixture
def project(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cli = tmp_path / "cli"
    cli.write_text(CLI)
    cli.chmod(0o700)
    settings.codex_cli = settings.pi_cli = str(cli)
    settings.pi_model = "demo/sample"
    monkeypatch.setenv("SYNTHETIC_TOKEN", "must-not-inherit")
    # Предел нагрузки не касается обычных поручений.
    for name in ("heavy", "limited"):
        monkeypatch.setattr(limits, name, Mock(side_effect=AssertionError))
    folder = settings.workspace / "work"
    folder.mkdir()
    return folder


async def run_model(
    store: Database,
    settings: Settings,
    number: int,
    mode: str,
    agent: str = "Codex",
    *,
    previous: int | None = None,
    topic: int = 7,
) -> int:
    words = ("Продолжи" if previous else "Запусти") + f" {agent} в work для проверки"
    if number == 2:
        await bind(store, update(number, words, topic))
    else:
        await packet(store, update(number, words, topic))
    job = int(
        (await store.rows("SELECT id FROM inbox WHERE external_id=?", (str(number * 10))))[0][0]
    )
    script = Script(
        call(
            "start_coding", "start" + str(job), folder="work", instruction=mode, previous=previous
        ),
        final(),
    )
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(job)
    return job


async def row(store: Database, job: int = 1) -> sqlite3.Row:
    return (await store.rows("SELECT * FROM coding WHERE job=?", job))[0]


async def launch(settings: Settings, store: Database) -> None:
    work = await store.run(coding_worker.claim)
    assert work
    async with asyncio.timeout(7):
        await coding_worker.execute(settings, store, work)


async def send_note(store: Database, kind: str, wire: Wire | None = None) -> dict[str, Any]:
    await wait_db(store, f"SELECT 1 FROM coding_notes WHERE kind='{kind}'")
    wire = wire or Wire()
    for _ in range(8):
        if await store.rows(
            "SELECT 1 FROM outbox o JOIN coding_notes n ON n.job=o.job WHERE n.kind=? AND o.state='sent'",
            kind,
        ):
            break
        assert await deliver(wire.bot, store, ADDRESS, ADDRESS.route(7)) == 0
    note = (
        await store.rows(
            """SELECT message_id,body FROM outbox o JOIN coding_notes n ON n.job=o.job WHERE n.kind=? AND o.state='sent'""",
            kind,
        )
    )[0]
    return message(int(note["message_id"]), note["body"], 7, **{"from": BOT})


async def test_real_process_lifetime_and_resume(
    settings: Settings, store: Database, project: Path
) -> None:
    first = await run_model(store, settings, 2, "done")
    assert (await row(store))["state"] == "queued" and not (project / "log").exists()
    await launch(settings, store)
    result = await row(store)
    assert (result["state"], result["version"], result["exit_code"]) == ("done", "0.177.4", 0)
    assert result["answer"] == "TEST-OK" and "+done" in result["changes"]
    assert "fileChange" in result["events"] and "stderr" in result["events"]
    second = await run_model(store, settings, 3, "done", previous=first)
    await launch(settings, store)
    assert (await row(store, second))["state"] == "done"
    assert (project / "log").read_text() == "done\ndone\n"
    (project / "log").write_text("owner change")
    third = await run_model(store, settings, 4, "done", previous=second)
    await launch(settings, store)
    assert (await row(store, third))["state"] == "failed"
    assert (project / "log").read_text() == "owner change"


@pytest.mark.parametrize(
    ("agent", "mode", "kind", "reply", "expected"),
    [
        ("Codex", "hold", "progress", "BLUE", "BLUE"),
        ("Codex", "async", "async", "BLUE", "BLUE"),
        ("Codex", "input", "question", "BLUE", '"answers": ["BLUE"]'),
        ("Codex", "permission", "permission", "/deny", '"decision": "decline"'),
        ("Codex", "permission", "permission", "/allow", '"decision": "accept"'),
        ("Pi", "hold", "progress", "BLUE", "BLUE"),
    ],
)
async def test_owner_reply(
    settings: Settings,
    store: Database,
    project: Path,
    agent: str,
    mode: str,
    kind: str,
    reply: str,
    expected: str,
) -> None:
    await run_model(store, settings, 2, mode, agent)
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        msg = await send_note(store, kind)
        await packet(
            store,
            update(120, reply, 7, reply_to_message=msg),
            update(120 if kind == "progress" else 121, reply, 7, reply_to_message=msg),
        )
    result = await row(store)
    assert result["state"] == "done"
    assert (project / "log").read_text().count(expected) == 1
    assert not await store.rows("SELECT 1 FROM decisions")


@pytest.mark.parametrize("agent", ["Codex", "Pi"])
async def test_stop_active_turn(
    settings: Settings, store: Database, project: Path, agent: str
) -> None:
    await run_model(store, settings, 2, "child", agent)
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        await send_note(store, "progress")
        await packet(store, update(120, "/stop", 7))
    assert (await row(store))["state"] == "cancelled"
    assert not codex_cli.alive((await row(store))["pid"])
    if agent == "Codex":
        import os

        with pytest.raises(ProcessLookupError):
            os.kill(int((project / "child").read_text()), 0)


async def test_reply_binding(settings: Settings, store: Database, project: Path) -> None:
    await run_model(store, settings, 2, "permission")
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        msg = await send_note(store, "permission")
        await packet(
            store,
            update(120, "/allow", 9, reply_to_message=msg),
            update(121, "ок", 7, reply_to_message=msg),
            update(
                122,
                "/allow",
                7,
                reply_to_message=msg,
                entities=[{"type": "code", "offset": 0, "length": 6}],
            ),
            update(123, "другой вопрос", 7),
        )
        assert not await store.rows("SELECT 1 FROM coding_notes WHERE reply IS NOT NULL")
        assert (await row(store))["state"] == "running"
        await packet(store, update(125, "/new", 7), update(126, "/allow", 7, reply_to_message=msg))
    assert (project / "log").read_text() == "permission\n"
    assert (await row(store))["state"] == "cancelled"
    assert not await store.rows("SELECT 1 FROM coding_notes WHERE kind='result'")


async def test_steer_after_final(settings: Settings, store: Database, project: Path) -> None:
    await run_model(store, settings, 2, "late")
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        msg = await send_note(store, "progress")
        await packet(store, update(121, "BLUE", 7, reply_to_message=msg))
    assert "не принял" in (await row(store))["events"]
    assert (project / "log").read_text() == "late\n"


@pytest.mark.parametrize("mode", ["lost", "broken", "spoof", "unknown"])
async def test_no_retry_after_disconnect(
    settings: Settings, store: Database, project: Path, mode: str
) -> None:
    await run_model(store, settings, 2, mode)
    await launch(settings, store)
    result = await row(store)
    assert result["state"] == "check" and f"+{mode}" in result["changes"]
    await coding_worker.reconcile(settings, store)
    await run_model(store, settings, 3, "done", topic=9)
    assert len(await store.rows("SELECT 1 FROM coding")) == 1
    assert (project / "log").read_text() == mode + "\n"
    await store.run(lambda c: resolve(c, 1, "applied"))
    assert (await row(store))["state"] == "resolved"


async def test_recover_working_directory(settings: Settings, project: Path) -> None:
    async with Database(settings.database, create=True) as db:
        await run_model(db, settings, 2, "hold")
        work = asyncio.create_task(launch(settings, db))
        await send_note(db, "progress")
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
    async with Database(settings.database) as db:
        await coding_worker.reconcile(settings, db)
        result = await row(db)
        assert result["state"] == "check" and "completed" in result["answer"]
        assert "+hold" in result["changes"]
        assert not await db.run(coding_worker.claim)
        assert (project / "log").read_text() == "hold\n"


def test_release_and_snapshot(settings: Settings, project: Path) -> None:
    for folder in (settings.home, settings.home.parent, Path(coding.__file__).resolve().parents[2]):
        with pytest.raises(Rejected):
            coding_files.project(settings, str(folder))
    for name in (".env", ".env.local", "auth.json", "link"):
        target = project / name
        if name == "link":
            target.symlink_to(project / ".env")
        else:
            target.write_text("synthetic-secret")
    assert coding_files.snapshot(project) == {}


@pytest.mark.parametrize(
    "line", ["Не запускай Codex", "Покажи инструкцию Codex", "Запусти Codex. Нет, не надо."]
)
def test_not_an_order(line: str) -> None:
    assert not coding.order(Input(text=line, external_id="1", route="a", actor="owner"))


async def test_forget_coding(settings: Settings, project: Path, store: Database) -> None:
    await run_model(store, settings, 2, "done")
    await launch(settings, store)
    preview = await store.run(lambda c: forget(c, settings.database, "event:1", None))
    await store.run(lambda c: forget(c, settings.database, "event:1", preview.split()[-1]))
    assert not await store.rows("SELECT 1 FROM coding")
    assert not await store.rows("SELECT 1 FROM outbox WHERE body LIKE '%TEST-OK%'")


async def test_device_login_in_private_cli_profile(settings: Settings, tmp_path: Path) -> None:
    from ganesha.setup import connect

    fixture = tmp_path / "login-script"
    fixture.write_text("""#!/usr/bin/env python3
import os,json,sys
from pathlib import Path
assert os.environ['CODEX_HOME'].endswith('/codex-cli')
assert 'OPENAI_API_KEY' not in os.environ
if sys.argv[1]=='login':
    assert '--device-auth' in sys.argv and 'cli_auth_credentials_store="file"' in sys.argv
    Path('called').touch()
else:
    assert sys.argv[1]=='app-server' and Path('called').exists()
    for line in sys.stdin:
        p=json.loads(line)
        if p['method']=='initialized':continue
        print(json.dumps({'id':p['id'],'result':{'account':{'type':'chatgpt'}} if p['method']=='account/read' else {}}),flush=True)
""")
    fixture.chmod(0o700)
    settings.codex_cli = str(fixture)
    async with Database(settings.database, create=True):
        pass
    assert "подтвердил вход" in await connect(4, settings, confirmed="test")
    assert not (settings.home / "codex.json").exists()


async def test_cli_orders_independent_topics(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "done")
    await packet(store, update(3, "Что с поручением 1?", 9))
    question = Script(call("coding_status", "read", run=1), final())
    await Engine(settings, store, question.direct, coding.CODING_TOOLS).run(2)
    assert (await store.rows("SELECT state FROM calls ORDER BY turn DESC LIMIT 1"))[0][
        0
    ] == "rejected"
    await packet(store, update(4, "/stop 1", 9))
    assert not (await row(store))["stop"]
    await packet(store, update(5, "/stop 1", 7))
    assert (await row(store))["stop"]


@pytest.mark.parametrize("external", [True, False])
async def test_external_sandbox_only_for_isolated_process(external: bool) -> None:
    login = Mock() if external else None
    client = Mock(pi=False, login=login, call=AsyncMock(return_value={"turn": {"id": "t"}}))
    # Одной пометки самосовершенствования в базе недостаточно, решает способ запуска процесса.
    order = cast(sqlite3.Row, {"instruction": "x", "experiment": "{}"})
    await Dialogue(client, order).start()
    policy = {"type": "externalSandbox", "networkAccess": "enabled"} if external else None
    assert client.call.call_args.args[1].get("sandboxPolicy") == policy


async def test_improvement_requires_lab(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    (settings.home / "evolution-cli").mkdir()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=AssertionError))
    with pytest.raises(Rejected, match="папка самосовершенствования"):
        async with codex_cli.channel(settings, "evolution", [], None):
            pytest.fail("Запуск вне изоляции")


def test_unchanged_evolution_login_is_not_rewritten(tmp_path: Path) -> None:
    saved = tmp_path / "saved/auth.json"
    saved.parent.mkdir(mode=0o700)
    saved.write_text("old")
    saved.chmod(0o600)
    login = codex_cli.EvolutionLogin.issue(saved, tmp_path / "copy/auth.json")
    before = saved.stat()
    login.save()
    after = saved.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    saved.write_text("owner")
    with pytest.raises(Rejected):
        login.save()
    assert saved.read_text() == "owner"


@pytest.mark.parametrize("kind", ["file", "link", "plain", "folder", "missing", "versioned"])
def test_improvement_mounts_only_codex_helper(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setattr(isolation, "foundation", lambda *, network: ["bwrap"])
    apps = tmp_path / ("v1/bin" if kind == "versioned" else "apps")
    helper = apps / "codex-code-mode-host"
    links = tmp_path / "links"
    lab = settings.home / "lab/run"
    for folder in (apps, links, lab, settings.workspace / "work"):
        folder.mkdir(parents=True)
    for name in ("codex", "personal"):
        (apps / name).write_text("test")
        (apps / name).chmod(0o700)
    (links / "codex").symlink_to(apps / "codex")
    monkeypatch.setenv("PATH", str(links))
    if kind == "link":
        helper.symlink_to(apps / "personal")
        with pytest.raises(Invalid):
            isolation.improvement(settings.home, lab, "codex")
        return
    if kind == "folder":
        helper.mkdir()
    elif kind != "missing":
        helper.write_text("test")
        helper.chmod(0o600 if kind == "plain" else 0o700)

    args = isolation.improvement(settings.home, lab, "codex")
    seen = [args[i + 1] for i, name in enumerate(args) if name in ("--ro-bind", "--bind")]
    if kind == "versioned":
        assert str(apps.parent) in seen and str(helper) not in seen
    else:
        assert seen.count(str(helper)) == (kind == "file")
        assert str(apps / "codex") in seen and str(apps) not in seen
    assert str(apps / "personal") not in seen and "evolution-cli/codex" not in str(args)
    ordinary = isolation.workspace(
        settings.home, settings.workspace / "work", runner="codex", executable="codex"
    )
    assert str(helper) not in ordinary


async def test_model_control(settings: Settings, store: Database, project: Path) -> None:
    await run_model(store, settings, 2, "hold")
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        await send_note(store, "progress")
        await packet(store, update(110, "Как дела?", 7))
        ask = Script(call("coding_control", "unsafe", run=1, action="steer"), final())
        job = (await store.rows("SELECT id FROM inbox WHERE external_id='1100'"))[0][0]
        await Engine(settings, store, ask.direct, coding.CODING_TOOLS).run(job)
        assert not await store.rows("SELECT 1 FROM coding_notes WHERE kind='steer'")
        await packet(store, update(111, "Передай Codex BLUE", 7))
        tell = Script(call("coding_control", "yes", run=1, action="steer"), final())
        job = (await store.rows("SELECT id FROM inbox WHERE external_id='1110'"))[0][0]
        await Engine(settings, store, tell.direct, coding.CODING_TOOLS).run(job)
    assert (project / "log").read_text() == "hold\nПередай Codex BLUE\n"


@pytest.mark.parametrize("reason", ["withdraw", "pending", "expired"])
async def test_permission_rechecked_before_use(
    settings: Settings, store: Database, project: Path, reason: str
) -> None:
    await run_model(store, settings, 2, "permission")
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        msg = await send_note(store, "permission")
        grant = update(120, "/allow", 7, reply_to_message=msg)
        if reason == "withdraw":
            await packet(store, grant, update(121, "/deny", 7, reply_to_message=msg))
        elif reason == "pending":
            await packet(store, update(119, "Стой, измени задачу", 7), grant)
        else:
            await store.execute(
                "UPDATE outbox SET delivered=? WHERE kind='coding'", time.time() - 901
            )
            await packet(store, grant)
    assert (await row(store))["state"] == "done"
    assert (project / "log").read_text() == 'permission\n{"decision": "decline"}\n'


async def test_progress_lasts_until_completion(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "hold")
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        msg = await send_note(store, "progress")
        await store.execute("UPDATE outbox SET delivered=unixepoch()-901 WHERE kind='coding'")
        await packet(store, update(120, "BLUE", 7, reply_to_message=msg))
    assert (project / "log").read_text() == "hold\nBLUE\n"


async def test_continue_from_reply_to_result(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "done")
    await launch(settings, store)
    msg = await send_note(store, "result")
    await packet(
        store,
        update(
            120, "Продолжи с Codex поручение 1, проверь ещё пустой список", 7, reply_to_message=msg
        ),
    )
    job = (await store.rows("SELECT id FROM inbox WHERE external_id='1200' AND actor='owner'"))[0][
        0
    ]
    script = Script(
        call("start_coding", "again", folder="work", instruction="empty", previous=1), final()
    )
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(job)
    assert (await row(store, job))["previous"] == 1
    assert "Поручение №1" in str(script.requests[0]) and "TEST-OK" in str(script.requests[0])


@pytest.mark.parametrize(
    ("words", "folder", "allowed"),
    [
        ("Запусти Codex в work", ".", False),
        ("Дай пример запуска Codex в work", "work", False),
        ("Запусти Codex в workspace", ".", True),
        ("Запусти Codex в work, README менять не надо", "work", True),
        ("Запусти Codex в work, должна работать отмена заказа", "work", True),
    ],
)
async def test_direct_project(
    settings: Settings, store: Database, project: Path, words: str, folder: str, allowed: bool
) -> None:
    await bind(store, update(2, words, 7))
    script = Script(call("start_coding", "new", folder=folder, instruction="hold"), final())
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(1)
    assert bool(await store.rows("SELECT 1 FROM coding")) == allowed


@pytest.mark.parametrize(
    ("words", "allowed"),
    [("И проверь тесты", True), ("Нет, не запускай", False), ("Отмена", False)],
)
async def test_interrupted_order(
    settings: Settings, store: Database, project: Path, words: str, allowed: bool
) -> None:
    await bind(store, update(2, "Запусти Codex в work, поправь сортировку", 7), update(3, words, 7))
    script = Script(call("start_coding", "new", folder="work", instruction="hold"), final())
    engine = Engine(settings, store, script.direct, coding.CODING_TOOLS)
    await engine.run(1)
    await engine.run(2)
    assert bool(await store.rows("SELECT 1 FROM coding")) == allowed


async def test_unrelated_message_cannot_control_coder(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running'")
    for n, words in enumerate(("Исправь письмо для врача", "Как дела?"), 3):
        await packet(store, update(n, words, 7))
        script = Script(
            call("coding_control", str(n), run=1, action="stop" if n == 4 else "steer"), final()
        )
        await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(n - 1)
    assert not (await row(store))["stop"]
    assert not await store.rows("SELECT 1 FROM coding_notes")


async def test_distinct_corrections_in_superseded_job(
    settings: Settings, store: Database, project: Path
) -> None:
    from pydantic_ai.messages import ModelMessage, ModelResponse
    from pydantic_ai.models.function import AgentInfo

    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running'")

    class Interrupt(Script):
        async def ask(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if self.requests:
                await packet(store, update(6, "Передай Codex: не BLUE, а RED", 7))
            return await super().ask(messages, info)

    await packet(store, update(5, "Передай Codex: цвет BLUE", 7))
    for job, model in ((2, Interrupt), (3, Script)):
        script = model(call("coding_control", str(job), run=1, action="steer"), final())
        await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(job)
    rows = await store.rows("SELECT packet FROM coding_notes WHERE kind='steer' ORDER BY job")
    assert len(rows) == 2 and "BLUE" in rows[0][0] and "RED" in rows[1][0]


def test_auth_files_not_in_diff(project: Path) -> None:
    import zlib

    for name in (".npmrc", ".pypirc", ".netrc", "private.key", "client.pem", ".git-credentials"):
        (project / name).write_text("PRIVATE-TOKEN\n")
    before, _ = coding_files.baseline(project)
    for path in project.iterdir():
        path.write_text("PRIVATE-TOKEN\nsetting=true\n")
    _, changes = coding_files.compare(project, before)
    assert b"PRIVATE-TOKEN" not in zlib.decompress(before)
    assert "PRIVATE-TOKEN" not in changes


async def test_lost_after_turn_receipt(settings: Settings, store: Database, project: Path) -> None:
    await run_model(store, settings, 2, "broken")
    await launch(settings, store)
    run = await row(store)
    assert run["state"] == "check" and "completed" in run["answer"]
    assert (project / "log").read_text() == "broken\n"


async def test_forget_cli_correction_and_rejected_reply(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "hold")
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        msg = await send_note(store, "progress")
        await packet(store, update(120, "Передай Codex BLUE", 7))
        script = Script(call("coding_control", "new", run=1, action="steer"), final())
        job = (await store.rows("SELECT id FROM inbox WHERE external_id='1200'"))[0][0]
        await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(job)
    await packet(store, update(121, "STALE-BLUE", 7, reply_to_message=msg))
    address = f"event:{job}"
    preview = await store.run(lambda c: forget(c, settings.database, address, None))
    await store.run(lambda c: forget(c, settings.database, address, preview.split()[-1]))
    assert not await store.rows("SELECT 1 FROM coding")
    assert not await store.rows("SELECT 1 FROM inbox WHERE payload LIKE '%BLUE%'")


async def test_time_limit_asks_to_stop(settings: Settings, store: Database, project: Path) -> None:
    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET seconds=1")
    await launch(settings, store)
    result = await row(store)
    assert result["state"] == "cancelled" and "лимит" in result["answer"]


async def test_profile_not_shared_with_catalog(
    settings: Settings, store: Database, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha import catalog

    started = asyncio.Event()

    async def lookup(s: Settings) -> list[catalog.Entry]:
        started.set()
        return [catalog.Entry(model="test")]

    monkeypatch.setattr(catalog, "codex_models", lookup)
    await run_model(store, settings, 2, "hold")
    worker = asyncio.create_task(coding_worker.supervise(settings, store))
    try:
        msg = await send_note(store, "progress")
        task = asyncio.create_task(catalog.refresh(store, settings, "openai-codex"))
        await asyncio.sleep(0.05)
        overlapped = started.is_set()
        await packet(store, update(120, "BLUE", 7, reply_to_message=msg))
        await asyncio.wait_for(task, 5)
        assert not overlapped and started.is_set()
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def test_check_live_group_blocks_other_project(
    settings: Settings, store: Database, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running',pid=9999999,identity='previous'")
    await run_model(store, settings, 3, "done")
    original = os.killpg
    alive = True

    def probe(pid: int, sig: int) -> None:
        if pid != 9999999:
            original(pid, sig)
        elif not alive:
            raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", probe)
    worker = asyncio.create_task(coding_worker.supervise(settings, store))
    try:
        await wait_db(store, "SELECT 1 FROM coding WHERE state='check'")
        await asyncio.sleep(0.08)
        assert await store.rows("SELECT 1 FROM coding WHERE state='queued'")
        assert not (project / "log").exists()
        alive = False
        await wait_db(store, "SELECT 1 FROM coding WHERE state='done'")
        assert (project / "log").read_text() == "done\n"
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def test_pi_another_answer_same_session(
    settings: Settings, store: Database, project: Path
) -> None:
    from ganesha.codex_cli import AppServer

    await run_model(store, settings, 2, "one", "Pi")
    await store.execute(
        "UPDATE coding SET thread='thread',turn='old',state='done',session_file='test'"
    )

    class History(AppServer):
        def __init__(self) -> None:
            self.pi = True

        async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
            return {
                "messages": [
                    {"role": "user", "content": "two"},
                    {"role": "assistant", "content": [], "stopReason": "stop"},
                ]
            }

    prior = await row(store)
    session = Dialogue(History(), prior)
    session.thread = "thread"
    session.file = "test"
    with pytest.raises(Rejected):
        await session.history(prior)


@pytest.mark.parametrize("mode", ["slow", "area"])
async def test_normal_shutdown(
    settings: Settings, store: Database, project: Path, mode: str
) -> None:
    await run_model(store, settings, 2, mode)
    await launch(settings, store)
    result = await row(store)
    assert (result["state"], result["exit_code"]) == ("done", 0)
    if mode == "area":
        assert '"decision": "decline"' in (project / "log").read_text()


@pytest.mark.parametrize("exit_mode", ["failed", "interrupted"])
async def test_bad_exit_after_start(
    settings: Settings, store: Database, project: Path, exit_mode: str
) -> None:
    await run_model(store, settings, 2, exit_mode)
    await launch(settings, store)
    r = await row(store)
    assert (r["state"], r["exit_code"]) == ("check", 2)


@pytest.mark.parametrize("by_reply", [True, False])
async def test_continue_selected_run_only(
    settings: Settings, store: Database, project: Path, by_reply: bool
) -> None:
    await run_model(store, settings, 2, "done")
    await launch(settings, store)
    first = await send_note(store, "result")
    second = await run_model(store, settings, 3, "done")
    await launch(settings, store)
    assert (await row(store, second))["state"] == "done"
    words = "Продолжи с Codex поручение " + str(second)
    await packet(store, update(120, words, 7, **({"reply_to_message": first} if by_reply else {})))
    job = (await store.rows("SELECT id FROM inbox WHERE external_id='1200'"))[0][0]
    script = Script(
        call(
            "start_coding",
            "again",
            folder="work",
            instruction="empty",
            previous=second if by_reply else 1,
        ),
        final(),
    )
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(job)
    assert not await store.rows("SELECT 1 FROM coding WHERE previous IS NOT NULL")


async def test_superseded_before_correction_queued(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running'")
    await packet(
        store, update(5, "Передай Codex: не меняй API", 7), update(6, "Передай Codex: цвет RED", 7)
    )
    script = Script(call("coding_control", "s", run=1, action="steer"), final())
    engine = Engine(settings, store, script.direct, coding.CODING_TOOLS)
    await engine.run(2)
    await engine.run(3)
    notes = await store.rows("SELECT packet FROM coding_notes WHERE kind='steer' ORDER BY job")
    assert len(notes) == 2 and "API" in notes[0][0] and "RED" in notes[1][0]


async def test_permission_opened_while_model_considers_correction(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running',thread='thread',turn='turn'")
    await packet(store, update(3, "Передай Codex: старую команду не выполняй", 7))
    await store.run(
        lambda c: coding.notice(
            c, 1, "permission", "Разрешить?", {"thread": "thread", "turn": "turn", "id": 11}
        )
    )
    msg = await send_note(store, "permission")
    script = Script(call("coding_control", "steer", run=1, action="steer"), final())
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(2)
    await packet(store, update(120, "/allow", 7, reply_to_message=msg))
    first = await store.run(lambda c: coding_worker.control(c, 1))
    second = await store.run(lambda c: coding_worker.control(c, 1))
    assert {v[0] for v in (first, second) if isinstance(v, tuple)} == {"steer", "decline"}


async def test_late_write_after_service_restart(
    settings: Settings, store: Database, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ganesha import codex_cli

    await run_model(store, settings, 2, "hold")
    before, _ = coding_files.baseline(project)
    await store.execute(
        "UPDATE coding SET state='running',thread='thread',turn='turn',pid=9999999,baseline=?",
        before,
    )
    monkeypatch.setattr(coding_worker, "alive", lambda pid: True)
    await coding_worker.reconcile(settings, store)
    r = await row(store)
    assert r["state"] == "check" and r["baseline"] == before and r["changes"] is None
    (project / "log").write_text("LATE-WRITE\n")
    monkeypatch.setattr(coding_worker, "alive", codex_cli.alive)
    await coding_worker.reconcile(settings, store)
    result = await row(store)
    assert (
        "completed" in result["answer"]
        and "+LATE-WRITE" in result["changes"]
        and result["baseline"] is None
    )


async def test_restriction_in_order_and_correction(
    settings: Settings, store: Database, project: Path
) -> None:
    assert (
        coding.order(
            Input(
                text="Запусти Codex в work. Миграции не запускай",
                route="a",
                actor="owner",
                external_id="1",
            )
        )
        == "codex"
    )
    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running'")
    await packet(store, update(3, "Передай Codex: не запускай миграции", 7))
    script = Script(call("coding_control", "steer", run=1, action="steer"), final())
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(2)
    assert await store.rows("SELECT 1 FROM coding_notes WHERE kind='steer'")


@pytest.mark.parametrize("cancel", ["Нет, не надо", "Отмена", "Передумал, старые файлы не удаляй"])
async def test_cancel_superseded_correction(
    settings: Settings, store: Database, project: Path, cancel: str
) -> None:
    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running'")
    await packet(
        store,
        update(5, "Передай Codex: удали старые файлы", 7),
        update(6, cancel, 7),
        update(7, "Передай Codex: поправь README", 7),
    )
    script = Script(call("coding_control", "s", run=1, action="steer"), final())
    engine = Engine(settings, store, script.direct, coding.CODING_TOOLS)
    for n in (2, 3, 4):
        await engine.run(n)
    notes = await store.rows("SELECT packet FROM coding_notes WHERE kind='steer' ORDER BY job")
    assert len(notes) == 1 and "README" in notes[0][0]


async def test_continue_button_is_not_resume(
    settings: Settings, store: Database, project: Path
) -> None:
    await bind(store, update(2, "Есть проблема с кнопкой", 7))
    script = Script(final("Поправим её."))
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(1)
    wire = Wire()
    await deliver(wire.bot, store, ADDRESS, ADDRESS.route(7))
    posted = (await store.rows("SELECT message_id,body FROM outbox WHERE job=1 AND state='sent'"))[
        0
    ]
    msg = message(int(posted["message_id"]), posted["body"], 7, **{"from": BOT})
    await packet(
        store,
        update(120, "Запусти Codex в work, почини кнопку «Продолжить»", 7, reply_to_message=msg),
    )
    script = Script(call("start_coding", "f", folder="work", instruction="button"), final())
    await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(2)
    assert (await row(store, 2))["state"] == "queued"


async def test_mixed_correction_order(
    settings: Settings, store: Database, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai.messages import ModelMessage, ModelResponse
    from pydantic_ai.models.function import AgentInfo

    seen = asyncio.Event()
    loop = asyncio.get_running_loop()
    control = coding_worker.control

    def observe(db: sqlite3.Connection, job: int) -> coding_worker.Command:
        cmd = control(db, job)
        if db.execute("SELECT 1 FROM coding_notes WHERE kind='steer'").fetchone():
            loop.call_soon_threadsafe(seen.set)
        return cmd

    monkeypatch.setattr(coding_worker, "control", observe)
    await run_model(store, settings, 2, "colors")
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        msg = await send_note(store, "progress")
        await packet(store, update(110, "Передай Codex: цвет BLUE", 7))
        job = (await store.rows("SELECT id FROM inbox WHERE external_id='1100'"))[0][0]

        class Interrupt(Script):
            async def ask(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                if not self.requests:
                    await packet(store, update(111, "Нет, лучше RED", 7, reply_to_message=msg))
                    await asyncio.wait_for(seen.wait(), 3)
                return await super().ask(messages, info)

        script = Interrupt(call("coding_control", "s", run=1, action="steer"), final())
        await Engine(settings, store, script.direct, coding.CODING_TOOLS).run(job)
    assert (project / "color").read_text() == "RED"
    assert (project / "log").read_text().splitlines() == [
        "colors",
        "Передай Codex: цвет BLUE",
        "Нет, лучше RED",
    ]
    assert "+RED" in (await row(store))["changes"]


async def test_reply_waits_for_correction_but_not_for_other_conversation(
    settings: Settings, store: Database, project: Path
) -> None:
    await run_model(store, settings, 2, "hold")
    await store.execute("UPDATE coding SET state='running',thread='thread',turn='turn'")
    await store.run(lambda c: coding.notice(c, 1, "progress", "Начали"))
    wire = Wire()
    msg = await send_note(store, "progress", wire)
    await packet(
        store,
        update(119, "Почему в небе облака?", 7),
        update(120, "Сделай RED", 7, reply_to_message=msg),
    )
    cmd = await store.run(lambda c: coding_worker.control(c, 1))
    assert isinstance(cmd, tuple) and cmd[0] == "steer" and cmd[2] == "Сделай RED"
    await store.run(
        lambda c: coding.notice(
            c, 1, "permission", "Разрешить?", {"thread": "thread", "turn": "turn", "id": 11}
        )
    )
    permission = await send_note(store, "permission", wire)
    await packet(
        store,
        update(121, "Передай Codex: сделай BLUE", 7),
        update(122, "Нет, лучше RED", 7, reply_to_message=msg),
        update(123, "/deny", 7, reply_to_message=permission),
    )
    cmd = await store.run(lambda c: coding_worker.control(c, 1))
    assert isinstance(cmd, tuple) and cmd[0] == "decline"
    assert await store.run(lambda c: coding_worker.control(c, 1)) is None
    await store.execute("UPDATE coding SET stop=1")
    assert await store.run(lambda c: coding_worker.control(c, 1)) == ("stop", {}, "")

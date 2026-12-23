"""Улучшение от поручения до PR. Git и навык настоящие, Codex, gh и bubblewrap на подменах."""

import asyncio
import contextvars
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_coding import launch, row, send_note
from test_engine import Script, final
from test_evolution import NEW, OLD, PATH
from test_evolution import base as base_fixture
from test_skills import call
from test_telegram import bind, packet, update, wait_db
from test_update import BOT, TEST, Remote

from ganesha import coding, coding_worker, evolution, limits, releases
from ganesha.config import Settings
from ganesha.db import Database
from ganesha.engine import Engine
from ganesha.releases import Build, Invalid

base = base_fixture
ROOT = Path(releases.__file__).parents[2]
RULES = "AGENTS.md", ".agents/skills/ganesha-pr/SKILL.md"
# В сборку для сервера входят только исходники и тесты. Навык проверяет CI.
with_skill = pytest.mark.skipif(not (ROOT / RULES[1]).exists(), reason="Нужен репозиторий")
MARK = "ПРИВАТНАЯ-МЕТКА"
TASK = "label(3) печатает «3». Нужен месяц с ведущим нулём, «03»."
LINK = "https://github.com/ArTeria21/ganesha-agent/pull/7"

# Применяет переданные права к окружению и записывает, что увидел бы процесс.
BWRAP = """
import json,os,sys
from pathlib import Path
args,view,env=sys.argv[1:],{'rw':[],'ro':[]},dict(os.environ)
while (name:=args.pop(0))!='--':
    if name in ('--bind','--ro-bind','--ro-bind-try'):
        args.pop(0)
        view['rw' if name=='--bind' else 'ro'].append(args.pop(0))
    elif name=='--setenv':
        key=args.pop(0)
        env[key]=args.pop(0)
    elif name=='--symlink':
        del args[:2]
    elif name in ('--proc','--dev','--tmpfs','--dir','--cap-drop','--chdir'):
        folder=args.pop(0)
view['env']=env
Path(__file__).with_name('view.json').write_text(json.dumps(view))
os.chdir(folder)
os.execvpe(args[0],args,env)
"""

GH = """
import json,os,sys
from pathlib import Path
args,here=sys.argv[1:],Path(__file__).parent
assert 'SYNTHETIC-TOKEN' in Path(os.environ['GH_CONFIG_DIR'],'hosts.yml').read_text()
with (here/'gh.log').open('a') as f: f.write(' '.join(args)+'\\n')
if args[:2]==['auth','setup-git']: sys.exit()
def flag(name): return args[args.index(name)+1]
store=here/'pulls.json'
pulls=json.loads(store.read_text())
assert flag('--repo')=='ArTeria21/ganesha-agent'
if args[:2]==['pr','list']:
    assert flag('--state')=='all'
    print(json.dumps([p for p in pulls if p['head']==flag('--head')]))
elif args[:2]==['pr','create']:
    assert flag('--base')=='main' and not {'--draft','-d'}.intersection(args)
    assert not [p for p in pulls if p['head']==flag('--head')]
    pulls.append(dict(state='OPEN',url='@LINK@',head=flag('--head'),title=flag('--title'),
        body=Path(flag('--body-file')).read_text()))
    store.write_text(json.dumps(pulls))
    print(pulls[-1]['url'])
else:
    assert args[:3]==['pr','checks',pulls[0]['head']]
""".replace("@LINK@", LINK)

# Исполнитель следует только поручению и командам навыка из клона.
CODEX = (
    """
import json,os,re,subprocess,sys
from pathlib import Path
# До изоляции и из обычного профиля Codex не запускается даже ради версии.
assert '--version' not in sys.argv
profile=Path(os.environ['CODEX_HOME'])
assert profile==Path.cwd()/'home'/'.codex'
auth=profile/'auth.json'
mode=Path(__file__).with_name('mode').read_text()
os.dup2(os.open(Path(__file__).with_name('trace'),os.O_WRONLY|os.O_CREAT|os.O_APPEND),2)
def emit(**p): print(json.dumps(p),flush=True)
def sh(block,**env):
    return subprocess.run(['bash','-euc',block],cwd='project',env=os.environ|env,check=True,
        stdout=-1,text=True).stdout
def passes():
    code='import sys;sys.dont_write_bytecode=True;exec(open("tests/test_label.py").read());test_label()'
    env=os.environ|{'PYTHONPATH':'src'}
    return not subprocess.run([sys.executable,'-c',code],cwd='project',env=env,stderr=-3).returncode
def work(words):
    assert os.listdir()==['home'] and os.environ['HOME']==os.path.abspath('home')
    remote=re.search(r'Клонируй (\\S+) в новую папку project',words)[1]
    branch=re.search(r'BRANCH=(ganesha/[0-9a-f]{12})\\.',words)[1]
    subprocess.run(['git','clone','-q',remote,'project'],check=True)
    assert 'ganesha-pr' in Path('project/AGENTS.md').read_text()
    skill=Path('project/.agents/skills/ganesha-pr/SKILL.md').read_text()
    check,merge,push,create,ci=re.findall(r'```sh\\n(.*?)```',skill,re.S)
    seen=sh(check,BRANCH=branch)
    pulls=json.loads(seen.splitlines()[-1])
    if pulls and pulls[0]['state']!='OPEN':
        return 'PR закрыт, правок нет. '+pulls[0]['url']
    if 'refs/heads/'+branch in seen:
        sh('git switch -q "$BRANCH"',BRANCH=branch)
    else:
        sh('git switch -q -c "$BRANCH" origin/main',BRANCH=branch)
        Path('project/tests/test_label.py').write_text(
            'from ganesha.label import label\\n\\n\\ndef test_label() -> None:\\n    assert label(3) == "03"\\n')
        assert not passes()
        Path('project/@PATH@').write_text(@NEW@)
        sh('git add -A; git commit -qm "Печатать месяц с ведущим нулём"')
    sh(merge)
    assert passes()
    sh(push,BRANCH=branch)
    if mode=='lost': os._exit(2)
    if mode=='memory': os.kill(os.getpid(),9)
    Path('home/body').write_text('label(3) возвращал 3, теперь 03. Тест tests/test_label.py.')
    if not pulls: sh(create,BRANCH=branch,TITLE='Месяц с ведущим нулём',BODY=os.path.abspath('home/body'))
    sh(ci,BRANCH=branch)
    return '@LINK@\\nДо 3, после 03. CI прошёл.'
for raw in sys.stdin:
    obj=json.loads(raw)
    with Path(__file__).with_name('received').open('a') as f: f.write(json.dumps(obj,ensure_ascii=False)+'\\n')
    if 'method' not in obj: continue
    method,params=obj['method'],obj.get('params')
    if method=='initialized': continue
    result={}
    if method=='account/read':
        assert params=={'refreshToken':True}
        assert list(profile.iterdir())==[auth] and not profile.stat().st_mode & 0o077
        assert not auth.stat().st_mode & 0o077
        if mode in ('rotate','account-error','relogin','truncated'):
            assert auth.read_text()=='{}'
            new=profile/'new'
            new.write_text('{"login":' if mode=='truncated' else '{"login":"renewed"}')
            new.chmod(0o600)
            new.replace(auth)
            if mode=='relogin':
                Path(__file__).with_name('owner').write_text('{"login":"owner"}')
            if mode in ('account-error','truncated'):
                emit(id=obj['id'],error={'code':-32603,'message':'account unavailable'})
                continue
        result={'account':{'type':'chatgpt'}}
    if method=='thread/start':
        assert params['sandbox']=='workspace-write' and params['approvalPolicy']=='never'
        assert params['config']=={'sandbox_workspace_write.network_access':True}
        assert 'почтой' in params['developerInstructions'] and 'Слияние' in params['developerInstructions']
        result=dict(thread={'id':'thread'},cwd=params['cwd'],approvalPolicy=params['approvalPolicy'],
            approvalsReviewer='user',sandbox={'type':'workspaceWrite','networkAccess':mode!='offline','writableRoots':[]})
    if method=='turn/start':
        assert params['sandboxPolicy']=={'type':'externalSandbox','networkAccess':'enabled'}
        result={'turn':{'id':'turn'}}
    emit(id=obj['id'],result=result)
    if method=='turn/interrupt':
        emit(method='turn/completed',params=dict(threadId='thread',turn={'id':'turn','status':'interrupted'}))
    elif method=='turn/start' and mode=='rotate':
        auth.write_text('{"login":"changed by command"}')
        emit(method='turn/completed',params=dict(threadId='thread',turn={'id':'turn','status':'completed'}))
    elif method=='turn/start' and mode=='question':
        turn=dict(threadId='thread',turnId='turn')
        emit(method='item/completed',params=turn|dict(item=dict(type='agentMessage',id='a',delivery='async',
            questions=[{'title':'Как зовут владельца?'}])))
        emit(id=91,method='item/tool/requestUserInput',params=turn|dict(questions=[{'id':'q','question':'Чей это сервер?'}]))
    elif method=='turn/start':
        answer=work(params['input'][0]['text'])
        emit(method='item/completed',params=dict(threadId='thread',turnId='turn',item={'type':'agentMessage','text':answer}))
        emit(method='turn/completed',params=dict(threadId='thread',turn={'id':'turn','status':'completed'}))
""".replace("@PATH@", PATH)
    .replace("@NEW@", repr(NEW))
    .replace("@LINK@", LINK)
)


class GitHub:
    def __init__(self, folder: Path):
        self.remote = Remote(folder / "developer", "sha256")
        self.remote.commit(
            "main",
            {name: (ROOT / name).read_text() for name in RULES if (ROOT / name).exists()}
            | {PATH: OLD, BOT: "retry = 0\n", "src/ganesha/__init__.py": "", TEST: ""},
        )
        self.hub = folder / "hub.git"
        self.remote.git("clone", "-q", "--bare", str(self.remote.path), str(self.hub))
        self.bin = folder / "bin"
        self.bin.mkdir()
        for name, body in (("bwrap", BWRAP), ("gh", GH), ("codex", CODEX), ("uv", "")):
            (self.bin / name).write_text(f"#!{sys.executable}\n{body}")
            (self.bin / name).chmod(0o700)
        (self.bin / "pulls.json").write_text("[]")
        self.mode("done")

    def mode(self, name: str) -> None:
        (self.bin / "mode").write_text(name)

    def pulls(self) -> list[dict[str, str]]:
        return list(json.loads((self.bin / "pulls.json").read_text()))

    def git(self, *args: str) -> str:
        return self.remote.git("--git-dir", str(self.hub), *args).strip()

    def objects(self) -> str:
        raw = subprocess.check_output(
            ["git", "cat-file", "--batch-all-objects", "--batch"], cwd=self.hub
        )
        return raw.decode(errors="replace")

    @property
    def called(self) -> bool:
        return (self.bin / "view.json").exists()


@pytest.fixture
def github(
    settings: Settings,
    base: Build,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server_limits: Path,
) -> GitHub:
    folder = tmp_path / "outside"
    folder.mkdir()
    result = GitHub(folder)
    monkeypatch.setattr(releases, "REMOTE", str(result.hub))
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("PATH", f"{result.bin}:{os.defpath}")
    monkeypatch.setenv("GH_TOKEN", MARK)
    settings.evolution = True
    for name, body in (
        ("codex/auth.json", "{}"),
        ("gh/hosts.yml", "github.com: {user: helper, oauth_token: SYNTHETIC-TOKEN}"),
    ):
        file = settings.home / "evolution-cli" / name
        file.parent.mkdir(mode=0o700, parents=True)
        file.write_text(body)
        file.chmod(0o600)
    return result


async def ask(
    settings: Settings, store: Database, number: int = 2, previous: int | None = None
) -> tuple[int, Script]:
    message = update(number, f"{MARK}. В дате пропал ноль. Можно поправить?", 7)
    await (bind if number == 2 else packet)(store, message)
    job = int((await store.rows("SELECT max(id) FROM inbox WHERE actor='owner'"))[0][0])
    script = Script(call("improve_ganesha", "go", task=TASK, previous=previous), final())
    await Engine(
        settings, store, script.direct, (*coding.CODING_TOOLS, *evolution.tools(settings))
    ).run(job)
    return job, script


@with_skill
async def test_improvement_opens_pull_request(
    settings: Settings, store: Database, base: Build, github: GitHub, server_limits: Path
) -> None:
    ordinary = settings.home / "codex-cli"
    ordinary.mkdir()
    ordinary.chmod(0o755)  # Состояние обычного профиля не влияет на выделенный.
    job, script = await ask(settings, store)
    queued = await row(store, job)
    assert queued["state"] == "queued" and MARK not in queued["instruction"]
    assert TASK in queued["instruction"] and not github.called
    assert "read_release" not in script.schemas
    await launch(settings, store)

    done = await row(store, job)
    assert done["state"] == "done", (github.bin / "trace").read_text()
    (pull,) = github.pulls()
    branch = json.loads(done["experiment"])["branch"]
    assert pull["head"] == branch and pull["state"] == "OPEN"
    assert github.git("show", f"{branch}:{PATH}") == NEW.strip()
    assert github.git("diff", "--name-only", "main", branch).split() == [
        PATH,
        "tests/test_label.py",
    ]
    assert github.git("rev-parse", branch + "^") == github.git("rev-parse", "main")
    # Приватная беседа и локальная история сборок не попали ни в один объект или PR.
    objects = github.objects()
    log = (github.bin / "gh.log").read_text()
    assert "Печатать месяц" in objects
    assert MARK not in objects + json.dumps(pull, ensure_ascii=False) + log
    assert base.revision not in objects and "pr merge" not in log

    view = json.loads((github.bin / "view.json").read_text())
    home, profile = settings.home.resolve(), settings.home.resolve() / "evolution-cli"
    assert view["rw"] == [done["folder"]]
    seen = [path for path in view["ro"] if Path(path).is_relative_to(home)]
    assert seen == [str(profile / "gh")]
    assert not [p for p in view["rw"] + view["ro"] if home.is_relative_to(p)]
    # Codex и всё, что он запускал, шли в одном ограниченном scope. Сеанс systemd внутрь не попал.
    assert len((server_limits / "scopes").read_text().splitlines()) == 1
    assert limits.SESSION not in view["env"] and str(server_limits) not in str(view)
    assert not list(ordinary.iterdir()) and ordinary.stat().st_mode & 0o777 == 0o755
    assert MARK not in str(view["env"])
    assert view["env"]["CODEX_HOME"] == str(Path(done["folder"]) / "home/.codex")

    notes = [r[0] for r in await store.rows("SELECT body FROM outbox WHERE kind='coding'")]
    assert f"PR со слов Codex · {LINK}" in notes[-1] and "не проверяла" in notes[-1]
    summary = coding.summary(done)
    assert summary["branch"] == branch and "folder" not in summary
    assert not list((settings.home / "lab").iterdir())
    assert releases.current(settings.releases) == base and not done["candidate"]


@pytest.mark.parametrize("mode", ["rotate", "account-error", "relogin", "truncated"])
async def test_only_login_can_update_codex_credentials(
    settings: Settings, store: Database, github: GitHub, mode: str
) -> None:
    """CLI может успеть обновить вход даже при последующей ошибке account/read."""
    auth = settings.home / "evolution-cli/codex/auth.json"
    (auth.parent / "config.toml").write_text(MARK)
    if mode == "relogin":
        # Подмена одновременного входа владельца в постоянный профиль.
        (github.bin / "owner").symlink_to(auth)
    github.mode(mode)
    job, _ = await ask(settings, store)
    await launch(settings, store)
    done = await row(store, job)
    assert done["state"] == ("done" if mode == "rotate" else "failed")
    expected = {"relogin": {"login": "owner"}, "truncated": {}}
    assert json.loads(auth.read_text()) == expected.get(mode, {"login": "renewed"})
    assert not auth.stat().st_mode & 0o077
    assert not list((settings.home / "lab").iterdir())
    requests = (github.bin / "received").read_text()
    assert ("turn/start" in requests) == (mode == "rotate")
    assert "renewed" not in requests + done["answer"]


@with_skill
async def test_continue_after_lost_receipt(
    settings: Settings, store: Database, github: GitHub
) -> None:
    github.mode("lost")
    first, _ = await ask(settings, store)
    await launch(settings, store)
    lost = await row(store, first)
    assert lost["state"] == "failed" and "могли уже появиться" in lost["answer"]
    branch = json.loads(lost["experiment"])["branch"]
    sent = github.git("rev-parse", branch)
    # Перезапуск службы ничего не отправляет повторно.
    await coding_worker.reconcile(settings, store)
    assert not await store.run(coding_worker.claim) and not github.pulls()

    github.remote.commit("Разработчик", {BOT: "retry = 3\n"})
    github.remote.git("push", "-q", str(github.hub), "main")
    github.mode("done")
    second, _ = await ask(settings, store, 3, previous=first)
    await launch(settings, store)
    done = await row(store, second)
    assert done["state"] == "done" and json.loads(done["experiment"])["branch"] == branch
    assert github.git("show", f"{branch}:{BOT}") == "retry = 3"
    assert github.git("show", f"{branch}:{PATH}") == NEW.strip()
    github.git("merge-base", "--is-ancestor", sent, branch)
    assert github.git("for-each-ref", "--format=%(refname:short)").split() == [branch, "main"]

    (pull,) = github.pulls()
    (github.bin / "pulls.json").write_text(json.dumps([pull | {"state": "CLOSED"}]))
    head = github.git("rev-parse", branch)
    third, _ = await ask(settings, store, 4, previous=second)
    await launch(settings, store)
    assert "PR закрыт" in (await row(store, third))["answer"]
    assert github.git("rev-parse", branch) == head and len(github.pulls()) == 1


@with_skill
async def test_owner_words_do_not_reach_codex(
    settings: Settings, store: Database, github: GitHub
) -> None:
    """Ответ на карточку, coding_control и вопросы Codex. Уточнение идёт только новой задачей."""
    github.mode("question")
    first, _ = await ask(settings, store)
    received = github.bin / "received"
    async with asyncio.TaskGroup() as group:
        group.create_task(launch(settings, store))
        card = await send_note(store, "progress")
        assert "Ответьте" not in card["text"] and "не получает сообщений" in card["text"]
        await wait_db(store, "SELECT 1 FROM coding WHERE events LIKE '%не передан%не передан%'")
        await packet(
            store,
            update(120, f"Меня зовут {MARK}", 7, reply_to_message=card),
            update(121, f"Передай Codex, что меня зовут {MARK}", 7),
        )
        (reply,) = await store.rows(
            "SELECT o.body FROM outbox o JOIN inbox i ON i.id=o.job WHERE i.external_id='1200'"
        )
        assert "не получает сообщений" in reply[0] and f"продолжить поручение №{first}" in reply[0]
        job = (await store.rows("SELECT id FROM inbox WHERE external_id='1210'"))[0][0]
        steer = Script(call("coding_control", "steer", run=first, action="steer"), final())
        await Engine(settings, store, steer.direct, coding.CODING_TOOLS).run(job)
        assert "не получает сообщений" in str(steer.requests[-1])
        assert (await row(store, first))["state"] == "running"
        with pytest.raises(Invalid, match="Уже идёт"), limits.heavy():
            pass
        await packet(store, update(122, f"/stop {first}", 7))
    assert (await row(store, first))["state"] == "cancelled"
    kinds = await store.rows("SELECT kind,reply FROM coding_notes")
    assert [tuple(r) for r in kinds] == [("progress", None), ("result", None)]
    sent = [json.loads(line) for line in received.read_text().splitlines()]
    (answer,) = [m["result"]["answers"] for m in sent if "method" not in m]
    assert "Владелец не отвечает" in answer["q"]["answers"][0]
    assert "turn/steer" not in [m.get("method") for m in sent]

    github.mode("done")
    second, _ = await ask(settings, store, 130, previous=first)
    await launch(settings, store)
    assert (await row(store, second))["state"] == "done" and len(github.pulls()) == 1
    assert TASK in received.read_text() and MARK not in received.read_text()


@pytest.mark.parametrize(
    ("defect", "message", "late"),
    [
        ("off", "", False),
        ("coder", "", False),
        ("build", "", False),
        ("program", "не хватает · gh", False),
        ("codex", "Нет отдельных входов", False),
        ("gh", "Нет отдельных входов", False),
        ("open", "Нет отдельных входов", False),
        ("token", "Нет отдельных входов", False),
        ("owner", "вход владельца", False),
        ("second", "вход владельца", False),
        ("off", "выключено", True),
        ("gh", "Нет отдельных входов", True),
        ("owner", "вход владельца", True),
    ],
)
async def test_no_start_without_separate_access(
    settings: Settings,
    store: Database,
    github: GitHub,
    monkeypatch: pytest.MonkeyPatch,
    defect: str,
    message: str,
    late: bool,
) -> None:
    """Отказ действует при постановке и если настройку изменили, пока поручение ждало."""
    if late:
        await ask(settings, store)
    profile = settings.home / "evolution-cli"
    hosts = profile / "gh/hosts.yml"
    if defect == "off":
        settings.evolution = False
    elif defect == "coder":
        settings.coder = "off"
    elif defect == "build":
        settings._build = ""
    elif defect == "program":
        # На сервере разработчика может стоять системный gh, поэтому подменяем сам поиск.
        which = shutil.which
        monkeypatch.setattr(shutil, "which", lambda name: None if name == "gh" else which(name))
    elif defect == "codex":
        (profile / "codex/auth.json").unlink()
    elif defect == "gh":
        hosts.unlink()
    elif defect == "open":
        hosts.chmod(0o644)
    else:
        hosts.write_text(
            {
                "token": "github.com: {user: helper}",
                "owner": "github.com: {user: arteria21, oauth_token: X}",
                "second": "github.com: {user: helper, oauth_token: X, users: {ArTeria21: {}}}",
            }[defect]
        )
    if late:
        await launch(settings, store)
        assert (await row(store))["state"] == "failed"
        assert message in (await row(store))["answer"]
    else:
        _, script = await ask(settings, store)
        assert message in str(script.requests[-1]) and not await store.rows("SELECT * FROM coding")
    assert not github.called and not github.pulls()


@with_skill
@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("busy", "Уже идёт"),
        ("meminfo", "отложена"),
        ("cgroup/app.slice/run-test.scope/memory.max", "недоступно"),
    ],
)
async def test_heavy_work_is_postponed(
    settings: Settings,
    store: Database,
    github: GitHub,
    server_limits: Path,
    defect: str,
    message: str,
) -> None:
    """Без места или предела Codex не стартует. Просьба продолжить идёт обычным путём."""
    first, _ = await ask(settings, store)
    if defect == "busy":
        with limits.heavy():
            work = asyncio.create_task(launch(settings, store), context=contextvars.Context())
            await work
    else:
        file = server_limits / defect
        before = file.read_text()
        file.write_text("MemAvailable: 1000000 kB\n")
        await launch(settings, store)
        file.write_text(before)
    postponed = await row(store, first)
    assert postponed["state"] == "failed" and message in postponed["answer"]
    assert "могли уже появиться" not in postponed["answer"] and not github.called
    assert not await store.run(coding_worker.claim)
    second, _ = await ask(settings, store, 3, previous=first)
    await launch(settings, store)
    assert (await row(store, second))["state"] == "done" and len(github.pulls()) == 1


@with_skill
async def test_killed_by_limit_is_not_repeated(
    settings: Settings, store: Database, github: GitHub
) -> None:
    github.mode("memory")
    job, _ = await ask(settings, store)
    await launch(settings, store)
    lost = await row(store, job)
    assert lost["state"] == "failed" and limits.KILLED in lost["answer"]
    assert "могли уже появиться" in lost["answer"] and not github.pulls()
    assert not await store.run(coding_worker.claim)
    with limits.heavy():  # Место освобождено.
        pass


async def test_unconfirmed_network_and_second_task(
    settings: Settings, store: Database, github: GitHub
) -> None:
    github.mode("offline")
    await ask(settings, store)
    _, script = await ask(settings, store, 3)
    assert "по одному" in str(script.requests[-1])
    await launch(settings, store)
    failed = await row(store)
    assert failed["state"] == "failed" and "не подтвердил" in failed["answer"]
    assert "могли уже появиться" not in failed["answer"] and not failed["turn"]
    assert "turn/start" not in (github.bin / "received").read_text()


@pytest.mark.parametrize("state", ["queued", "preparing", "running", "verifying"])
async def test_old_experiment_is_not_resumed(
    settings: Settings, store: Database, github: GitHub, state: str
) -> None:
    job, _ = await ask(settings, store)
    old = json.dumps({"base": settings._build, "plan": {"hypothesis": MARK}})
    await store.execute("UPDATE coding SET state=?,experiment=?,runner='pi'", state, old)
    settings.coder, settings.pi_model = "pi", "demo/sample"
    await store.execute("UPDATE coding SET model='demo/sample'")
    await coding_worker.reconcile(settings, store)
    if state == "queued":
        await launch(settings, store)
    closed = await row(store, job)
    assert closed["state"] == "failed" and "до перехода на PR" in closed["answer"]
    assert not github.called and not await store.run(coding_worker.claim)
    _, script = await ask(settings, store, 3, previous=job)
    assert "нет ветки улучшения" in str(script.requests[-1])


def test_only_own_repository_is_reported() -> None:
    line: Any = {"experiment": '{"branch":"ganesha/1"}', "state": "running"}
    state, text, note = evolution.report(
        line, "done", "https://github.com/other/ganesha-agent/pull/7"
    )
    assert "github.com" not in note and "сверить" in note
    assert state == "done" and "не назвал ссылку" in text.splitlines()[0]


async def test_long_improvement_digest(settings: Settings, store: Database, github: GitHub) -> None:
    from test_telegram import ADDRESS, Wire

    from ganesha.delivery import deliver
    from ganesha.inbox import Input
    from ganesha.tools import Context

    job, _ = await ask(settings, store)
    wire = Wire()
    route = ADDRESS.route(7)
    assert await deliver(wire.bot, store, ADDRESS, route) == 0
    await store.execute("UPDATE coding SET state='running'")
    answer = (
        f"[PR]({LINK})\nВетка ganesha/123abc, коммит deadbeef\n"
        "| Проверка | Статус |\n|---|---|\n"
        + "| 🧪 Пример | успешно |\n" * 400
        + f"\n**Итог:** Исправлен вывод месяца. CI прошёл.\n{LINK}"
    )
    assert len(answer) > 8000
    await coding_worker.after(settings, store, job, "done", answer, 0)
    wire.errors = [429]
    assert await deliver(wire.bot, store, ADDRESS, route) == wire.retry_after
    await coding_worker.reconcile(settings, store)
    await store.execute("UPDATE outbox SET retry_at=0")
    note = (await send_note(store, "result", wire))["text"]
    assert note.count("Исправлен вывод месяца.") == note.count("CI прошёл.") == 1
    assert len(note) < 500 and note.count(LINK) == 1
    assert "со слов Codex" in note and "сверьте" in note.lower() and f"№{job}" in note
    assert all(token not in note for token in ("|", "deadbeef", "ganesha/", "**", "[", "…"))
    message = Input(actor="owner", route=route, external_id="3", text="Полный отчёт")
    ctx = Context(settings, store, job, message)
    status = await store.run(lambda db: coding.CodingStatus(run=job).apply(db, ctx))
    assert answer in json.loads(status)["answer"]
    assert await deliver(wire.bot, store, ADDRESS, route) is None
    wire.sent.get_nowait()  # Ответ на исходный запрос.
    assert wire.sent.get_nowait().text == wire.sent.get_nowait().text == note
    assert wire.sent.empty()
    assert len(await store.rows("SELECT 1 FROM coding_notes WHERE kind='result'")) == 1


@pytest.mark.parametrize("state", ["failed", "cancelled", "check"])
def test_interrupted_improvement_notice(state: str) -> None:
    line: Any = {"experiment": '{"branch":"ganesha/1"}', "state": "running"}
    result, full, note = evolution.report(line, state, f"{LINK}\n{limits.KILLED}")
    assert result == ("failed" if state == "check" else state)
    for message in (full, note):
        assert limits.KILLED in message and "могли уже появиться" in message
        assert "Повтора не было" in message and "начнёт со сверки" in message
    assert note.count(LINK) == 1 and "со слов Codex" in note


def test_separate_check_after_digest() -> None:
    answer = "## Отчёт\nИтог: Исправлен вывод месяца.\nCI прошёл.\nCI прошёл."
    assert evolution.digest(answer) == "Исправлен вывод месяца. CI прошёл."


def test_improvement_without_summary_or_link() -> None:
    line: Any = {"experiment": '{"branch":"ganesha/1"}', "state": "running"}
    answer = "Исправлен вывод месяца.\n" + "🧪" * 1700 + "\nПроверки не прошли."
    _, _, note = evolution.report(line, "done", answer)
    assert "Исправлен вывод месяца. Проверки не прошли." in note
    assert "не назвал ссылку" in note and "сверить" in note and "🧪" not in note
    line["state"] = "preparing"
    _, _, note = evolution.report(line, "failed", "Нет доступа.")
    assert "Нет доступа." in note and "могли уже появиться" not in note


@pytest.mark.parametrize(
    "checks",
    [
        "CI упал.\nЛокальные тесты прошли.",
        "Локальные тесты прошли.\nCI упал.",
    ],
)
def test_mixed_checks_without_summary(checks: str) -> None:
    line: Any = {"experiment": '{"branch":"ganesha/1"}', "state": "running"}
    answer = f"Исправлена доставка.\n{checks}"
    _, _, note = evolution.report(line, "done", answer)
    assert answer.replace("\n", " ") in note
    assert "со слов Codex" in note and "успешно" not in note
    assert note.count("CI упал.") == note.count("Локальные тесты прошли.") == 1


@pytest.mark.parametrize(
    "report",
    [
        "Итог: CI упал.\nИтог: CI прошёл.",
        "CI упал.\n" + "Длинное описание. " * 15 + "Локальные тесты прошли.",
        "| CI | ошибка |\nЛокальные тесты прошли.",
        "Итог: CI прошёл.\nЛокальные тесты…",
        "Итог: CI прошёл в ветке ganesha/123.",
        "Итог: CI прошёл на deadbeef.",
        "Итог: CI прошёл, но",
    ],
)
def test_unclear_improvement_notice(report: str) -> None:
    line: Any = {"experiment": '{"branch":"ganesha/1"}', "state": "running"}
    _, full, note = evolution.report(line, "done", f"{LINK}\n{report}")
    assert report in full and note.count(LINK) == 1
    assert "Не удалось выделить" in note and "полный отчёт по номеру" in note
    assert "CI прошёл" not in note and "CI упал" not in note and "Локальные" not in note

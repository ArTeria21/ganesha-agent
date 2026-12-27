"""Явное забывание в остановленной установке. Сначала сохраняем границу восстановления."""

import json
import re
import sqlite3
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from .files import atomic_write, read_regular
from .json_data import json_object
from .memory import BOOK
from .memory_files import LIMIT, folder, location
from .recall import Data, index, read, text
from .snapshots import file_refs
from .tools import ToolFailure

# Сила связи. HARD стирает задание целиком. READ (чтение прошлого) и SOFT (свёртка
# и страница) оставляют реплику владельца, SOFT ещё и не трогает прочие заметки.
HARD, READ, SOFT = 3, 2, 1
STRENGTH = {"read_memory": READ, "search_memory": READ, "chronicle": SOFT}
# Служебный ответ: сохранённая реплика не должна выглядеть невыполненным поручением.
KEPT = "Ответ на это сообщение удалён по просьбе владельца. Выполнять заново не нужно."


def links(db: sqlite3.Connection) -> dict[str, dict[str, int]]:
    """Замыкание лишь по явным связям. Подбор слов из пересказов здесь недопустим."""
    graph: dict[str, dict[str, int]] = defaultdict(dict)

    def edge(a: str, b: str, strength: int = HARD) -> None:
        graph[a][b] = max(graph[a].get(b, 0), strength)

    def join(a: str, b: str) -> None:
        edge(a, b)
        edge(b, a)

    for job, task, reply, media in db.execute(
        """SELECT id,task,json_extract(payload,'$.reply_to'),json_extract(payload,'$.reply_media')
           FROM inbox WHERE status!='forgotten' AND
             (actor!='control' OR json_extract(payload,'$.reply_to') IN (SELECT job FROM coding_notes))"""
    ):
        for parent in (reply, media):
            if parent:
                edge(f"event:{parent}", f"event:{job}")
        join(f"event:{task}", f"event:{job}")
        join(f"media:{job}", f"event:{job}")
        join(f"artifacts:{job}", f"event:{job}")
    for job, shown in db.execute("SELECT job,shown FROM decisions"):
        edge(f"event:{shown}", f"event:{job}")
    for parent, job in db.execute(
        """SELECT a.job,b.job FROM skill_versions a JOIN skill_versions b ON b.parent=a.id
           UNION SELECT v.job,p.job FROM skill_versions v JOIN skill_bindings p
             ON p.version=v.id AND p.opened=1
           UNION SELECT source,job FROM mcp_bindings WHERE opened=1
           UNION SELECT a.job,b.job FROM plan_inputs a JOIN plan_inputs b USING(plan)
           UNION SELECT a.job,r.job FROM plan_inputs a JOIN runs r USING(plan)
           UNION SELECT a.job,t.job FROM calls c JOIN turns t ON t.id=c.turn,
                json_tree(CASE WHEN json_valid(c.result) THEN c.result ELSE '{}' END) j
                JOIN plan_inputs a ON j.value=a.plan
                WHERE c.name IN ('schedule_job','scheduled_jobs') AND j.key='id' AND j.type='integer'
           UNION SELECT root,job FROM delegations
           UNION SELECT job,root FROM delegations
           UNION SELECT previous,job FROM coding WHERE previous IS NOT NULL
           UNION SELECT run,job FROM coding_notes
           UNION SELECT run,reply FROM coding_notes WHERE reply IS NOT NULL
           UNION SELECT reply,run FROM coding_notes WHERE reply IS NOT NULL"""
    ):
        edge(f"event:{parent}", f"event:{job}")
    for parent, job in db.execute(
        """SELECT j.value,t.job FROM calls c JOIN turns t ON t.id=c.turn,
           json_tree(CASE WHEN json_valid(c.result) THEN c.result ELSE '{}' END) j
           WHERE c.state='done' AND j.type='integer' AND (
                (c.name IN ('skill_info','read_skill','install_skill') AND j.key='skill_source_job')
             OR (c.name IN ('mcp_info','connect_mcp','manage_mcp') AND j.key='mcp_source_job')
             OR (c.name IN ('a2a_action','a2a_task') AND j.key='a2a_job')
             OR (c.name='scheduled_jobs' AND j.key='run_job')
             OR (c.name IN ('coding_status','coding_control') AND j.key='coding_job'))"""
    ):
        edge(f"event:{parent}", f"event:{job}")
    for source, job in db.execute("SELECT s.id,w.job FROM sources s JOIN web w ON w.id=s.request"):
        join(f"source:{source}", f"event:{job}")
    for rev, prior, job, refs in db.execute(
        "SELECT id,previous,job,refs FROM memories WHERE kind!='deleted'"
    ):
        if prior:
            edge(f"memo:{prior}", f"memo:{rev}")
        if job:
            edge(f"event:{job}", f"memo:{rev}")
        for ref in json.loads(refs):
            edge(ref, f"memo:{rev}")
    # Результат чтения мог остаться в нативном продолжении или в следующем ответе.
    for ref, job, name in db.execute(
        """SELECT j.value,t.job,c.name FROM calls c JOIN turns t ON t.id=c.turn,
        json_tree(CASE WHEN json_valid(c.result) THEN c.result ELSE '{}' END) j
        WHERE c.state='done' AND j.key='address' AND j.type='text'
        AND c.name IN ('read_memory','write_memory','search_memory','chronicle')"""
    ):
        edge(ref, f"event:{job}", STRENGTH.get(name, HARD))
    # Явные ссылки остаются и в аргументах отклонённого вызова.
    for turn, job, body in db.execute(
        """SELECT t.id,t.job,t.response FROM turns t WHERE length(t.response)>0 AND EXISTS (
             SELECT 1 FROM calls c WHERE c.turn=t.id AND c.name IN
             ('open_source','open_media','read_memory','write_memory','chronicle','compact_context'))"""
    ):
        for part in json.loads(body)[0]["parts"]:
            name = part.get("tool_name")
            if name not in (
                "open_source",
                "open_media",
                "read_memory",
                "write_memory",
                "chronicle",
                "compact_context",
            ):
                continue
            args = part.get("args")
            if isinstance(args, str):
                try:
                    args = json_object(args)
                except (ValueError, TypeError):
                    continue
            if not isinstance(args, dict):
                continue
            strength = STRENGTH.get(name, HARD)
            if name == "compact_context":
                strength = READ if args.get("action") == "restore" else SOFT
                # Номер revision здесь относится к показу, не к заметке памяти.
                groups = args.get("groups")
                if isinstance(groups, list):
                    for (origin,) in db.execute(
                        """SELECT t.job FROM turns t JOIN inbox i ON i.id=t.job
                           WHERE t.id<? AND t.id IN (SELECT value FROM json_each(?) WHERE type='integer')
                             AND (i.route,i.session,i.actor)=(SELECT route,session,actor FROM inbox WHERE id=?)
                             AND EXISTS (SELECT 1 FROM calls c WHERE c.turn=t.id)""",
                        (turn, json.dumps(groups), job),
                    ):
                        edge(f"event:{origin}", f"event:{job}", strength)
                continue
            refs = args.get("refs")
            if isinstance(refs, list):
                for ref in refs:
                    if isinstance(ref, str):
                        edge(ref, f"event:{job}", strength)
            if isinstance(args.get("address"), str):
                edge(args["address"], f"event:{job}", strength)
            for key, prefix in (
                ("source", "source"),
                ("number", "media"),
                ("revision", "memo"),
                ("previous", "memo"),
            ):
                if isinstance(args.get(key), int):
                    edge(f"{prefix}:{args[key]}", f"event:{job}", strength)
    return graph


def whole(db: sqlite3.Connection) -> set[str]:
    """Задания с планами, файлами, поручениями и расширениями не стираются наполовину."""
    from .skills import original_research

    # Чтение штатной инструкции, как и общего промпта, само по себе
    # не повод стирать вопрос владельца. Неизвестная редакция остаётся защищённой.
    return {
        f"event:{job}"
        for (job,) in db.execute(
            """SELECT id FROM inbox WHERE actor!='owner'
            UNION SELECT job FROM plan_inputs
            UNION SELECT job FROM media WHERE kind!='voice'
            UNION SELECT t.job FROM calls c JOIN turns t ON t.id=c.turn
                  WHERE c.name IN ('generate_image','attach_file')
            UNION SELECT job FROM outbox WHERE kind='document'
            UNION SELECT job FROM coding
            UNION SELECT job FROM coding_notes
            UNION SELECT reply FROM coding_notes WHERE reply IS NOT NULL
            UNION SELECT job FROM delegations
            UNION SELECT root FROM delegations
            UNION SELECT job FROM skill_versions
            UNION SELECT job FROM skill_bindings WHERE opened=1 AND (version IS NULL OR version IS NOT ?)
            UNION SELECT source FROM mcp_servers
            UNION SELECT source FROM mcp_bindings
            UNION SELECT job FROM mcp_bindings WHERE opened=1""",
            (original_research(db),),
        )
    }


def reach(graph: dict[str, dict[str, int]], start: str) -> dict[str, int]:
    """Сила пути равна слабейшей связи на нём, сила узла — сильнейшему из путей."""
    found: dict[str, int] = {}
    todo: dict[int, list[str]] = {HARD: [start], READ: [], SOFT: []}
    for level in (HARD, READ, SOFT):
        while todo[level]:
            key = todo[level].pop()
            if key in found:
                continue
            found[key] = level
            for other, strength in graph.get(key, {}).items():
                # По мягкой связи к заметкам не идём: чужие memo и цепочка identity целы.
                if level != SOFT or not other.startswith("memo:"):
                    todo[min(level, strength)].append(other)
    return found


def plan(db: sqlite3.Connection, path: Path, address: str) -> Data:
    if not re.fullmatch(r"(event|memo|media|source):[1-9]\d{0,17}", address):
        raise RuntimeError("Укажите event:N, memo:N, media:N или source:N")
    # Входящая задача видна локальной команде удаления, но не находится в памяти владельца.
    if not (
        address.startswith("event:")
        and db.execute(
            """SELECT 1 FROM peer_inputs WHERE job=?1 UNION SELECT 1 FROM runs WHERE job=?1
                        UNION SELECT 1 FROM plan_inputs WHERE job=?1""",
            (address[6:],),
        ).fetchone()
    ):
        try:
            read(db, address, None)
        except ToolFailure as e:
            raise RuntimeError(str(e)) from None
    heavy = whole(db)
    seen = reach(links(db), address)
    jobs = sorted(int(k[6:]) for k in seen if k.startswith("event:"))
    revisions = sorted(int(k[5:]) for k in seen if k.startswith("memo:"))
    if db.execute(
        """SELECT 1 FROM inbox WHERE id IN (SELECT value FROM json_each(?))
           AND status IN ('queued','running','uncertain')""",
        (text(jobs),),
    ).fetchone():
        raise RuntimeError("Сначала завершите, остановите или сверьте затронутые задания")
    if db.execute(
        """SELECT 1 FROM coding WHERE job IN (SELECT value FROM json_each(?))
          AND state IN ('queued','preparing','starting','running','verifying','check')""",
        (text(jobs),),
    ).fetchone():
        raise RuntimeError("Сначала завершите или сверьте поручение CLI.")
    files = sorted({obj for job, obj in file_refs(db) if job in jobs})
    exports = {}
    for (key,) in db.execute(
        "SELECT DISTINCT name FROM memories WHERE id IN (SELECT value FROM json_each(?)) ORDER BY name",
        (text(revisions),),
    ):
        if not re.fullmatch(BOOK, key):
            continue
        file = location(path.parent.parent, key)
        digest = None
        try:
            data = read_regular(file, LIMIT)
        except FileNotFoundError:
            pass
        else:
            if len(data) > LIMIT:
                raise RuntimeError("Сохраните слишком длинную правку перед удалением")
            digest = sha256(data).hexdigest()
        exports[sha256(file.name.encode()).hexdigest()] = digest
    inputs = [
        list(row)
        for row in db.execute(
            """SELECT id,source,external_id,route,actor FROM inbox
           WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id""",
            (text(jobs),),
        )
    ]
    installation, seq = db.execute("SELECT installation,erased FROM memory_state").fetchone()
    return {
        "installation": installation,
        "sequence": seq + 1,
        "jobs": inputs,
        # Старый код не знает этого списка и удалит больше, а не меньше.
        "keep": [j for j in jobs if seen[f"event:{j}"] < HARD and f"event:{j}" not in heavy],
        "revisions": revisions,
        "source_end": max((int(k[7:]) for k in seen if k.startswith("source:")), default=0),
        "objects": files,
        "files": exports,
    }


def clean_files(db: sqlite3.Connection, path: Path, record: Data) -> None:
    state = path.parent.resolve()
    live = {p for _, p in file_refs(db)}
    for obj in set(record["objects"]) - live:
        if not re.fullmatch(r"(sources/[0-9]+/)?objects/[0-9a-f]{64}", obj):
            raise RuntimeError("Неверная запись удаления")
        target = state / obj
        if target.parent.resolve() != target.parent:
            raise RuntimeError("Подменён каталог объектов")
        target.unlink(missing_ok=True)
    if record["files"]:
        for file in folder(state.parent).glob("*.md"):
            if sha256(file.name.encode()).hexdigest() in record["files"]:
                file.unlink(missing_ok=True)


def remaining_skills(db: sqlite3.Connection, record: Data) -> dict[str, int]:
    jobs = [j[0] for j in record["jobs"]]
    parents = dict(
        db.execute(
            "SELECT id,parent FROM skill_versions WHERE job IN (SELECT value FROM json_each(?))",
            (text(jobs),),
        )
    )
    result = {}
    for name, current in db.execute("SELECT skill,version FROM skills"):
        version = current
        while version in parents:
            version = parents[version]
        if version and version != current:
            result[name] = version
    return result


def clear_progress(db: sqlite3.Connection, keep: list[int] | None = None) -> None:
    # Карточки и ответы старых кнопок — производные данные. Не расширяем
    # граф удаления на чужие задания через служебные события и их ответы.
    controls = db.execute(
        """WITH erased AS (
               SELECT id,task,route FROM inbox WHERE actor='owner'
                 AND (status='forgotten' OR id IN (SELECT value FROM json_each(?)))
           )
           SELECT id FROM inbox i WHERE actor='control' AND status!='forgotten' AND (
               (source='progress' AND (task,route) IN (SELECT task,route FROM erased))
               OR (external_id GLOB 'callback:*' AND (json_extract(payload,'$.text'),route)
                   IN (SELECT 'progress:'||task,route FROM erased))
               OR (external_id GLOB 'callback:*' AND EXISTS (
                   SELECT 1 FROM erased e WHERE i.route=e.route
                   AND json_extract(i.payload,'$.text') GLOB 'delivery:'||e.id||':*')))""",
        (text(keep or []),),
    ).fetchall()
    for (job,) in controls:
        db.execute(
            """UPDATE inbox SET payload=json_set(payload,'$.text',''),answer=NULL,
               status='forgotten' WHERE id=?""",
            (job,),
        )
        db.execute(
            """UPDATE outbox SET body='',markup=NULL,file_id=NULL,error=NULL,retry_at=0,
               state=CASE state WHEN 'pending' THEN 'cancelled' WHEN 'sending' THEN 'unknown'
                    ELSE state END WHERE job=?""",
            (job,),
        )


def apply(db: sqlite3.Connection, path: Path, record: Data) -> None:
    from .schedule import remove
    from .scheduler import forget_run

    for name, version in remaining_skills(db, record).items():
        db.execute("UPDATE skills SET version=? WHERE skill=?", (version, name))
    keep = set(record.get("keep", []))
    # Не удаляем ID входа, квитанции, состояния вызовов и хэши эффектов.
    for job, source, external, route, actor in record["jobs"]:
        # Резервная копия может быть старше самого входа. Защита от повтора нужна и тогда.
        prior = db.execute("SELECT source,external_id FROM inbox WHERE id=?", (job,)).fetchone()
        if not prior:
            db.execute(
                """INSERT INTO inbox(id,source,external_id,route,actor,task,payload,status)
                   VALUES (?,?,?,?,?,?,?,'forgotten')""",
                (
                    job,
                    source,
                    external,
                    route,
                    actor,
                    job,
                    text({"external_id": external, "route": route, "actor": actor, "text": ""}),
                ),
            )
        elif tuple(prior) != (source, external):
            raise RuntimeError("Журнал удалений расходится с копией входов")
        if job in keep:
            db.execute(
                "UPDATE inbox SET status='resolved',answer=? WHERE id=? AND status!='forgotten'",
                (KEPT, job),
            )
        else:
            db.execute(
                """UPDATE inbox SET payload=json_set(payload,'$.text',''),
                        answer=NULL,status='forgotten' WHERE id=?""",
                (job,),
            )
        db.execute("UPDATE actions SET receipt=NULL WHERE job=?", (job,))
        db.execute(
            """UPDATE calls SET result='',target=NULL,requested=NULL
                      WHERE turn IN (SELECT id FROM turns WHERE job=?)""",
            (job,),
        )
        db.execute(
            """UPDATE turns SET response=x'',problem='Удалено владельцем' WHERE job=?""", (job,)
        )
        db.execute(
            """UPDATE outbox SET body='',file_id=NULL,markup=NULL,error=NULL,
                    state=CASE state WHEN 'pending' THEN 'cancelled' WHEN 'sending' THEN 'unknown' ELSE state END WHERE job=?""",
            (job,),
        )
        db.execute("DELETE FROM coding_notes WHERE job=?1 OR reply=?1", (job,))
        db.execute("DELETE FROM coding WHERE job=?", (job,))
        for (number,) in db.execute("SELECT plan FROM plan_inputs WHERE job=?", (job,)):
            remove(db, number)
        db.execute("DELETE FROM plan_inputs WHERE job=?", (job,))
        forget_run(db, job)
        db.execute("UPDATE runs SET note=NULL WHERE job=?", (job,))
        db.execute("DELETE FROM findings WHERE job=?", (job,))
        db.execute("DELETE FROM delegations WHERE job=?", (job,))
        db.execute("DELETE FROM peer_inputs WHERE job=?", (job,))
        db.execute("DELETE FROM mcp_bindings WHERE job=?1 OR source=?1", (job,))
        db.execute("DELETE FROM mcp_servers WHERE source=?", (job,))
        db.execute("DELETE FROM skill_bindings WHERE job=?", (job,))
        db.execute("DELETE FROM skill_versions WHERE job=?", (job,))
        db.execute("DELETE FROM context_views WHERE job=?", (job,))
        db.execute(
            """DELETE FROM continuations WHERE source IN (SELECT id FROM turns WHERE job=?1)
                   OR reply IN (SELECT id FROM turns WHERE job=?1)""",
            (job,),
        )
        # Голос сохранённой реплики — слова владельца, а не файл задания.
        if job not in keep:
            db.execute("DELETE FROM media WHERE job=?", (job,))
        db.execute("DELETE FROM research WHERE task=?", (job,))
        db.execute(
            "UPDATE sources SET data='{}' WHERE request IN (SELECT id FROM web WHERE job=?)", (job,)
        )
        db.execute("UPDATE web SET usage=NULL,refs=NULL,error=NULL WHERE job=?", (job,))
    if record["jobs"]:
        clear_progress(db, sorted(keep))
        # Ранее показанные заголовки диалогов могли содержать фрагмент удалённого.
        db.execute("""UPDATE outbox SET body='',markup=NULL, state=CASE state WHEN 'pending' THEN 'cancelled' WHEN 'sending' THEN 'unknown' ELSE state END WHERE job IN
                    (SELECT id FROM inbox WHERE actor='control' AND (answer LIKE 'Выберите номер разговора%' OR json_extract(payload,'$.text') LIKE '/jobs%'))""")
        db.execute(
            "UPDATE inbox SET answer=NULL WHERE actor='control' AND (answer LIKE 'Выберите номер разговора%' OR json_extract(payload,'$.text') LIKE '/jobs%')"
        )
        db.execute("UPDATE routes SET menu=NULL,choices=NULL")
    for rev in record["revisions"]:
        db.execute("DELETE FROM judgements WHERE revision=?", (rev,))
        db.execute(
            """INSERT INTO memories(id,name,kind,author,body,cue,archived,refs)
                VALUES (?1,'deleted/'||?1,'deleted','','','',1,'[]')
                ON CONFLICT(id) DO UPDATE SET name=excluded.name,kind='deleted',body='',cue='',
                   archived=1,happened=NULL,refs='[]'""",
            (rev,),
        )
    index(db, rebuild=True)
    clean_files(db, path, record)
    db.execute(
        "UPDATE memory_state SET erased=?,erased_source=max(erased_source,?)",
        (record["sequence"], record["source_end"]),
    )


def directory(path: Path) -> Path:
    return path.with_suffix(".erasures")


def restore(db: sqlite3.Connection, path: Path) -> None:
    root = directory(path)
    installation, applied = db.execute("SELECT installation,erased FROM memory_state").fetchone()
    if not root.exists() and not applied:
        return
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("Отсутствует актуальный журнал удалений.")
    entries = list(root.glob("*.json"))
    if len(entries) < applied:
        raise RuntimeError("Установите последний журнал удалений перед восстановлением")
    for seq in range(max(1, applied), len(entries) + 1):
        record = json.loads(read_regular(root.resolve() / f"{seq}.json", 10_000_000))
        if record["installation"] != installation or record["sequence"] != seq:
            raise RuntimeError("Журнал удалений относится к другой установке")
        if seq > applied:
            apply(db, path, record)
    # Старые версии могли уже применить журнал, оставив кэш карточек.
    if applied:
        clear_progress(db)


def title(db: sqlite3.Connection, job: int) -> str:
    stamp, words = db.execute(
        """SELECT datetime(coalesce(json_extract(i.payload,'$.sent_at'),i.received),'unixepoch'),
             coalesce(nullif(trim(json_extract(i.payload,'$.text')),''),m.transcript,m.note,m.name,m.kind,'')
             FROM inbox i LEFT JOIN media m ON m.job=i.id WHERE i.id=?""",
        (job,),
    ).fetchone()
    return f"event:{job} · {stamp} UTC · {' '.join(words.split())[:60]!r}"


def rollback(db: sqlite3.Connection, revisions: list[int]) -> list[str]:
    """Какая редакция постоянной памяти станет текущей после удаления."""
    lines = []
    gone = text(revisions)
    for (name,) in db.execute(
        """SELECT DISTINCT name FROM memories WHERE id IN (SELECT value FROM json_each(?))
           AND kind IN ('identity','world','scratchpad','rule') ORDER BY name""",
        (gone,),
    ).fetchall():
        left, first = db.execute(
            """SELECT max(id) FILTER (WHERE id NOT IN (SELECT value FROM json_each(?2))),
                      min(id) FILTER (WHERE id IN (SELECT value FROM json_each(?2)))
               FROM memories WHERE name=?1""",
            (name, gone),
        ).fetchone()
        (later,) = db.execute(
            "SELECT count(*) FROM memories WHERE name=? AND id IN (SELECT value FROM json_each(?)) AND id>?",
            (name, gone, left or 0),
        ).fetchone()
        now = f"станет текущей memo:{left}" if left else f"редакций не останется (с memo:{first})"
        lines.append(f"ВНИМАНИЕ: {name} — {now}, исчезнет следующих редакций: {later}.")
    return lines


def unchecked(db: sqlite3.Connection, record: Data) -> list[str]:
    """Заметки, которые остаются, хотя связаны с удаляемым: владелец проверяет их сам."""
    jobs = text([j[0] for j in record["jobs"]])
    rows = db.execute(
        """SELECT id,name,body FROM memories m WHERE kind!='deleted'
             AND id NOT IN (SELECT value FROM json_each(?1))
             AND (job IN (SELECT value FROM json_each(?2))
               OR EXISTS (SELECT 1 FROM json_each(m.refs) r JOIN sources s ON r.value='source:'||s.id
                    JOIN web w ON w.id=s.request WHERE w.job IN (SELECT value FROM json_each(?2))))
           ORDER BY id""",
        (text(record["revisions"]), jobs),
    )
    return [f"memo:{i} · {name} · {body.partition(chr(10))[0][:60]!r}" for i, name, body in rows]


def forget(db: sqlite3.Connection, path: Path, address: str, confirmation: str | None) -> str:
    record = plan(db, path, address)
    keep = record["keep"]
    gone = [job for job, *_ in record["jobs"] if job not in keep]
    head = f"К удалению заданий — {len(gone)}, без ответа останется — {len(keep)}"
    lines = [f"{head}, редакций — {len(record['revisions'])}."]
    lines.append("Реплики, которые исчезнут:")
    lines += [title(db, job) for job in gone]
    if keep:
        lines.append(
            "Реплики, которые останутся без ответа. Проверьте, нет ли в них забываемого, "
            "и при необходимости забудьте отдельно:"
        )
        lines += [title(db, job) for job in keep]
    for job, *_ in record["jobs"]:
        for (number,) in db.execute(
            "SELECT plan FROM plan_inputs JOIN plans ON id=plan WHERE job=? AND state!='deleted'",
            (job,),
        ):
            lines.append(f"Расписание №{number} также будет удалено.")
        for (server,) in db.execute("SELECT server FROM mcp_servers WHERE source=?", (job,)):
            lines.append(f"Подключение MCP {server} также будет удалено.")
        for name, version in db.execute("SELECT skill,id FROM skill_versions WHERE job=?", (job,)):
            lines.append(f"Навык {name}, редакция {version} также будет удалена.")
    for name, version in remaining_skills(db, record).items():
        lines.append(f"Навык {name} вернётся к редакции {version}. Состояние включения сохранится.")
    for revision in record["revisions"]:
        key, kind, stamp, body = db.execute(
            "SELECT name,kind,datetime(written,'unixepoch'),body FROM memories WHERE id=?",
            (revision,),
        ).fetchone()
        lines.append(
            f"memo:{revision} · {key} · {kind} · {stamp} UTC · {body.partition(chr(10))[0][:60]!r}"
        )
    lines += rollback(db, record["revisions"])
    if left := unchecked(db, record):
        lines.append("Не удалены, проверьте:")
        lines += left
    if record["files"]:
        lines.append("Удаляются и рабочие Markdown-файлы этих заметок, включая правки без импорта.")
    token = sha256(text([record, lines]).encode()).hexdigest()[:16]
    if not confirmation:
        lines.append(f"Сверьте список. Для удаления повторите с --confirm {token}")
        return "\n".join(lines)
    if token != confirmation:
        raise RuntimeError("Состав удаления изменился. Получите новый список без --confirm.")
    root = directory(path)
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_mode & 0o077:
        raise RuntimeError("Нужен приватный журнал удалений")
    data = text(record).encode()
    if len(data) > 10_000_000:
        raise RuntimeError("Слишком большой объём удаления")
    atomic_write(root / f"{record['sequence']}.json", data)
    apply(db, path, record)
    return f"Локальные записи очищены. Сохраните журнал удалений отдельно от резервной копии. Граница {record['sequence']}."

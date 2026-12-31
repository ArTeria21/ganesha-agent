"""Порядок добавочных миграций совпадает с PRAGMA user_version."""

MIGRATIONS = (
    """
CREATE TABLE inbox (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    route TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    received INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE(source,external_id)
);
CREATE INDEX pending ON inbox(status,route,id);
CREATE TABLE offsets (source TEXT PRIMARY KEY, position INTEGER NOT NULL);
""",
    """
ALTER TABLE inbox ADD COLUMN session INTEGER NOT NULL DEFAULT 0;
ALTER TABLE inbox ADD COLUMN answer TEXT;
ALTER TABLE inbox ADD COLUMN stop TEXT;
ALTER TABLE inbox ADD COLUMN task INTEGER REFERENCES inbox;
UPDATE inbox SET task=id;
CREATE INDEX task_jobs ON inbox(task,id);
CREATE UNIQUE INDEX one_per_route ON inbox(route) WHERE status='running';
CREATE INDEX history ON inbox(route,session,id);
CREATE TABLE turns (
    id INTEGER PRIMARY KEY,
    job INTEGER NOT NULL REFERENCES inbox,
    model TEXT NOT NULL,
    response BLOB NOT NULL,
    digest TEXT NOT NULL,
    provider_id TEXT,
    replayed INTEGER NOT NULL DEFAULT 0,
    interrupted INTEGER NOT NULL DEFAULT 0,
    consumed INTEGER REFERENCES turns,
    problem TEXT
);
CREATE UNIQUE INDEX replies ON turns(job,model,provider_id) WHERE problem IS NULL;
CREATE INDEX job_turns ON turns(job,id);
CREATE INDEX receipts ON turns(model,consumed) WHERE consumed IS NOT NULL;
CREATE TABLE calls (
    turn INTEGER NOT NULL REFERENCES turns,
    ordinal INTEGER NOT NULL,
    call_id TEXT NOT NULL,
    name TEXT NOT NULL,
    effect TEXT NOT NULL,
    state TEXT NOT NULL,
    result TEXT,
    action TEXT,
    resolution TEXT,
    PRIMARY KEY(turn,ordinal),
    UNIQUE(turn,call_id)
);
CREATE INDEX call_ids ON calls(call_id);
CREATE INDEX action_keys ON calls(action) WHERE action IS NOT NULL;
CREATE TABLE outbox (
    job INTEGER NOT NULL REFERENCES inbox,
    part INTEGER NOT NULL,
    route TEXT NOT NULL,
    body TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    message_id TEXT,
    PRIMARY KEY(job,part)
);
""",
    """
ALTER TABLE inbox ADD COLUMN generation INTEGER NOT NULL DEFAULT 0;
ALTER TABLE outbox ADD COLUMN retry_at REAL NOT NULL DEFAULT 0;
ALTER TABLE outbox ADD COLUMN kind TEXT NOT NULL DEFAULT 'text';
ALTER TABLE outbox ADD COLUMN error TEXT;
CREATE INDEX deliveries ON outbox(route,job,part) WHERE state IN ('pending','sending');
CREATE UNIQUE INDEX sent_messages ON outbox(route,message_id) WHERE message_id IS NOT NULL;
CREATE TABLE telegram (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    bot INTEGER NOT NULL,
    owner INTEGER NOT NULL,
    paired_message INTEGER NOT NULL,
    received INTEGER NOT NULL
);
CREATE TABLE routes (
    route TEXT PRIMARY KEY,
    session INTEGER NOT NULL,
    generation INTEGER NOT NULL,
    menu INTEGER REFERENCES inbox,
    choices TEXT
);
""",
    """
ALTER TABLE calls ADD COLUMN target TEXT;
ALTER TABLE calls ADD COLUMN requested TEXT;
ALTER TABLE outbox ADD COLUMN file_id TEXT;
ALTER TABLE outbox ADD COLUMN markup TEXT;
""",
    """
ALTER TABLE calls ADD COLUMN reused INTEGER NOT NULL DEFAULT 0;
CREATE INDEX active_cards ON outbox(route,job)
    WHERE kind='progress' AND state IN ('sent','pending') OR kind='summary' AND state='pending';
CREATE TABLE preferences (
    profile TEXT PRIMARY KEY,
    model TEXT NOT NULL
);
CREATE TABLE catalogs (
    provider TEXT PRIMARY KEY,
    updated INTEGER,
    error TEXT,
    denied INTEGER NOT NULL DEFAULT 0,
    requested INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE models (
    provider TEXT NOT NULL REFERENCES catalogs,
    model TEXT NOT NULL,
    operation TEXT NOT NULL,
    details TEXT NOT NULL,
    PRIMARY KEY(provider,model,operation)
);
CREATE TABLE probes (
    model TEXT NOT NULL,
    operation TEXT NOT NULL,
    checked INTEGER NOT NULL DEFAULT (unixepoch()),
    PRIMARY KEY(model,operation)
);
CREATE TABLE costs (
    id INTEGER PRIMARY KEY,
    job INTEGER REFERENCES inbox,
    profile TEXT NOT NULL,
    model TEXT NOT NULL,
    started INTEGER NOT NULL DEFAULT (unixepoch()),
    state TEXT NOT NULL DEFAULT 'reserved',
    ceiling INTEGER,
    amount INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    error TEXT
);
CREATE INDEX recent_costs ON costs(profile,started);
CREATE INDEX tested_models ON costs(model,state,id);
""",
    """
CREATE TABLE media (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    kind TEXT NOT NULL,
    file_id TEXT NOT NULL,
    name TEXT,
    size INTEGER,
    album TEXT,
    mode TEXT,
    artifact TEXT,
    mime TEXT,
    seconds REAL,
    charge INTEGER REFERENCES costs,
    transcript TEXT,
    note TEXT,
    heard INTEGER REFERENCES turns
);
""",
    """
CREATE TABLE web (
    id INTEGER PRIMARY KEY,
    job INTEGER REFERENCES inbox,
    turn INTEGER,
    ordinal INTEGER,
    operation TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    sent_keys TEXT NOT NULL,
    started INTEGER NOT NULL DEFAULT (unixepoch()),
    state TEXT NOT NULL DEFAULT 'started',
    charge INTEGER REFERENCES costs,
    usage TEXT,
    refs TEXT,
    found INTEGER,
    error TEXT,
    FOREIGN KEY(turn,ordinal) REFERENCES calls
);
CREATE INDEX web_calls ON web(job,turn,ordinal,fingerprint);
CREATE TABLE sources (
    id INTEGER PRIMARY KEY,
    request INTEGER NOT NULL REFERENCES web,
    cache_key TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX source_versions ON sources(cache_key,request);
CREATE TABLE research (
    task INTEGER NOT NULL REFERENCES inbox,
    name TEXT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY(task,name)
);
""",
    """
CREATE TABLE memory_state (
    installation TEXT PRIMARY KEY,
    erased INTEGER NOT NULL DEFAULT 0,
    erased_source INTEGER NOT NULL DEFAULT 0,
    exported INTEGER NOT NULL DEFAULT 0
);
INSERT INTO memory_state(installation) VALUES (lower(hex(randomblob(16))));
CREATE TABLE memories (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    previous INTEGER REFERENCES memories,
    author TEXT NOT NULL,
    job INTEGER REFERENCES inbox,
    written INTEGER NOT NULL DEFAULT (unixepoch()),
    happened TEXT,
    body TEXT NOT NULL,
    cue TEXT NOT NULL,
    refs TEXT NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0,
    room TEXT
);
CREATE INDEX memory_versions ON memories(name,id);
CREATE TABLE judgements (
    id INTEGER PRIMARY KEY,
    revision INTEGER NOT NULL REFERENCES memories,
    job INTEGER NOT NULL REFERENCES inbox,
    written INTEGER NOT NULL DEFAULT (unixepoch()),
    decision TEXT NOT NULL
);
CREATE INDEX latest_judgement ON judgements(revision,id);
CREATE VIEW current_memory AS
SELECT m.*,
    (SELECT decision FROM judgements j WHERE j.revision=m.id
        AND decision IN ('accept','withdraw') ORDER BY j.id DESC LIMIT 1) AS verdict,
    (SELECT decision FROM judgements j WHERE j.revision=m.id
        AND decision IN ('show','hide') ORDER BY j.id DESC LIMIT 1) AS display
FROM memories m WHERE m.kind!='deleted'
    AND m.id=(SELECT max(id) FROM memories WHERE name=m.name);

CREATE VIRTUAL TABLE history_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE knowledge_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE artifacts_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE unindexed (job INTEGER PRIMARY KEY REFERENCES inbox);
INSERT INTO unindexed SELECT id FROM inbox WHERE actor!='control';
CREATE TRIGGER index_input AFTER INSERT ON inbox WHEN new.actor!='control' BEGIN
    INSERT OR IGNORE INTO unindexed VALUES(new.id);
END;
CREATE TRIGGER index_answer AFTER UPDATE OF answer,status ON inbox WHEN new.actor!='control' BEGIN
    INSERT OR IGNORE INTO unindexed VALUES(new.id);
END;
CREATE TRIGGER index_upload AFTER INSERT ON media BEGIN
    INSERT OR IGNORE INTO unindexed VALUES(new.job);
END;
CREATE TRIGGER index_delivery AFTER INSERT ON outbox WHEN new.kind='document' BEGIN
    INSERT OR IGNORE INTO unindexed VALUES(new.job);
END;
CREATE TRIGGER index_note AFTER UPDATE ON media BEGIN
    INSERT OR IGNORE INTO unindexed VALUES(new.job);
END;
CREATE TRIGGER index_source AFTER INSERT ON sources BEGIN
    INSERT OR IGNORE INTO unindexed SELECT job FROM web WHERE id=new.request AND job IS NOT NULL;
END;
CREATE TRIGGER index_memory AFTER INSERT ON memories BEGIN
    INSERT INTO knowledge_fts(rowid,body) VALUES(new.id,
        replace(replace(new.name||char(10)||new.body||char(10)||new.cue,'ё','е'),'Ё','Е'));
END;
""",
    """
CREATE TABLE context_views (
    id INTEGER PRIMARY KEY,
    job INTEGER NOT NULL REFERENCES inbox,
    model TEXT NOT NULL,
    preferred TEXT NOT NULL,
    mode TEXT NOT NULL,
    reason TEXT NOT NULL,
    metrics TEXT NOT NULL,
    forms TEXT NOT NULL,
    groups_json TEXT NOT NULL,
    tools TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'sending',
    created INTEGER NOT NULL DEFAULT (unixepoch()),
    reply INTEGER UNIQUE REFERENCES turns,
    input_tokens INTEGER,
    output_tokens INTEGER
);
CREATE INDEX views_for_job ON context_views(job,id);
CREATE INDEX views_for_route ON context_views(model,id) WHERE state='done';
CREATE TABLE continuations (
    source INTEGER PRIMARY KEY REFERENCES turns,
    reply INTEGER NOT NULL REFERENCES turns,
    digest TEXT NOT NULL
);
""",
    """
ALTER TABLE outbox ADD COLUMN delivered REAL;
CREATE TABLE decisions (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    shown INTEGER NOT NULL UNIQUE REFERENCES inbox,
    kind TEXT NOT NULL,
    choice INTEGER NOT NULL,
    amount INTEGER NOT NULL,
    digest TEXT NOT NULL,
    expires REAL NOT NULL
);
CREATE TABLE actions (
    job INTEGER NOT NULL REFERENCES decisions,
    position INTEGER NOT NULL,
    turn INTEGER NOT NULL,
    ordinal INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,
    marker TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL DEFAULT 'ready',
    receipt TEXT,
    PRIMARY KEY(job, position),
    FOREIGN KEY(turn,ordinal) REFERENCES calls
);
""",
    """
CREATE TABLE package_checks (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    digest TEXT NOT NULL
);
CREATE TABLE skill_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    skill TEXT NOT NULL,
    job INTEGER NOT NULL UNIQUE REFERENCES inbox,
    parent INTEGER REFERENCES skill_versions ON DELETE SET NULL,
    created INTEGER NOT NULL DEFAULT (unixepoch()),
    origin TEXT NOT NULL,
    ref TEXT NOT NULL,
    digest TEXT NOT NULL,
    original TEXT NOT NULL,
    files TEXT NOT NULL,
    description TEXT NOT NULL,
    license TEXT NOT NULL,
    report TEXT NOT NULL
);
CREATE INDEX skill_history ON skill_versions(skill,id);
CREATE TABLE skills (
    skill TEXT PRIMARY KEY,
    version INTEGER NOT NULL REFERENCES skill_versions ON DELETE CASCADE,
    enabled INTEGER NOT NULL
);
CREATE TABLE skill_bindings (
    job INTEGER NOT NULL REFERENCES inbox,
    skill TEXT NOT NULL,
    version INTEGER REFERENCES skill_versions ON DELETE SET NULL,
    opened INTEGER NOT NULL DEFAULT 0,
    revoked INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (job,skill)
);
""",
    """
CREATE TABLE mcp_servers (
    server TEXT PRIMARY KEY,
    source INTEGER NOT NULL UNIQUE REFERENCES inbox,
    spec TEXT NOT NULL,
    enabled INTEGER NOT NULL
);
CREATE TABLE mcp_bindings (
    job INTEGER NOT NULL REFERENCES inbox,
    server TEXT NOT NULL,
    source INTEGER NOT NULL REFERENCES inbox,
    opened INTEGER NOT NULL DEFAULT 0,
    revoked INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (job,server)
);
""",
    """
CREATE TABLE coding (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    runner TEXT NOT NULL,
    model TEXT,
    folder TEXT NOT NULL,
    identity TEXT NOT NULL,
    instruction TEXT NOT NULL,
    seconds INTEGER NOT NULL,
    previous INTEGER REFERENCES inbox,
    state TEXT NOT NULL DEFAULT 'queued',
    stop INTEGER NOT NULL DEFAULT 0,
    version TEXT,
    pid INTEGER,
    thread TEXT,
    turn TEXT,
    session_file TEXT,
    baseline BLOB,
    fingerprint TEXT,
    changes TEXT,
    events TEXT NOT NULL DEFAULT '[]',
    answer TEXT,
    exit_code INTEGER,
    stamp INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE UNIQUE INDEX coding_project ON coding(identity)
    WHERE state IN ('queued','preparing','starting','running','check');
CREATE TABLE coding_notes (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    run INTEGER NOT NULL REFERENCES coding ON DELETE CASCADE,
    kind TEXT NOT NULL,
    packet TEXT,
    reply INTEGER REFERENCES inbox,
    used INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX coding_replies ON coding_notes(run,used,reply);
""",
    """
CREATE TABLE delegations (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    root INTEGER NOT NULL REFERENCES inbox,
    peer TEXT NOT NULL,
    binding TEXT NOT NULL,
    remote TEXT,
    context TEXT,
    method TEXT,
    message_id TEXT,
    state TEXT,
    result TEXT
);
CREATE INDEX delegated ON delegations(root,job);
CREATE TABLE peer_inputs (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    remote TEXT NOT NULL,
    context TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    waiting INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX peer_tasks ON peer_inputs(remote,job);
""",
    """
CREATE TABLE plans (
    id INTEGER PRIMARY KEY,
    revision INTEGER NOT NULL DEFAULT 1,
    title TEXT NOT NULL,
    kind TEXT NOT NULL,
    body TEXT NOT NULL,
    rule TEXT NOT NULL,
    zone TEXT NOT NULL,
    route TEXT NOT NULL,
    next_at INTEGER,
    state TEXT NOT NULL DEFAULT 'on',
    template TEXT UNIQUE
);
CREATE TABLE plan_inputs (
    plan INTEGER NOT NULL REFERENCES plans,
    job INTEGER NOT NULL REFERENCES inbox,
    PRIMARY KEY(plan,job)
);
CREATE TABLE runs (
    job INTEGER PRIMARY KEY REFERENCES inbox,
    plan INTEGER NOT NULL REFERENCES plans,
    revision INTEGER NOT NULL,
    due INTEGER NOT NULL,
    manual INTEGER REFERENCES inbox,
    started INTEGER,
    ended INTEGER,
    attempts INTEGER NOT NULL DEFAULT 0,
    retry_at INTEGER NOT NULL DEFAULT 0,
    outcome TEXT,
    alert_profile TEXT UNIQUE
);
CREATE UNIQUE INDEX one_run ON runs(plan) WHERE ended IS NULL;
CREATE UNIQUE INDEX one_slot ON runs(plan,revision,due) WHERE manual IS NULL;
CREATE INDEX run_history ON runs(plan,job);
""",
    """
ALTER TABLE plans ADD COLUMN cursor INTEGER NOT NULL DEFAULT 0;
ALTER TABLE runs ADD COLUMN frontier INTEGER;
ALTER TABLE runs ADD COLUMN note TEXT;
CREATE TABLE activity (
    seq INTEGER PRIMARY KEY,
    job INTEGER NOT NULL UNIQUE REFERENCES inbox
);
INSERT INTO activity(job) SELECT id FROM inbox
    WHERE status NOT IN ('queued','running','forgotten')
    AND (actor='owner' OR (actor='control' AND json_extract(payload,'$.text')='/new'))
    ORDER BY id;
CREATE TABLE findings (
    id INTEGER PRIMARY KEY,
    job INTEGER NOT NULL REFERENCES runs,
    subject TEXT NOT NULL,
    facts TEXT NOT NULL,
    sources TEXT NOT NULL,
    body TEXT NOT NULL,
    expires INTEGER,
    venue TEXT,
    UNIQUE(job,subject)
);
CREATE INDEX finding_history ON findings(subject,id);
ALTER TABLE outbox ADD COLUMN attempted REAL;
ALTER TABLE outbox ADD COLUMN finding INTEGER REFERENCES findings ON DELETE SET NULL;
CREATE INDEX publication ON outbox(finding) WHERE finding IS NOT NULL;
CREATE TRIGGER index_publication AFTER UPDATE OF state ON outbox
    WHEN new.finding IS NOT NULL AND new.state IN ('sent','verified') BEGIN
    INSERT OR IGNORE INTO unindexed VALUES(new.job);
END;
""",
    """
ALTER TABLE coding ADD COLUMN experiment TEXT;
ALTER TABLE coding ADD COLUMN candidate TEXT;
DROP INDEX coding_project;
CREATE UNIQUE INDEX coding_project ON coding(identity)
    WHERE state IN ('queued','preparing','starting','running','verifying','check');
""",
    """
-- NULL — мастер не создавал тему, 0 — запрос начат, но нет квитанции.
ALTER TABLE telegram ADD COLUMN findings_topic INTEGER CHECK(findings_topic>=0);
""",
    """
CREATE INDEX owner_contact ON inbox(coalesce(json_extract(payload,'$.sent_at'),received),id)
    WHERE actor='owner' AND status!='forgotten' AND source NOT IN ('timer','background');
CREATE INDEX published_time ON outbox(coalesce(delivered,attempted),job)
    WHERE finding IS NOT NULL AND kind IN ('text','plain') AND state IN ('sent','verified');
CREATE INDEX unknown_time ON outbox(attempted,job)
    WHERE finding IS NOT NULL AND kind IN ('text','plain') AND state='unknown';
CREATE INDEX wake_ideas ON memories(id)
    WHERE name GLOB 'knowledge/intent-*' AND kind='knowledge' AND room IS NULL
    AND archived=0 AND cue IN ('decision','promise','hypothesis','joint');
CREATE INDEX open_plans ON plans(id) WHERE state IN ('on','paused') AND kind!='wake';
""",
)
VERSION = len(MIGRATIONS)

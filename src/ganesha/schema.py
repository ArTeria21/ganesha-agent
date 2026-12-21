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
)
VERSION = len(MIGRATIONS)

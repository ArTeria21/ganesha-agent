"""Два выбора владельца. Смена действует со следующего запроса во всех темах."""

import re
import sqlite3

from .config import Settings
from .costs import Unavailable, describe

PROVIDERS = ("openai-codex", "openai", "openrouter", "anthropic", "google")


def split_model(route: str) -> tuple[str, str]:
    provider, _, name = route.partition(":")
    if (
        provider not in PROVIDERS
        or not re.fullmatch(r"~?[a-zA-Z0-9][a-zA-Z0-9_.:/@+~-]{0,255}", name)
        or ".." in name
    ):
        raise Unavailable("Укажите провайдера и ID модели, например openai-codex:gpt-6.3-astra.")
    return provider, name


def selected(db: sqlite3.Connection, settings: Settings, profile: str) -> str:
    row = db.execute("SELECT model FROM preferences WHERE profile=?", (profile,)).fetchone()
    if row:
        return str(row[0])
    return settings.model if profile == "chat" else settings.background_model or ""


def payment(route: str) -> str:
    return "подписка" if route.startswith("openai-codex:") else "платный API"


def check_profile(db: sqlite3.Connection, settings: Settings, provider: str) -> None:
    if provider != "openai-codex":
        try:
            settings.api_key(provider)
        except ValueError as exc:
            raise Unavailable(str(exc)) from None
        if db.execute("SELECT 1 FROM catalogs WHERE provider=? AND denied", (provider,)).fetchone():
            raise Unavailable("Доступ отклонён. Проверьте ключ и обновите каталог.")


def available(db: sqlite3.Connection, settings: Settings, route: str) -> tuple[str, str]:
    provider, name = split_model(route)
    if provider == "openrouter" and "/" not in name:
        raise Unavailable(
            "Для OpenRouter нужен полный ID с провайдером, например openrouter:openai/gpt-6.3-astra."
        )
    check_profile(db, settings, provider)
    known = db.execute(
        """SELECT count(*),sum(operation IN ('chat','unknown')),max(CASE WHEN operation='chat' THEN json_extract(details,'$.visible') END) FROM models WHERE provider=? AND model=?""",
        (provider, name),
    ).fetchone()
    if known[0] and not known[1]:
        raise Unavailable("Модель из каталога не поддерживает диалог.")
    if provider == "openrouter" and known[2] == 0:
        raise Unavailable("Модель недоступна с этим ключом OpenRouter.")
    return provider, name


def catalog_text(db: sqlite3.Connection, query: str, limit: int = 15) -> str:
    rows = db.execute(
        """SELECT m.provider||':'||m.model AS route,m.operation,c.denied,
                  json_extract(m.details,'$.visible') AS visible,
                  (SELECT checked FROM probes WHERE model=m.provider||':'||m.model AND operation=CASE WHEN m.operation='unknown' THEN 'chat' ELSE m.operation END) AS tested
           FROM models m JOIN catalogs c USING(provider)
           WHERE instr(lower(m.provider||':'||m.model),lower(?))>0
           ORDER BY tested DESC,visible DESC,provider,model LIMIT ?""",
        (query, limit + 1),
    ).fetchall()
    if not rows:
        return "Совпадений нет. Обновите каталог или укажите ID вручную."
    result = []
    for r in rows[:limit]:
        state = (
            "нет доступа"
            if r["denied"] or r["visible"] == 0
            else "проба прошла"
            if r["tested"]
            else "кандидат"
        )
        operation = r["operation"]
        if operation == "unknown":
            operation = "chat" if r["tested"] else "назначение неизвестно"
        result.append(f"{r['route']} · {operation} · {payment(r['route'])} · {state}")
    if len(rows) > limit:
        result.append("Уточните фильтр через /model list слово.")
    return "\n".join(result)


def model_menu(db: sqlite3.Connection, settings: Settings, args: str) -> str:
    words = args.split()
    if not words:
        lines = []
        for key, title in (("chat", "Беседа"), ("background", "Фон")):
            current = selected(db, settings, key)
            lines.append(
                f"{title} · {current} · {payment(current)}" if current else f"{title} выключен"
            )
        for r in db.execute(
            "SELECT *,datetime(updated,'unixepoch') as stamp FROM catalogs ORDER BY provider"
        ):
            lines.append(
                f"{r['provider']} · {r['stamp'] or 'нет снимка'} UTC · {r['error'] or 'обновлён'}"
            )
        lines.extend(
            [
                "/model list [фильтр] · /model refresh · /model usage",
                "/model context [max|low|nano] · размер контекста",
                "/model провайдер:модель — выбрать для разговора",
                "/model фон провайдер:модель — для фона, off выключает",
                "Для API этот выбор разрешает платные запросы и передачу контекста выбранному поставщику. Фон ограничен бюджетом.",
            ]
        )
        return "\n".join(lines)
    if words[0] == "context":
        if len(words) == 2 and words[1] in ("max", "low", "nano"):
            db.execute(
                """INSERT INTO preferences VALUES('context',?)
                ON CONFLICT(profile) DO UPDATE SET model=excluded.model""",
                (words[1],),
            )
        elif len(words) != 1:
            return "Для выбора укажите /model context max, low или nano."
        row = db.execute("SELECT model FROM preferences WHERE profile='context'").fetchone()
        answer = f"Выбран режим {row[0] if row else 'max'}. Действует со следующего запроса."
        last = db.execute("""SELECT job,model,mode,reason,state,input_tokens,output_tokens,
                      json_extract(metrics,'$.estimate'),json_extract(metrics,'$.reserve'),json_array_length(forms)
                      FROM context_views ORDER BY id DESC LIMIT 1""").fetchone()
        if last:
            job, model, mode, why, state, used, generated, estimate, reserve, changed = last
            answer += f"\nЗадание {job} · {model} · {mode} ({why}) · {state}\nВход ≈ {estimate}, резерв {reserve}, замен {changed}."
            if used:
                answer += f" Получено от модели {used}/{generated} токенов."
        return answer
    if words[0] == "list":
        return catalog_text(db, " ".join(words[1:]))
    if words == ["usage"]:
        return describe(db)
    if words == ["refresh"]:
        db.executemany(
            """INSERT INTO catalogs(provider,requested) VALUES (?,1)
                 ON CONFLICT(provider) DO UPDATE SET requested=1""",
            [(p,) for p in PROVIDERS],
        )
        return "Запрошено обновление каталогов. Результат в /model."
    profile = "chat"
    if words[0] in ("фон", "background"):
        profile = "background"
        words.pop(0)
    if len(words) != 1:
        return "Примеры выбора — в /model."
    route = words[0]
    if profile == "background" and route == "off":
        route = ""
    else:
        try:
            available(db, settings, route)
        except Unavailable as e:
            return str(e)
    db.execute(
        """INSERT INTO preferences VALUES (?,?)
        ON CONFLICT(profile) DO UPDATE SET model=excluded.model""",
        (profile, route),
    )
    if profile == "background" and route:
        db.execute("UPDATE runs SET retry_at=0 WHERE outcome='budget' AND ended IS NULL")
    if not route:
        return "Модель фона выключена."
    title = "Фон" if profile == "background" else "Беседа"
    text = f"{title} · {route} · {payment(route)}. Выбор действует со следующего запроса."
    if (
        profile == "background"
        and not route.startswith("openai-codex:")
        and (settings.background_budget_usd <= 0 or route not in settings.tariffs)
    ):
        text += " Платный фон заблокирован до настройки бюджета и тарифа."
    return text

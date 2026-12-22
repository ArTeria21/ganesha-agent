"""Деньги в целых миллионных долях USD. Резерв до запроса, сверка после."""

import sqlite3
from decimal import ROUND_CEILING, Decimal

from genai_prices import calc_price
from pydantic_ai.messages import ModelResponse

from .config import Settings, Tariff

UNIT = 1_000_000


class Unavailable(RuntimeError):
    """Диагноз для владельца без исходных исключений и секретов провайдера."""


class Budget(Unavailable):
    """Резерв отклонён до обращения к провайдеру."""


def micros(dollars: Decimal) -> int:
    if dollars < 0 or not dollars.is_finite():
        raise ValueError("Некорректная стоимость")
    return int((dollars * UNIT).to_integral_value(rounding=ROUND_CEILING))


def price(tariff: Tariff, incoming: int, outgoing: int) -> int:
    return micros(tariff.request + (incoming * tariff.input + outgoing * tariff.output) / UNIT)


def reserve(
    db: sqlite3.Connection,
    settings: Settings,
    job: int | None,
    profile: str,
    model: str,
    *,
    upper: int | None = None,
) -> int:
    if profile not in ("live", "chat", "background"):
        raise Unavailable("Неизвестный профиль расходов.")
    if profile == "live" and model not in {m.strip() for m in settings.live_tests.split(",")}:
        raise Unavailable("Для этой пробы нет разрешения в GANESHA_LIVE_TESTS.")
    if profile == "background" and job is not None:
        # В том числе при продолжении оплачиваемого шага внутри research_python.
        from .routing import selected

        route = selected(db, settings, profile)
        if not route or (not model.startswith("parallel:") and model != route):
            raise Unavailable("Модель фона выключена или изменилась.")
    subscription = model.startswith("openai-codex:")
    if subscription:
        upper = 0
    elif upper is None and (rates := settings.tariffs.get(model)):
        # Берём верхнюю цену всего входного окна и разрешённого вывода, включая кэш.
        upper = price(rates, rates.context, settings.max_tokens)
    if not subscription and profile in ("background", "live"):
        if upper is None or upper <= 0:
            raise Unavailable(
                "Нет подтверждённой верхней границы стоимости. Проверьте GANESHA_TARIFFS."
            )
        limit = (
            settings.background_budget_usd if profile == "background" else settings.live_budget_usd
        )
        spent, pending = db.execute(
            """SELECT coalesce(sum(coalesce(amount,ceiling)),0),
                      count(*) FILTER(WHERE amount IS NULL AND ceiling IS NULL)
                 FROM costs WHERE profile=? AND
                 (profile='live' OR started>unixepoch()-86400 OR state IN ('reserved','unknown'))""",
            (profile,),
        ).fetchone()
        if pending or spent + upper > int(limit * UNIT):
            raise Budget("Не хватает лимита расходов с учётом уже зарезервированных запросов.")
    result = db.execute(
        "INSERT INTO costs(job,profile,model,ceiling) VALUES (?,?,?,?)",
        (job, profile, model, upper),
    ).lastrowid
    assert result is not None
    return result


def settle_cost(
    db: sqlite3.Connection,
    number: int,
    state: str,
    amount: int | None,
    incoming: int | None = None,
    outgoing: int | None = None,
    error: str | None = None,
) -> None:
    db.execute(
        """UPDATE costs SET state=?, amount=?,input_tokens=?,output_tokens=?,error=?
           WHERE id=? AND state='reserved'""",
        (state, amount, incoming, outgoing, error, number),
    )


def account(
    db: sqlite3.Connection, settings: Settings, number: int, model: str, response: ModelResponse
) -> None:
    provider, _, name = model.partition(":")
    usage = response.usage
    incoming, outgoing = usage.input_tokens, usage.output_tokens
    details = response.provider_details or {}
    amount = None
    state = "unpriced"
    if provider == "openai-codex":
        state, amount = "subscription", 0
    elif (
        provider == "openrouter"
        and details.get("is_byok")
        and (details.get("upstream_inference_cost") is None or usage.cost is None)
    ):
        # Без суммы счёта поставщика известна только комиссия OpenRouter.
        state = "unknown"
    elif provider == "openrouter" and usage.cost is not None:
        state, amount = "billed", micros(usage.cost)
    elif incoming > 0 and outgoing > 0:
        if model in settings.tariffs:
            amount = price(settings.tariffs[model], incoming, outgoing)
        else:
            try:
                amount = micros(calc_price(usage, name, provider_id=provider).total_price)
            except (LookupError, ValueError):
                pass
        if amount is not None:
            state = "estimated"
    settle_cost(db, number, state, amount, incoming, outgoing)


def describe(db: sqlite3.Connection) -> str:
    lines = ["Расход за 24 часа · USD"]
    for row in db.execute(
        """SELECT profile,model,sum(input_tokens),sum(output_tokens),sum(amount),
           count(*) FILTER(WHERE state='unpriced'),count(*) FILTER(WHERE state IN ('reserved','unknown')),
           sum(ceiling) FILTER(WHERE state IN ('reserved','unknown'))
           FROM costs WHERE started>unixepoch()-86400 OR state IN ('reserved','unknown')
           GROUP BY profile,model ORDER BY max(id) DESC"""
    ):
        profile, model, incoming, outgoing, amount, missing, waiting, held = row
        total = "подписка" if model.startswith("openai-codex:") else f"≈ {(amount or 0) / UNIT:.6f}"
        line = f"{profile} · {model} · {incoming or 0}/{outgoing or 0} токенов · {total}"
        if waiting:
            line += f" · без подтверждения {waiting}, резерв {(held or 0) / UNIT:.6f}"
        if missing:
            line += f" · без цены {missing}"
        lines.append(line)
    for row in db.execute(
        "SELECT id,model,state FROM costs WHERE state IN ('unknown','unpriced','reserved') ORDER BY id DESC LIMIT 10"
    ):
        lines.append(f"Сверка №{row[0]} · {row[1]} · {row[2]}")
    return "\n".join(lines) if len(lines) > 1 else "Запросов за сутки нет."


def reconcile(db: sqlite3.Connection, number: int, amount: Decimal) -> None:
    if not db.execute(
        """UPDATE costs SET state='verified',amount=?,error=NULL WHERE id=?
                      AND state IN ('unknown','unpriced','reserved')""",
        (micros(amount), number),
    ).rowcount:
        raise Unavailable("Нет запроса, требующего сверки.")

"""Диктовка OpenAI и генерация OpenRouter. Один запрос без скрытых повторов."""

import asyncio
import base64
import sqlite3
from decimal import Decimal
from typing import Any

import httpx2
from openai import AsyncOpenAI
from pydantic import Field

from . import tracing
from .artifacts import Artifact, prepare
from .catalog import OPENROUTER
from .costs import Unavailable, micros, price, reserve, settle_cost
from .direct import explain, isolate
from .media_codec import inspect_media
from .routing import check_profile, split_model
from .tools import Context, Rejected, Tool, ToolFailure
from .work import active


def transport() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(trust_env=False, timeout=180, follow_redirects=False)


async def transcribe(ctx: Context, job: int, mime: str, file: Artifact) -> str:
    settings = ctx.settings
    model = "openai:" + settings.stt_model
    if not settings.openai_api_key:
        raise Unavailable("Для распознавания нужен отдельный OPENAI_API_KEY.")
    data = await asyncio.to_thread(file.load, ctx.store.path.parent)

    def start(db: sqlite3.Connection) -> int:
        if not active(db, ctx.job):
            raise Unavailable("Задание отменено.")
        check_profile(db, settings, "openai")
        number = reserve(db, settings, ctx.job, "chat", model)
        db.execute("UPDATE media SET charge=? WHERE job=?", (number, job))
        return number

    number = await ctx.store.run(start)
    tracing.bill(ctx.store, number)
    tracing.sent()
    try:
        async with transport() as client:
            api = isolate(
                AsyncOpenAI(
                    api_key=settings.api_key("openai"),
                    http_client=client,
                    max_retries=0,
                    base_url="https://api.openai.com/v1",
                )
            )
            ext = "mp3" if mime == "audio/mpeg" else mime.split("/")[1]
            response = await api.audio.transcriptions.create(
                model=settings.stt_model, file=("voice." + ext, data, mime)
            )
        text = response.text.strip()
        usage = response.usage
        incoming = outgoing = amount = None
        if usage and usage.type == "tokens":
            incoming, outgoing = usage.input_tokens, usage.output_tokens
            if rates := settings.tariffs.get(model):
                amount = price(rates, incoming, outgoing)
        elif usage and usage.type == "duration" and settings.stt_model == "gpt-transcribe":
            # OpenAI, 21.12.2026, цена за минуту. Берём длительность из квитанции.
            amount = micros(Decimal(str(usage.seconds)) * Decimal("0.0045") / 60)
    except (Exception, asyncio.CancelledError) as exc:
        denied = getattr(exc, "status_code", None) in (400, 401, 403, 404, 413, 422, 429)
        await ctx.store.run(
            lambda db: settle_cost(
                db,
                number,
                "rejected" if denied else "unknown",
                0 if denied else None,
                error="Сбой распознавания",
            )
        )
        if isinstance(exc, asyncio.CancelledError):
            raise
        warning = "" if denied else " Повтор может быть платным."
        raise Unavailable("Не удалось распознать речь. " + explain(exc) + warning) from None

    def save(db: sqlite3.Connection) -> None:
        settle_cost(
            db,
            number,
            "estimated" if amount is not None else "unpriced",
            amount,
            incoming,
            outgoing,
        )
        if text:
            db.execute("UPDATE media SET transcript=? WHERE job=?", (text, job))
            # Отдельная квитанция. Ошибка показа расшифровки не отменяет сам ответ.
            preview = text if len(text) <= 1800 else text[:1800] + "…"
            db.execute(
                """INSERT INTO outbox(job,part,route,kind,body)
                          VALUES (?,-1,?,'transcript',?)""",
                (job, ctx.message.route, "🎙 " + preview),
            )

    await ctx.store.run(save)
    if not text:
        raise Unavailable("Не удалось разобрать речь на записи.")
    return text


def image_cost(db: sqlite3.Connection, number: int, usage: dict[str, Any]) -> None:
    amount = None
    state = "unpriced"
    if usage.get("cost") is not None:
        cost = Decimal(str(usage["cost"]))
        if usage.get("is_byok"):
            upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
            if upstream is None:
                settle_cost(db, number, "unknown", None)
                return
            cost += Decimal(str(upstream))
        amount = micros(cost)
        state = "billed"
    settle_cost(
        db, number, state, amount, usage.get("prompt_tokens"), usage.get("completion_tokens")
    )


class GenerateImage(Tool):
    """По явной просьбе владельца сгенерировать одно изображение платным API OpenRouter. Не передавай личные данные. После успешного ответа файл уйдёт владельцу автоматически."""

    name = "generate_image"
    serialize = False
    prompt: str = Field(min_length=1, max_length=16000)

    async def execute(self, ctx: Context) -> str:
        route = ctx.settings.image_model or ""
        try:
            provider, model = split_model(route)
            if provider != "openrouter" or "/" not in model or ctx.message.actor != "owner":
                raise Rejected("Нужен маршрут OpenRouter для изображений в чате владельца.")
            key = ctx.settings.api_key(provider)

            def start(db: sqlite3.Connection) -> int:
                check_profile(db, ctx.settings, provider)
                return reserve(db, ctx.settings, ctx.job, "chat", route)

            number = await ctx.store.run(start)
        except (Unavailable, ValueError) as exc:
            raise Rejected(str(exc)) from None
        async with tracing.observe("generate-image", "generation", model=route) as step:
            tracing.bill(ctx.store, number)
            tracing.sent()
            step.input = self.prompt
            result = await self.generate(ctx, number, model, key)
            step.output = result
            return result

    async def generate(self, ctx: Context, number: int, model: str, key: str) -> str:
        denied = False
        try:
            async with transport() as client:
                response = await client.post(
                    OPENROUTER + "/images",
                    headers={"Authorization": "Bearer " + key},
                    json={"model": model, "prompt": self.prompt},
                )
            denied = response.status_code in (400, 401, 403, 404, 413, 422, 429)
            response.raise_for_status()
            payload = await asyncio.to_thread(response.json)
            await ctx.store.run(lambda db: image_cost(db, number, payload.get("usage") or {}))
        except (Exception, asyncio.CancelledError):
            await ctx.store.run(
                lambda db: settle_cost(
                    db,
                    number,
                    "rejected" if denied else "unknown",
                    0 if denied else None,
                    error="Сбой генерации изображения",
                )
            )
            if denied:
                raise Rejected(
                    "OpenRouter отклонил запрос изображения. Проверьте модель, ключ и лимиты."
                ) from None
            raise
        try:
            (image,) = payload["data"]
            data = await asyncio.to_thread(base64.b64decode, image["b64_json"], validate=True)
            mime, _ = await inspect_media(data, "photo")
            if mime != image["media_type"]:
                raise ValueError
            file = await asyncio.to_thread(
                prepare, ctx.store.path.parent, f"Ganesha-{ctx.job}." + mime.split("/")[1], data
            )
        except (KeyError, ValueError, TypeError, OSError, Unavailable):
            raise ToolFailure(
                "Запрос выполнен, но сохранить изображение не удалось. Не повторяй оплату."
            ) from None
        return file.model_dump_json()

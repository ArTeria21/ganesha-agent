"""Parallel v1. Учитываем соответствие запрошенному URL, а не место в выдаче."""

import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from typing import Any, ClassVar, Literal

import httpx2
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import Settings
from .costs import Unavailable, micros
from .public_web import public_url

type Data = dict[str, Any]
MAX_TEXT = 250_000


class Query(BaseModel):
    domain_hint: ClassVar[str] = (
        "В include_domains и exclude_domains укажи домен или расширение без схемы, порта, ? и #. "
        "Например, example.org, *.example.org, .org или example.org/docs."
    )
    date_hint: ClassVar[str] = "Укажи существующую дату в формате YYYY-MM-DD, например 2024-02-29."
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        hide_input_in_errors=True,
        json_schema_extra={"description": domain_hint},
    )
    objective: str = Field(min_length=1, max_length=1500)
    search_queries: list[str] = Field(min_length=1, max_length=6)
    mode: Literal["fast", "basic", "advanced"] = "fast"
    max_results: int = Field(default=10, ge=1, le=20)
    preview_chars: int = Field(default=1500, ge=100, le=1500)
    include_domains: list[str] = Field(default_factory=list, max_length=20)
    exclude_domains: list[str] = Field(default_factory=list, max_length=20)
    after_date: str | None = Field(
        default=None, pattern=r"^\d{4}-\d\d-\d\d$", description=date_hint
    )
    location: str | None = Field(default=None, pattern=r"^[a-zA-Z]{2}$")
    fresh: bool = False

    @field_validator("include_domains", "exclude_domains")
    @classmethod
    def domains(cls, entries: list[str]) -> list[str]:
        # https://docs.parallel.ai/resources/source-policy
        # Проверяем имя отдельно от пути, не меняя регистр, звёздочки и границы пути.
        for entry in entries:
            host, slash, _ = entry.partition("/")
            extension = host.startswith(".")
            domain = host[1:] if extension else host.removeprefix("*.")
            if re.search(r"[\s\\?#\x00-\x1f\x7f]", entry) or (extension and slash):
                raise ValueError(cls.domain_hint)
            try:
                ascii_name = domain.encode("idna").decode("ascii").lower()
            except UnicodeError:
                raise ValueError(cls.domain_hint) from None
            labels = ascii_name.split(".")
            if (
                (not extension and len(labels) < 2)
                or len(ascii_name) > 253
                or labels[-1].isdigit()
                or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", s) for s in labels)
            ):
                raise ValueError(cls.domain_hint)
        return entries

    @field_validator("after_date")
    @classmethod
    def calendar_date(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                date.fromisoformat(value)
            except ValueError:
                raise ValueError(cls.date_hint) from None
        return value

    @field_validator("search_queries")
    @classmethod
    def queries(cls, queries: list[str]) -> list[str]:
        if any(not q.strip() or len(q) > 500 for q in queries):
            raise ValueError("Укажите короткие непустые запросы")
        return queries

    def preview(self, result: Data) -> Data:
        # Один запрос и одна версия источника при разной длине показа в модели и Monty.
        if self.preview_chars == 1500:
            return result
        items = []
        for item in result["items"]:
            snippet = item.get("excerpt", "")
            if len(snippet) > self.preview_chars:
                item = {**item, "excerpt": snippet[: self.preview_chars], "preview_only": True}
            items.append(item)
        return {**result, "items": items}

    def body(self) -> Data:
        settings: Data = {"max_results": self.max_results}
        if self.location:
            settings["location"] = self.location.lower()
        policy = {
            k: v
            for k, v in self.model_dump(
                include={"include_domains", "exclude_domains", "after_date"}
            ).items()
            if v
        }
        if policy:
            settings["source_policy"] = policy
        if self.fresh:
            settings["fetch_policy"] = freshness()
        return {
            "objective": self.objective,
            "search_queries": self.search_queries,
            "mode": self.mode,
            "max_chars_total": 12000,
            "advanced_settings": settings,
        }


class Pages(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    urls: list[str] = Field(min_length=1, max_length=20)
    objective: str | None = Field(default=None, min_length=1, max_length=1500)
    full_content: bool = True
    fresh: bool = False

    @field_validator("urls")
    @classmethod
    def check(cls, value: list[str]) -> list[str]:
        for url in value:
            public_url(url)
        return value

    def body(self) -> Data:
        settings: Data = {
            "full_content": {"max_chars_per_result": MAX_TEXT} if self.full_content else False
        }
        if self.fresh:
            settings["fetch_policy"] = freshness()
        args: Data = {
            "urls": self.urls,
            "mode": "fast",
            "max_chars_total": 16000,
            "advanced_settings": settings,
        }
        if self.objective:
            args["objective"] = self.objective
        return args


def freshness() -> Data:
    return {"max_age_seconds": 600, "disable_cache_fallback": True}


def ceiling(
    settings: Settings, operation: str, body: Data, *, returned: int | None = None
) -> int | None:
    """До ответа резервируем максимум, после оцениваем сырую выдачу до отбора."""
    rate = settings.parallel_rates.get(f"{operation}:{body['mode']}")
    if not rate or rate <= 0:
        return None
    # Нижние границы по публичным тарифам v1. Свои ставки могут быть выше.
    unit = Decimal("0.001")
    if operation == "extract":
        return micros(max(rate, unit) * len(body["urls"]))
    count = body["advanced_settings"]["max_results"] if returned is None else returned
    base = unit if body["mode"] == "fast" else Decimal("0.005")
    extra = max(settings.parallel_rates.get("search:extra", unit), unit)
    return micros(max(rate, base) + max(count - 10, 0) * extra)


def transport() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(trust_env=False, timeout=35, follow_redirects=False)


async def request(settings: Settings, operation: str, body: Data) -> Data:
    if not settings.parallel_api_key:
        raise Unavailable("Для поиска нужен PARALLEL_API_KEY.")
    if settings.parallel_region == "eu" and body["mode"] == "advanced":
        raise Unavailable("В регионе EU нет режима advanced. Выберите fast или basic.")
    domain = "eu" if settings.parallel_region == "eu" else "api"
    async with transport() as client:
        response = await client.post(
            f"https://{domain}.parallel.ai/v1/{operation}",
            json=body,
            headers={"x-api-key": settings.parallel_api_key.get_secret_value()},
        )
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("results"), list):
            raise TypeError("Неполный ответ Parallel")
        if (
            operation == "search"
            and len(result["results"]) > body["advanced_settings"]["max_results"]
        ):
            raise ValueError("Parallel превысил запрошенный размер выдачи")
        return result


def page(item: Data) -> Data:
    record: Data = {
        k: item.get(k)
        for k in ("url", "title", "publish_date", "acquired_at", "final_url", "full_content")
        if item.get(k)
    }
    public_url(record["url"])
    if record.get("final_url"):
        public_url(record["final_url"])
    excerpts = item.get("excerpts") or []
    if not isinstance(excerpts, list) or not all(isinstance(s, str) for s in excerpts):
        raise ValueError
    record["excerpts"] = excerpts
    if not record.get("full_content") and not excerpts:
        record["error"] = "Нет текста у источника"
    return record


def order(operation: str, body: Data, result: Data) -> list[Data]:
    if operation == "search":
        candidates = []
        for item in result["results"][: body["advanced_settings"]["max_results"]]:
            try:
                entry = page(item)
                entry.pop("full_content", None)
                if entry in candidates:
                    continue
            except (TypeError, KeyError, ValueError, AttributeError):
                entry = {"error": "Некорректный результат поиска"}
            candidates.append(entry)
        return candidates
    mapped: dict[str, list[Data]] = defaultdict(list)
    for item in result["results"]:
        if isinstance(item, dict) and item.get("url") in body["urls"]:
            try:
                mapped[item["url"]].append(page(item))
            except (TypeError, KeyError, ValueError):
                mapped[item["url"]].append({"url": item["url"], "error": "Недопустимый ответ"})
    for error in result["errors"]:
        if isinstance(error, dict) and error.get("url") in body["urls"]:
            kind = str(error.get("error_type", "failed"))
            mapped[error["url"]].append(
                {
                    "url": error["url"],
                    "error": kind if re.fullmatch(r"[\w.-]{1,60}", kind) else "Ошибка извлечения",
                    "status": error.get("http_status_code"),
                }
            )
    return [
        mapped[url][0]
        if len(mapped[url]) == 1
        else {
            "url": url,
            "error": "Неоднозначный ответ" if mapped[url] else "Нет результата для URL",
        }
        for url in body["urls"]
    ]

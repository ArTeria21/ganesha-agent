"""Публичные индексы научных работ. Один запрос к выбранному каталогу без ключей."""

import asyncio
import json
import re
from typing import Literal, Self
from urllib.parse import quote
from xml.etree import ElementTree as ET

import httpx2
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .costs import Unavailable
from .parallel import Data

INTERVAL = {"arxiv": 3, "crossref": 1}
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
ARXIV_REJECTED = "arXiv отклонил запрос. Проверьте поисковое выражение или ID."
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    ]
)
IDENTIFIER = r"(?:[0-9]{4}\.[0-9]{4,5}|[a-zA-Z][a-zA-Z.-]{0,40}/[0-9]{7})(?:v[1-9][0-9]{0,5})?"
DOI = re.compile(r"10\.[0-9]{4,9}/[^\s\\\x00-\x1f\x7f]{1,300}")


class PaperQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=400)
    provider: Literal["arxiv", "crossref"] = "arxiv"
    max_results: int = Field(default=5, ge=1, le=10)
    updates: bool = False
    fresh: bool = False

    @model_validator(mode="after")
    def check_updates(self) -> Self:
        if self.updates and (self.provider != "crossref" or not DOI.fullmatch(self.query)):
            raise ValueError("Для поиска исправлений нужны crossref и DOI вида 10.1234/abc")
        return self

    def body(self) -> Data:
        return self.model_dump()


def doi_path(doi: str) -> str:
    if not DOI.fullmatch(doi):
        raise ValueError
    prefix, suffix = doi.split("/", 1)
    if suffix in (".", ".."):
        raise ValueError
    return prefix + "/" + quote(suffix, safe="")


def arxiv_number(query: str) -> str | None:
    number = re.sub(r"(?i)^arxiv:\s*", "", query)
    return number if re.fullmatch(IDENTIFIER, number) else None


def arxiv_expression(query: str) -> str:
    unquoted = re.sub(r'"[^"]*"', " ", query)
    if re.search(r"\b(?:ti|au|abs|co|jr|cat|rn|id|all|submittedDate):", unquoted):
        return query
    expression: list[str] = []
    skipped = []
    operator = "AND"
    for term in re.findall(r'"[^"]*"|\w+(?:\.\w+)*[+#]*', query):
        if term in ("AND", "OR", "ANDNOT"):
            if "(" in unquoted or ")" in unquoted:
                raise Unavailable(
                    "Для групп в скобках укажите поля arXiv, например (all:x OR all:y) AND all:z."
                )
            operator = term
        elif not term.isupper() and term.lower() in STOP_WORDS:
            skipped.append(term)
        elif term.strip('"').strip():
            if expression:
                expression.append(operator)
            expression.append("all:" + term)
            operator = "AND"
    if "OR" in expression and "AND" in expression and "ANDNOT" not in expression:
        # Делим по токенам, чтобы сохранить OR внутри точной фразы.
        groups: list[list[str]] = [[]]
        for token in expression:
            if token == "OR":
                groups.append([])
            else:
                groups[-1].append(token)
        return " OR ".join(
            group[0] if len(group) == 1 else f"({' '.join(group)})" for group in groups
        )
    if expression:
        return " ".join(expression)
    if skipped:
        return 'all:"' + " ".join(skipped) + '"'
    raise Unavailable("В запросе нет слов. Проверьте поисковое выражение или ID arXiv.")


def endpoint(body: Data) -> tuple[str, Data]:
    query, limit = body["query"], body["max_results"]
    if body["provider"] == "arxiv":
        params: Data = {"max_results": limit}
        if number := arxiv_number(query):
            params["id_list"] = number
        else:
            params["search_query"] = arxiv_expression(query)
        return "https://export.arxiv.org/api/query", params
    works = "https://api.crossref.org/works"
    if body["updates"]:
        return works, {"filter": "updates:" + query, "rows": limit}
    if DOI.fullmatch(query):
        return works + "/" + doi_path(query), {}
    return works, {"query.bibliographic": query, "rows": limit}


def card(fields: Data, authors: list[str], abstract: str = "") -> Data:
    # Короткая выдача для модели. В артефакте остаётся и список авторов, и аннотация.
    record = {k: v for k, v in fields.items() if v}
    authors = [name for name in authors if name]
    record["authors"] = authors
    record["format"] = "abstract" if abstract else "metadata"
    text = json.dumps(record, ensure_ascii=False)
    if abstract:
        text += "\n\n" + abstract
    for k in ("title", "venue", "publish_date", "updated_at", "comment"):
        if k in record:
            record[k] = record[k][:500]
    record["authors"] = [name[:150] for name in authors[:5]]
    record["author_count"] = len(authors)
    record["excerpts"] = [(abstract or record["title"])[:450]]
    record["full_content"] = text
    return record


def arxiv(entry: ET.Element, expected: str | None) -> Data:
    url = entry.findtext(ATOM + "id", "").strip()
    match = re.fullmatch(rf"https?://arxiv\.org/abs/({IDENTIFIER})", url)
    title = " ".join(entry.findtext(ATOM + "title", "").split())
    if not match or not title:
        raise ValueError
    number = match[1]
    if expected and expected not in (number, re.sub(r"v\d+$", "", number)):
        raise ValueError
    doi = entry.findtext(ARXIV + "doi", "").strip()
    fields = {
        "url": "https://arxiv.org/abs/" + number,
        "arxiv_id": number,
        "title": title,
        "doi": doi if DOI.fullmatch(doi) else None,
        "publish_date": entry.findtext(ATOM + "published"),
        "updated_at": entry.findtext(ATOM + "updated"),
        "venue": entry.findtext(ARXIV + "journal_ref"),
        "comment": entry.findtext(ARXIV + "comment"),
    }
    names = [e.text.strip() for e in entry.findall(f"{ATOM}author/{ATOM}name") if e.text]
    return card(fields, names, entry.findtext(ATOM + "summary", "").strip())


def crossref(work: Data) -> Data:
    doi = work["DOI"]
    title = work["title"]
    if not isinstance(title, list) or not isinstance(title[0], str) or not title[0].strip():
        raise ValueError
    fields: Data = {"url": "https://doi.org/" + doi_path(doi), "doi": doi, "title": title[0]}
    if venue := work.get("container-title"):
        fields["venue"] = venue[0]
    if date := work.get("published") or work.get("issued"):
        parts = date["date-parts"][0]
        if parts and parts[0]:
            fields["publish_date"] = "-".join(f"{n:02}" for n in parts)
    for relation in ("update-to", "updated-by"):
        if updates := work.get(relation):
            fields[relation] = [
                {"type": item["type"][:100], "doi": item["DOI"]}
                for item in updates
                if DOI.fullmatch(item.get("DOI", ""))
            ]
    authors = [
        a.get("name") or " ".join(filter(None, (a.get("given"), a.get("family"))))
        for a in work.get("author", [])
    ]
    return card(fields, authors)


def parse(body: Data, data: bytes) -> tuple[list[Data], Data]:
    expected = None
    rows: list[Data | ET.Element]
    if body["provider"] == "arxiv":
        expected = arxiv_number(body["query"])
        xml = data.decode("utf-8")
        if "<!DOCTYPE" in xml or "\x00" in xml:
            raise ValueError
        feed = ET.fromstring(xml)
        if feed.tag != ATOM + "feed":
            raise ValueError
        entries = feed.findall(ATOM + "entry")
        if any("/api/errors" in r.findtext(ATOM + "id", "") for r in entries):
            raise Unavailable(ARXIV_REJECTED)
        rows = list(entries)
    else:
        response = json.loads(data)
        message = response["message"]
        if response["status"] != "ok":
            raise ValueError
        if not body["updates"] and DOI.fullmatch(body["query"]):
            if message["DOI"].lower() != body["query"].lower():
                raise ValueError
            rows = [message]
        else:
            rows = message["items"]
            if not isinstance(rows, list):
                raise ValueError
    unique: dict[str, Data] = {}
    skipped = 0
    notices: set[str] = set()
    for row in rows[: body["max_results"]]:
        try:
            item = arxiv(row, expected) if isinstance(row, ET.Element) else crossref(row)
            if "arxiv_id" in item and re.search(
                r"\b(withdrawn|withdrawal|retracted|retraction)\b",
                item["full_content"],
                re.IGNORECASE,
            ):
                notices.add("arXiv " + item["arxiv_id"])
            # У уведомления update-to ведёт к статье, у самой статьи updated-by — к уведомлению.
            for relation in ("update-to", "updated-by"):
                if changes := item.get(relation):
                    for change in changes:
                        if change["type"].lower() in ("retraction", "withdrawal"):
                            doi = item["doi"] if relation == "updated-by" else change["doi"]
                            notices.add("Crossref " + doi)
                            break
                    item[relation] = changes[:5]
            unique.setdefault(item["url"].lower(), item)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            skipped += 1
    if skipped and not unique:
        raise Unavailable("Каталог вернул некорректные записи.")
    warnings = [f"Пропущено повреждённых записей: {skipped}"] if skipped else []
    for reference in sorted(notices):
        warnings.append(f"В {reference} упомянут отзыв. Проверьте статус работы.")
    return list(unique.values()), {"warnings": warnings}


def transport() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(trust_env=False, timeout=20, follow_redirects=False)


async def request(body: Data) -> tuple[list[Data], Data]:
    url, params = endpoint(body)
    headers = {"User-Agent": "Ganesha/0.1", "Accept-Encoding": "identity"}
    async with (
        transport() as client,
        client.stream("GET", url, params=params, headers=headers) as response,
    ):
        response.raise_for_status()
        data = bytearray()
        async for part in response.aiter_bytes():
            if len(data) + len(part) > 2_000_000:
                raise Unavailable("Слишком большой ответ каталога. Уменьшите max_results.")
            data.extend(part)
    try:
        return await asyncio.to_thread(parse, body, bytes(data))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, ET.ParseError):
        raise Unavailable("Не удалось прочитать ответ каталога.") from None

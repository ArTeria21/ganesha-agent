import asyncio
import base64
import json
import sqlite3
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx2
import pytest
from research_bench import (
    API,
    CODEX,
    ENDPOINTS,
    QUESTION_SECONDS,
    Gate,
    api_price,
    parallel_price,
    question,
)
from research_budget import ACTIVE_SECONDS, Ledger
from test_direct import blank, exchange
from test_media import sample

KEYS = {"api": "synthetic-model-key", "parallel": "synthetic-search-key"}
SEARCH = {"mode": "fast", "advanced_settings": {"max_results": 10}}


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    book = Ledger(tmp_path.resolve())
    book.create(api=2_000_000, parallel=20_000)
    return book


def test_two_caps_across_owners_and_restarts(ledger: Ledger) -> None:
    ledger.reserve("one", "a", "api", 2_000_000)
    ledger.reserve("two", "b", "parallel", 20_000)
    reopened = Ledger(ledger.file.parent)
    with pytest.raises(FileExistsError):
        reopened.create(api=3_000_000, parallel=0)
    with pytest.raises(ValueError, match="Лимит"):
        reopened.reserve("two", "c", "api", 1)
    with pytest.raises(ValueError, match="резерв"):
        reopened.start("two", "after", "api", 1)
    with pytest.raises(ValueError, match="резерв"):
        reopened.start("one", "before", "api", 2_000_001)
    assert reopened.start("one", "before", "api", 1) == "a"
    with pytest.raises(ValueError, match="Отзыв"):
        ledger.release("a")
    with pytest.raises(ValueError):
        ledger.settle("a", 2_000_001, {"ref": "receipt"})
    with pytest.raises(ValueError):
        ledger.settle("a", 0, {})
    ledger.settle("a", 123, {"ref": "receipt"})
    with pytest.raises(ValueError):
        ledger.settle("a", 0, {"ref": "again"})
    with pytest.raises(ValueError, match="Лимит"):
        ledger.reserve("one", "d", "parallel", 1)
    reopened.release("b")
    with pytest.raises(sqlite3.IntegrityError):
        ledger.reserve("one", "b", "api", 500)
    ledger.reserve("two", "e", "api", 1_999_877)
    assert reopened.report()["balance"] == [
        {"op": "api", "cap": 2_000_000, "spent": 123, "held": 1_999_877, "available": 0},
        {"op": "parallel", "cap": 20_000, "spent": 0, "held": 0, "available": 20_000},
    ]


def test_price_bounds() -> None:
    assert api_price(400_000, 0, 8192) == 336_864
    assert api_price(10, 4, 4) == 23
    assert parallel_price("search", SEARCH) == 1000
    batch = {"mode": "advanced", "advanced_settings": {"max_results": 20}}
    assert parallel_price("search", batch) == 15_000
    assert parallel_price("search", batch, 11) == 6000
    assert parallel_price("extract", {"mode": "fast", "urls": ["a", "b"]}) == 2000
    with pytest.raises(ValueError):
        api_price(100, 110, 0)
    with pytest.raises(ValueError):
        parallel_price("extract", {"mode": "advanced", "urls": ["a"]})


async def test_four_requests_one_available_reservation(ledger: Ledger) -> None:
    sent = []

    def provider(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        assert ledger.report()["calls"][0]["started"]
        return httpx2.Response(200, json={"results": [], "search_id": "ok"})

    ledger.reserve("one", "a", "parallel", 1000)
    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    async with gate.client("parallel") as client:
        replies = await asyncio.gather(
            *(client.post(ENDPOINTS["search"], json=SEARCH) for _ in range(4)),
            return_exceptions=True,
        )
    assert sum(isinstance(r, httpx2.Response) for r in replies) == len(sent) == 1
    assert ledger.report()["calls"][0]["amount"] == 1000
    assert not gate.failed
    assert sum(e.get("rejected") == "no_reserve" for e in gate.events) == 3


async def test_timeout_of_free_index_does_not_close_gate(ledger: Ledger) -> None:
    def provider(req: httpx2.Request) -> httpx2.Response:
        if req.method == "GET":
            raise httpx2.ConnectTimeout("arxiv")
        return httpx2.Response(200, json={"results": [], "search_id": "ok"})

    ledger.reserve("one", "a", "parallel", 1000)
    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    async with gate.client("papers") as client:
        with pytest.raises(httpx2.ConnectTimeout):
            await client.get("https://export.arxiv.org/api/query")
    assert gate.events[0]["error"] == "ConnectTimeout"
    async with gate.client("parallel") as client:
        await client.post(ENDPOINTS["search"], json=SEARCH)
    assert ledger.report()["calls"][0]["amount"] == 1000


async def test_parallel_sends_and_other_attempt_while_in_flight(ledger: Ledger) -> None:
    ledger.reserve("one", "a", "parallel", 1000)
    ledger.reserve("one", "b", "parallel", 1000)
    overlap = asyncio.Barrier(3)
    entered = asyncio.Event()

    async def slow(req: httpx2.Request) -> httpx2.Response:
        if overlap.n_waiting == 1:
            entered.set()
        await overlap.wait()
        return httpx2.Response(200, json={"results": [], "search_id": "ok"})

    async def fast(req: httpx2.Request) -> httpx2.Response:
        report = await asyncio.to_thread(ledger.report)
        assert [row["state"] for row in report["calls"]] == ["running", "running"]
        assert report["balance"][1]["held"] == 2000
        await asyncio.to_thread(ledger.reserve, "one", "c", "parallel", 1000)
        await overlap.wait()
        return httpx2.Response(200)

    before = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(slow))
    after = Gate(ledger, "one", "after", "oauth", oauth(1000), httpx2.MockTransport(fast))
    async with (
        asyncio.timeout(5),
        before.client("parallel") as search,
        after.client("oauth") as codex,
        asyncio.TaskGroup() as group,
    ):
        for _ in range(2):
            group.create_task(search.post(ENDPOINTS["search"], json=SEARCH))
        await entered.wait()
        body = {"store": False, "model": CODEX, "stream": True}
        await codex.post(ENDPOINTS["oauth"], json=body)
    assert [row["amount"] for row in ledger.report()["calls"]] == [1000, 1000, None]


@pytest.mark.parametrize("reason", ["expired", "dead"])
def test_unanswered_request_requires_manual_reconciliation(ledger: Ledger, reason: str) -> None:
    ledger.reserve("one", "a", "parallel", 1000)
    ledger.start("one", "before", "parallel", 1000)
    simulate = (
        patch("research_budget.os.kill", side_effect=ProcessLookupError)
        if reason == "dead"
        else patch("research_budget.time.time", return_value=time.time() + ACTIVE_SECONDS + 1)
    )
    reopened = Ledger(ledger.file.parent)
    with simulate:
        assert reopened.report()["calls"][0]["state"] == "unknown"
        with pytest.raises(ValueError, match="UNKNOWN"):
            reopened.reserve("one", "b", "api", 673_728)
        reopened.settle("a", 1000, {"ref": "receipt"})
        reopened.ready()


async def test_deadline_allows_in_flight_receipt_but_no_new_send(ledger: Ledger) -> None:
    ledger.reserve("one", "a", "parallel", 1000)
    ledger.reserve("one", "b", "parallel", 1000)

    def provider(req: httpx2.Request) -> httpx2.Response:
        gate.epoch -= QUESTION_SECONDS + 1
        return httpx2.Response(200, json={"results": [], "search_id": "ok"})

    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    async with gate.client("parallel") as client:
        await client.post(ENDPOINTS["search"], json=SEARCH)
        with pytest.raises(ValueError, match="Срок"):
            await client.post(ENDPOINTS["search"], json=SEARCH)
    assert [row["state"] for row in ledger.report()["calls"]] == ["closed", "reserved"]
    assert gate.events[-1]["rejected"] == "deadline"
    ledger.ready()


async def test_failure_blocks_new_sends_but_other_receipt_can_settle(ledger: Ledger) -> None:
    for key in ("first", "second", "unused"):
        ledger.reserve("one", key, "parallel", 1000)
    started, finish = asyncio.Event(), asyncio.Event()

    async def provider(req: httpx2.Request) -> httpx2.Response:
        if started.is_set():
            raise TimeoutError
        started.set()
        await finish.wait()
        return httpx2.Response(200, json={"results": [], "search_id": "ok"})

    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    async with asyncio.timeout(5), gate.client("parallel") as client, asyncio.TaskGroup() as group:
        group.create_task(client.post(ENDPOINTS["search"], json=SEARCH))
        await started.wait()
        with pytest.raises(TimeoutError):
            await client.post(ENDPOINTS["search"], json=SEARCH)
        with pytest.raises(ValueError, match="UNKNOWN"):
            await asyncio.to_thread(ledger.ready)
        finish.set()
    report = ledger.report()
    assert [row["state"] for row in report["calls"]] == ["closed", "unknown", "reserved"]
    assert report["balance"][1]["held"] == 2000
    assert report["balance"][1]["spent"] == 1000


@pytest.mark.parametrize("reason", ["cancel", "timeout", "malformed", "5xx", "redirect"])
async def test_ambiguous_search_blocks_paid_requests(ledger: Ledger, reason: str) -> None:
    sent = []

    def provider(req: httpx2.Request) -> httpx2.Response:
        sent.append(req)
        if reason == "cancel":
            raise asyncio.CancelledError
        if reason == "timeout":
            raise TimeoutError
        if reason == "malformed":
            return httpx2.Response(200, json={})
        if reason == "redirect":
            return httpx2.Response(307, headers={"location": "https://other.invalid"})
        return httpx2.Response(500)

    ledger.reserve("one", "a", "parallel", 2000)
    ledger.reserve("two", "b", "api", 700_000)
    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    async with gate.client("parallel") as client:
        with pytest.raises((ValueError, KeyError, TimeoutError, asyncio.CancelledError)):
            await client.post(ENDPOINTS["search"], json=SEARCH)
    assert len(sent) == 1
    reopened = Ledger(ledger.file.parent)
    with pytest.raises(ValueError, match="UNKNOWN"):
        reopened.start("two", "retry", "api", 1)
    assert reopened.report()["balance"][1]["held"] == 2000


async def test_no_secret_outside_endpoint_or_underfunded_request(ledger: Ledger) -> None:
    sent = []

    def provider(req: httpx2.Request) -> httpx2.Response:
        sent.append(req)
        return httpx2.Response(500)

    ledger.reserve("one", "a", "parallel", 1000)
    for kind, url in [
        ("parallel", ENDPOINTS["search"]),
        ("parallel", ENDPOINTS["search"] + "?x=1"),
        ("parallel", ENDPOINTS["api"]),
        ("api", ENDPOINTS["oauth"]),
        ("api", "https://auth.openai.com/oauth/token"),
        ("papers", "https://api.crossref.org.invalid/works"),
    ]:
        gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
        async with gate.client(kind) as client:
            with pytest.raises(ValueError):
                if kind == "papers":
                    await client.get(url)
                else:
                    await client.post(
                        url, json={"mode": "fast", "advanced_settings": {"max_results": 11}}
                    )
    assert not sent and ledger.report()["calls"][0]["started"] is None


def oauth(seconds: int) -> dict[str, str]:
    token = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + seconds}).encode())
    return {
        "access_token": "a." + token.decode() + ".c",
        "account_id": "synthetic-account",
        "parallel": KEYS["parallel"],
    }


@pytest.mark.parametrize("limit,code", [(673_727, 200), (673_728, 429), (673_728, 500)])
async def test_sdk_no_retry_or_overspend(
    ledger: Ledger, tmp_path: Path, limit: int, code: int
) -> None:
    sent = []

    def provider(req: httpx2.Request) -> httpx2.Response:
        sent.append(req)
        return httpx2.Response(code, json={"error": {"message": "failed"}})

    ledger.reserve("one", "first", "api", limit)
    if code != 200:
        ledger.reserve("one", "second", "api", limit)
    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    result = await question(gate, tmp_path, "Проверка")
    assert result["status"] == "failed" and gate.failed is (code != 200)
    assert len(sent) == int(code != 200)
    rows = ledger.report()["calls"]
    assert sum(r["started"] is not None for r in rows) == len(sent)
    assert all(r["amount"] is None for r in rows)


async def test_papers_do_not_receive_secrets_or_consume_reserves(ledger: Ledger) -> None:
    sent = []

    def provider(req: httpx2.Request) -> httpx2.Response:
        sent.append(req)
        return httpx2.Response(200, json={})

    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    async with gate.client("papers") as client:
        for url in [
            "https://export.arxiv.org/api/query?search_query=test",
            "https://api.crossref.org/works?rows=1",
            "https://api.crossref.org/works/10.0000%2Fexample",
        ]:
            await client.get(url, headers={"x-api-key": "unused", "authorization": "unused"})
    assert len(sent) == 3 and not ledger.report()["calls"]
    for request in sent:
        assert not {"authorization", "x-api-key", "cookie"} & set(request.headers)


@pytest.mark.parametrize("seconds", [-1, 1000])
async def test_oauth_expired_and_401_never_refresh(
    ledger: Ledger,
    tmp_path: Path,
    seconds: int,
) -> None:
    sent = []

    def provider(req: httpx2.Request) -> httpx2.Response:
        sent.append(req)
        return httpx2.Response(401, json={"error": {"message": "expired"}})

    gate = Gate(ledger, "one", "before", "oauth", oauth(seconds), httpx2.MockTransport(provider))
    status = await question(gate, tmp_path, "Проверка")
    assert status["status"] == "failed"
    assert [str(r.url) for r in sent] == ([ENDPOINTS["oauth"]] if seconds > 0 else [])
    assert not (tmp_path / "app" / "codex.json").exists()
    assert not ledger.report()["calls"]


async def test_voice_oauth_through_engine_without_stt(ledger: Ledger, tmp_path: Path) -> None:
    audio = await asyncio.to_thread(
        sample, "sine=frequency=110:sample_rate=16000:duration=1", "-c:a", "libopus", "-f", "ogg"
    )
    keys = oauth(1000)
    sent = []

    def provider(req: httpx2.Request) -> httpx2.Response:
        sent.append(req)
        events = blank(short=True)
        events[1]["delta"] = "Готово"
        events[-1]["item"]["content"][0]["text"] = "Готово"
        return httpx2.Response(
            200, text=exchange(events), headers={"content-type": "text/event-stream"}
        )

    gate = Gate(ledger, "one", "before", "oauth", keys, httpx2.MockTransport(provider))
    result = await question(gate, tmp_path, "", voice=audio)
    assert [str(r.url) for r in sent] == [ENDPOINTS["oauth"]]
    request = sent[0]
    assert request.headers["authorization"] == "Bearer " + keys["access_token"]
    assert request.headers["chatgpt-account-id"] == keys["account_id"]
    assert base64.b64encode(audio) in request.content
    assert b"remember_voice" in request.content and not ledger.report()["calls"]
    assert result["status"] == "done" and result["telegram"][0][0] == "Готово"


def api_result(number: int, output: dict[str, Any], *extra: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": f"resp_{number}",
            "object": "response",
            "model": API,
            "service_tier": "default",
            "created_at": 1_800_000_000,
            "status": "completed",
            "output": [output, *extra],
            "usage": {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens": 4,
                "total_tokens": 14,
            },
        },
    )


@pytest.mark.parametrize("shortage", [False, True])
async def test_engine_search_and_telegram_without_real_profile(
    ledger: Ledger,
    tmp_path: Path,
    shortage: bool,
) -> None:
    (tmp_path / ".env").write_text("GANESHA_MODEL=forbidden\nLANGFUSE_TRACING_ENABLED=true")
    ledger.reserve("one", "first", "api", 673_728)
    ledger.reserve("one", "search", "parallel", 2000)
    ledger.reserve("one", "last", "api", 673_728)
    sent = []

    def provider(req: httpx2.Request) -> httpx2.Response:
        sent.append(str(req.url))
        body = json.loads(req.content)
        if req.url.host == "api.parallel.ai":
            assert (
                req.headers["x-api-key"] == KEYS["parallel"] and "authorization" not in req.headers
            )
            return httpx2.Response(
                200,
                json={
                    "search_id": "s1",
                    "results": [
                        {"url": "https://example.org", "title": "Проверка", "excerpts": ["Ответ"]}
                    ],
                },
            )
        assert req.headers["authorization"] == "Bearer " + KEYS["api"]
        assert "x-api-key" not in req.headers
        assert body["model"] == API and body["max_output_tokens"] <= 8192
        if len(sent) == 1:
            calls = [
                {
                    "id": f"fc_{i}",
                    "type": "function_call",
                    "name": "search",
                    "arguments": json.dumps(
                        {"objective": "Проверка", "search_queries": [f"test{i}"]}
                    ),
                    "call_id": f"call_{i}",
                    "status": "completed",
                }
                for i in range(2 if shortage else 1)
            ]
            return api_result(1, *calls)
        return api_result(
            2,
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "annotations": [], "text": "**Ответ**"}],
            },
        )

    gate = Gate(ledger, "one", "before", "api", KEYS, httpx2.MockTransport(provider))
    result = await question(gate, tmp_path, "Проверь пример")
    assert sent == [ENDPOINTS["api"], ENDPOINTS["search"], ENDPOINTS["api"]]
    assert result["status"] == "done" and not gate.failed
    assert sorted(row["state"] for row in result["calls"]) == (
        ["done", "failed"] if shortage else ["done"]
    )
    assert sum(e.get("rejected") == "no_reserve" for e in gate.events) == int(shortage)
    assert "bold" in result["telegram"][0][1]
    assert [call["amount"] for call in ledger.report()["calls"]] == [23, 1000, 23]
    await asyncio.to_thread(check_files, tmp_path)


def check_files(tmp_path: Path) -> None:
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert all(value.encode() not in path.read_bytes() for value in KEYS.values())

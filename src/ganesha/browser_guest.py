"""Один непривилегированный профиль Chromium на наблюдение. stdin/stdout содержат JSON."""

import asyncio
import base64
import json
import signal
import sys
from contextlib import suppress
from typing import Any

from playwright.async_api import Error, Route, WebSocketRoute, async_playwright

from .public_web import fetch, public_url

FLAGS = [
    "--disable-quic",
    "--disable-background-networking",
    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
    # Весь разрешённый трафик выполняет fetch. Остальное не должно уйти в сеть.
    "--proxy-server=http://127.0.0.1:1",
    "--proxy-bypass-list=<-loopback>",
    "--host-resolver-rules=MAP * ~NOTFOUND",
]


async def observe(
    url: str, clicks: list[str], scroll: int, executable: str | None
) -> dict[str, Any]:
    root = await fetch(url)
    if "html" not in root.mime.lower():
        raise ValueError("Ожидалась HTML-страница")
    left = 30_000_000
    requests = 0
    incomplete = False
    limit = asyncio.Semaphore(5)

    async def route(handler: Route) -> None:
        nonlocal left, requests, incomplete
        req = handler.request
        requests += 1
        if (
            req.method != "GET"
            or requests > 100
            or req.resource_type
            not in {"document", "stylesheet", "image", "script", "xhr", "fetch", "font"}
        ):
            incomplete = True
            await handler.abort()
            return
        try:
            async with limit:
                if req.is_navigation_request() and (
                    req.frame.parent_frame or req.frame.page != page
                ):
                    raise ValueError
                public_url(req.url)
                if left <= 0:
                    raise ValueError
                item = (
                    root
                    if req.url.split("#")[0] == root.url.split("#")[0]
                    else await fetch(req.url)
                )
                if req.is_navigation_request() and item.url.split("#")[0] != req.url.split("#")[0]:
                    raise ValueError
                left -= len(item.data)
                if left < 0:
                    raise ValueError
                await handler.fulfill(
                    body=item.data,
                    headers={
                        "Content-Type": item.mime,
                        "Content-Security-Policy": "form-action 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; worker-src 'none'",
                    },
                )
        except Exception:  # noqa: BLE001 — неполная страница, без деталей транспорта
            incomplete = True
            with suppress(Error):
                await handler.abort()

    async def reject(ws: WebSocketRoute) -> None:
        await ws.close()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=True,
            executable_path=executable,
            chromium_sandbox=True,
            args=FLAGS,
            timeout=14000,
        )
        try:
            ctx = await browser.new_context(
                service_workers="block",
                accept_downloads=False,
                viewport={"width": 1200, "height": 800},
            )
            await ctx.route("**/*", route)
            await ctx.route_web_socket("**/*", reject)
            page = await ctx.new_page()
            page.set_default_timeout(5000)
            await page.goto(root.url, wait_until="domcontentloaded", timeout=17000)
            for name in clicks:
                node = page.get_by_text(name, exact=True)
                if not await node.evaluate(
                    """node=>!!node.closest('button, [role=tab], [role=button], summary') && !node.closest('form, [form], [type=submit], [type=file]')"""
                ):
                    raise ValueError
                await node.click()
            if scroll:
                await page.mouse.wheel(0, scroll)
            # Дать обработчикам интерфейса отрисовать изменения, не дожидаясь фоновой аналитики.
            await asyncio.sleep(0.5)
            final = str(public_url(page.url))
            title = await page.title()
            body = await page.locator("body").evaluate("e => e.innerText.slice(0, 250001)")
            controls = await page.locator(
                "button, [role=tab], [role=button], summary"
            ).evaluate_all(
                "els => els.filter(e=>e.offsetWidth && !e.closest('form')).slice(0,40).map(e=>e.innerText.slice(0,100))"
            )
            picture = await page.screenshot(type="jpeg", quality=75, animations="disabled")
            return {
                "final_url": final,
                "title": title[:400],
                "full_content": body,
                "controls": controls,
                "incomplete": incomplete,
                "requests": requests,
                "screenshot": base64.b64encode(picture).decode(),
            }
        finally:
            await browser.close()


async def main() -> None:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        async with asyncio.timeout(45):
            payload = json.loads(await asyncio.to_thread(sys.stdin.read))
            answer = await observe(**payload)
            print(json.dumps(answer, ensure_ascii=False))
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
        # Не возвращаем URL, аргументы процесса и подробности браузера.
        print(json.dumps({"error": type(exc).__name__}))


if __name__ == "__main__":
    asyncio.run(main())

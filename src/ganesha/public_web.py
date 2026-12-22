"""Проверка публичных адресов. Для интеграций с Bearer допускается только точный адрес."""

import asyncio
import ipaddress
import re
import socket
from collections.abc import AsyncIterator
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx2

MAX_PAGE = 6_000_000


def external(ip: str) -> bool:
    address = ipaddress.ip_address(ip)
    return (
        address.is_global
        and not address.is_multicast
        and not address.is_reserved
        and not getattr(address, "scope_id", None)
        and not getattr(address, "sixtofour", None)
    )


def public_url(value: str) -> httpx2.URL:
    if len(value) > 4096 or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        raise ValueError("Нужен корректный публичный URL")
    try:
        url = httpx2.URL(value)
        host = url.raw_host.decode("ascii").rstrip(".").lower()
        if (
            url.scheme not in ("http", "https")
            or url.port is not None
            or url.userinfo
            or not host
            or "%" in host
            or host.endswith((".localhost", ".local", ".internal", ".home.arpa", ".onion"))
            or host
            in {
                "mail.google.com",
                "gmail.googleapis.com",
                "calendar.google.com",
                "api.telegram.org",
            }
            or any(
                k.lower()
                in {
                    "access_token",
                    "authorization",
                    "api_key",
                    "apikey",
                    "token",
                    "signature",
                    "x-amz-signature",
                }
                for k in url.params
            )
        ):
            raise ValueError
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            if "." not in host or not re.fullmatch(r"[a-z0-9.-]+\.[a-z][a-z0-9-]+", host):
                raise ValueError from None
        else:
            if not external(str(ip)):
                raise ValueError
    except (ValueError, httpx2.InvalidURL):
        raise ValueError("Разрешены только общедоступные HTTP(S) адреса без авторизации") from None
    return url


async def destination(url: httpx2.URL) -> str:
    port = 443 if url.scheme == "https" else 80
    records = await asyncio.get_running_loop().getaddrinfo(url.host, port, type=socket.SOCK_STREAM)
    ips = [str(item[4][0]) for item in records]
    if not ips or not all(external(ip) for ip in ips):
        raise ValueError("Адрес не является публичным")
    return ips[0]


@dataclass(frozen=True)
class Page:
    url: str
    mime: str
    data: bytes
    encoding: str

    def text(self) -> str:
        try:
            return self.data.decode(self.encoding, "replace")
        except (LookupError, UnicodeError):
            return self.data.decode("utf-8", "replace")


async def fetch(value: str, limit: int = MAX_PAGE) -> Page:
    async with asyncio.timeout(18):
        for _ in range(6):
            url = public_url(value)
            ip = await destination(url)
            headers = {
                "Host": url.netloc.decode("ascii"),
                "Accept-Encoding": "identity",
                "User-Agent": "Ganesha/0.1",
            }
            # Не переиспользуем соединение с тем же IP для другого имени.
            async with (
                httpx2.AsyncClient(trust_env=False, timeout=12) as client,
                client.stream(
                    "GET",
                    url.copy_with(host=ip),
                    headers=headers,
                    extensions={"sni_hostname": url.raw_host.decode("ascii")},
                    follow_redirects=False,
                ) as response,
            ):
                if response.has_redirect_location:
                    value = urljoin(str(url), response.headers["location"])
                    continue
                response.raise_for_status()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ValueError("Запрошен ответ без сжатия")
                if int(response.headers.get("content-length", "0")) > limit:
                    raise ValueError("Слишком большая страница")
                body = bytearray()
                async for part in response.aiter_raw():
                    if len(body) + len(part) > limit:
                        raise ValueError("Слишком большая страница")
                    body.extend(part)
                return Page(
                    str(url),
                    response.headers.get("content-type", "text/plain"),
                    bytes(body),
                    response.encoding or "utf-8",
                )
    raise ValueError("Слишком много перенаправлений")


class TextPage(HTMLParser):
    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.hidden = 0
        self.blocks: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "template"}:
            self.hidden += 1
        if tag == "a" and not self.hidden and len(self.links) < 150:
            target = dict(attrs).get("href")
            if target:
                try:
                    link = str(public_url(urljoin(self.url, target)))
                except ValueError:
                    return
                if link not in self.links:
                    self.links.append(link)
        if not self.hidden and tag in {"p", "br", "div", "section", "li", "tr", "h1", "h2", "h3"}:
            self.blocks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "template"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.blocks.append(" ".join(data.split()))

    def read(self, html: str) -> str:
        self.feed(html)
        self.close()
        text = re.sub(r"\n[\s\n]+", "\n", " ".join(self.blocks)).strip()
        if self.links:
            text += "\n\nСсылки на странице\n" + "\n".join(self.links)
        return text


class LimitedStream(httpx2.AsyncByteStream):
    def __init__(self, stream: httpx2.AsyncByteStream) -> None:
        self.stream = stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        size = 0
        async for block in self.stream:
            size += len(block)
            if size > 1_000_000:
                raise ValueError("Слишком большой ответ сервиса")
            yield block

    async def aclose(self) -> None:
        await self.stream.aclose()


class Pinned(httpx2.AsyncHTTPTransport):
    """SDK может следовать перенаправлениям даже при follow_redirects=False."""

    def __init__(self, site: httpx2.URL, ip: str, bearer: str) -> None:
        super().__init__(trust_env=False)
        self.site = site
        self.ip = ip
        self.bearer = bearer

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.url != self.site:
            raise ValueError("Изменился адрес сервиса")
        request.headers.pop("cookie", None)
        request.headers["Host"] = self.site.netloc.decode("ascii")
        request.headers["Accept-Encoding"] = "identity"
        if self.bearer:
            request.headers["Authorization"] = "Bearer " + self.bearer
        request.extensions["sni_hostname"] = self.site.raw_host.decode("ascii")
        request.url = self.site.copy_with(host=self.ip)
        response = await super().handle_async_request(request)
        if (
            response.is_redirect
            or response.headers.get("content-encoding", "identity") != "identity"
        ):
            await response.aclose()
            raise ValueError("Перенаправление или сжатый ответ сервиса")
        assert isinstance(response.stream, httpx2.AsyncByteStream)
        response.stream = LimitedStream(response.stream)
        return response

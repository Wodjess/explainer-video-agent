"""Read a web page for the agent: fetch it, extract the readable text.

The page is fetched directly (free, verbatim text) with guards against
server-side request forgery: only public http(s) hosts, every redirect hop is
re-checked, and downloads are size- and time-limited. If the site blocks the
direct fetch, returns no readable HTML (e.g. a JavaScript-only page) or serves
a PDF, the text is fetched through OpenRouter's ``openrouter:web_fetch``
server tool instead.
"""

from __future__ import annotations

import asyncio
import codecs
import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from .config import Settings, sanitize_no_proxy_env

log = logging.getLogger("video_agent.webpage")

USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0 Safari/537.36 VideoAgent/0.1")
MAX_REDIRECTS = 5
MIN_USEFUL_CHARS = 200
FALLBACK_STATUSES = {401, 403, 406, 429, 451, 500, 502, 503, 504}


class WebPageError(RuntimeError):
    pass


class UnsafeUrlError(WebPageError):
    pass


@dataclass(slots=True)
class WebPage:
    url: str
    final_url: str
    title: str
    text: str
    content_type: str
    source: str  # "direct" | "openrouter_web_fetch"


NAT64_PREFIXES = (ipaddress.IPv6Network("64:ff9b::/96"),)  # RFC 6052 well-known prefix


def _embedded_ipv4(addr: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """IPv4 address carried inside an IPv6 one (mapped, NAT64, 6to4, Teredo client), if any."""
    if addr.ipv4_mapped:
        return addr.ipv4_mapped
    if any(addr in net for net in NAT64_PREFIXES):
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    if addr.sixtofour:
        return addr.sixtofour
    if addr.teredo:
        return addr.teredo[1]
    return None


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%", 1)[0])  # drop an IPv6 zone id
    if isinstance(addr, ipaddress.IPv6Address):
        embedded = _embedded_ipv4(addr)
        if embedded is not None and not (embedded.is_global and not embedded.is_multicast):
            return False
    return addr.is_global and not addr.is_multicast


def _port_of(parts) -> int:
    try:
        port = parts.port
    except ValueError as exc:  # e.g. ":99999" or ":abc"
        raise UnsafeUrlError(f"the URL has an invalid port ({exc})") from exc
    return port or (443 if parts.scheme == "https" else 80)


async def check_public_url(url: str) -> None:
    """Reject non-http(s) URLs and hosts that resolve to private, loopback or link-local addresses."""
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise UnsafeUrlError(f"malformed URL: {exc}") from exc
    if parts.scheme not in ("http", "https"):
        raise UnsafeUrlError(f"only http(s) URLs can be opened, not {parts.scheme or 'a relative URL'!r}")
    host = parts.hostname
    if not host:
        raise UnsafeUrlError("the URL has no host")
    if parts.username or parts.password:
        raise UnsafeUrlError("URLs with embedded credentials are not allowed")
    port = _port_of(parts)
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise WebPageError(f"cannot resolve host {host!r}: {exc}") from exc
    addresses = {info[4][0] for info in infos}
    blocked = [ip for ip in addresses if not _is_public_ip(ip)]
    if not addresses or blocked:
        raise UnsafeUrlError(f"{host!r} resolves to a non-public address; only public web pages can be opened")


async def _fetch_direct(url: str, settings: Settings) -> tuple[str, str, str | None, bytes]:
    """GET with manual, re-validated redirects. Returns (final_url, media_type, declared_charset, body)."""
    sanitize_no_proxy_env()  # see config.sanitize_no_proxy_env: the harness adds "[::1]" to NO_PROXY
    current = url
    async with httpx.AsyncClient(timeout=settings.web_page_timeout_seconds, follow_redirects=False,
                                 headers={"User-Agent": USER_AGENT,
                                          "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
                                          "Accept-Language": "en,*;q=0.5"}) as http:
        for _ in range(MAX_REDIRECTS + 1):
            await check_public_url(current)
            async with http.stream("GET", current) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise WebPageError(f"redirect without Location from {current}")
                    current = urljoin(current, location)
                    continue
                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
                header = resp.headers.get("content-type", "")
                ctype = header.split(";")[0].strip().lower()
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > settings.web_page_max_bytes:
                        raise WebPageError(f"page is larger than {settings.web_page_max_bytes} bytes")
                return current, ctype, _charset_from_content_type(header), bytes(body)
    raise WebPageError(f"too many redirects (>{MAX_REDIRECTS})")


def _charset_from_content_type(header: str) -> str | None:
    for part in header.split(";")[1:]:
        key, _, value = part.partition("=")
        if key.strip().lower() == "charset" and value.strip():
            return value.strip().strip("\"'").lower()
    return None


_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_.:-]+)""", re.I)
_BOMS = ((codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))


def _decode(body: bytes, declared: str | None = None, *, html: bool = False) -> str:
    """Decode with the page's own encoding: BOM, then the HTTP charset, then <meta charset>, then guesses."""
    for bom, encoding in _BOMS:
        if body.startswith(bom):
            return body.decode(encoding, errors="replace")
    candidates: list[str] = [declared] if declared else []
    if html:
        match = _META_CHARSET.search(body[:4096])
        if match:
            candidates.append(match.group(1).decode("ascii", "ignore"))
    candidates += ["utf-8", "cp1252", "latin-1"]
    for encoding in candidates:
        try:
            codecs.lookup(encoding)
            return body.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", errors="replace")


def extract_html(html: str) -> tuple[str, str]:
    """Return (title, main text) using trafilatura, with a plain-text fallback."""
    import trafilatura

    text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_recall=True) or ""
    if len(text) < MIN_USEFUL_CHARS:
        text = trafilatura.html2txt(html) or text
    title = ""
    try:
        meta = trafilatura.extract_metadata(html)
        title = (meta.title or "") if meta else ""
    except Exception as exc:  # metadata is optional
        log.debug("metadata extraction failed: %s", exc)
    if not title:
        match = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        title = re.sub(r"\s+", " ", match.group(1)).strip() if match else ""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text


async def read_web_page(url: str, settings: Settings, client=None) -> WebPage:
    """Fetch ``url`` and return its readable text (see module docs for the fallback rules)."""
    url = url.strip()
    reason = ""
    try:
        final_url, ctype, charset, body = await _fetch_direct(url, settings)
        if ctype in ("text/html", "application/xhtml+xml", "") or body[:200].lstrip().lower().startswith((b"<!doctype", b"<html")):
            title, text = extract_html(_decode(body, charset, html=True))
            if len(text) >= MIN_USEFUL_CHARS:
                return WebPage(url, final_url, title, text, ctype or "text/html", "direct")
            reason = "the page has almost no readable text without JavaScript"
        elif ctype.startswith("text/") or ctype in ("application/json", "application/xml"):
            return WebPage(url, final_url, "", _decode(body, charset).strip(), ctype, "direct")
        else:
            reason = f"content type {ctype!r} needs server-side extraction"
    except UnsafeUrlError:
        raise
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in FALLBACK_STATUSES:
            raise WebPageError(f"{url} returned HTTP {exc.response.status_code}") from exc
        reason = f"the site answered HTTP {exc.response.status_code} to a direct fetch"
    except (httpx.HTTPError, httpx.InvalidURL, WebPageError, ValueError) as exc:
        reason = f"direct fetch failed ({exc})"

    if client is None:
        raise WebPageError(f"cannot read {url}: {reason}")
    log.info("open_web_page falling back to openrouter:web_fetch for %s: %s", url, reason)
    try:
        text = await client.web_fetch(url)
    except Exception as exc:
        raise WebPageError(f"cannot read {url}: {reason}; OpenRouter web_fetch also failed: {exc}") from exc
    if not text.strip():
        raise WebPageError(f"cannot read {url}: {reason}; OpenRouter web_fetch returned no text")
    return WebPage(url, url, "", text.strip(), "text/plain", "openrouter_web_fetch")

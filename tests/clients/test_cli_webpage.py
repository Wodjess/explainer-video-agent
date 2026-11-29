"""Web page reader: SSRF guards (check_public_url) and read_web_page with its OpenRouter web_fetch fallback."""

from __future__ import annotations

import httpx
import pytest
import trafilatura

from app.openrouter import OpenRouterError
from app.webpage import (
    MAX_REDIRECTS,
    USER_AGENT,
    UnsafeUrlError,
    WebPage,
    WebPageError,
    check_public_url,
    read_web_page,
)

PUBLIC_V4 = "93.184.215.14"
PUBLIC_V6 = "2606:4700:4700::1111"
URL = "https://example.com/article"

ARTICLE_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>
    Why the Sky Is Blue |
    Science Corner
  </title></head><body>
<nav><ul><li><a href="/">Home</a></li><li><a href="/about">About us</a></li><li><a href="/shop">Shop</a></li></ul></nav>
<main><article><h1>Why the sky is blue</h1>
<p>Sunlight looks white, but it is a mixture of every colour of the rainbow. When it enters the atmosphere it
collides with nitrogen and oxygen molecules that are much smaller than the wavelength of visible light.</p>
<p>This process, called Rayleigh scattering, affects short wavelengths far more strongly than long ones: blue light
is scattered about five times more than red light, so blue reaches our eyes from every direction of the sky.</p>
<p>At sunset the light travels through much more air, most of the blue is scattered away before it reaches us, and
the remaining reds and oranges dominate the colour of the sky.</p>
</article></main>
<footer><p>Copyright 2026 Science Corner. All rights reserved.</p></footer>
<script>var tracking = "SECRET_TRACKER_CODE";</script>
</body></html>"""

JS_ONLY_HTML = ('<!doctype html><html><head><title>App</title></head><body><div id="root"></div>'
                "<noscript>You need to enable JavaScript to run this app.</noscript>"
                '<script src="/static/js/main.js"></script></body></html>')


@pytest.fixture
def public(dns):
    return dns.add("example.com", PUBLIC_V4).add("www.example.org", PUBLIC_V6).add("docs.example.net", PUBLIC_V4)


# =============================================================================== check_public_url
@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.com/file", "gopher://example.com/", "javascript:alert(1)",
    "data:text/html,<b>hi</b>", "example.com/no-scheme", "//example.com/protocol-relative",
])
async def test_only_http_and_https_are_allowed(dns, url):
    with pytest.raises(UnsafeUrlError, match=r"only http\(s\) URLs can be opened"):
        await check_public_url(url)
    assert dns.lookups == []


@pytest.mark.parametrize("url", ["http:///path-only", "https://:443/", "http://?q=1"])
async def test_url_without_host_is_rejected(dns, url):
    with pytest.raises(UnsafeUrlError, match="the URL has no host"):
        await check_public_url(url)
    assert dns.lookups == []


@pytest.mark.parametrize("url", [
    "http://user:secret@example.com/", "https://admin@example.com/", "http://:pw@example.com/",
])
async def test_embedded_credentials_are_rejected(public, url):
    with pytest.raises(UnsafeUrlError, match="embedded credentials"):
        await check_public_url(url)
    assert public.lookups == []


@pytest.mark.parametrize("ip", [
    "127.0.0.1", "127.8.9.10", "10.0.0.7", "10.255.1.2", "192.168.1.20", "169.254.169.254", "172.16.5.4",
    "100.64.0.1", "0.0.0.0", "224.0.0.251", "::1", "fd00::1", "fd12:3456:789a::1", "fe80::1",
    "::ffff:127.0.0.1", "::ffff:10.0.0.7", "::ffff:192.168.0.1", "::ffff:169.254.169.254",
])
async def test_hostnames_resolving_to_non_public_addresses_are_blocked(dns, ip):
    dns.add("sneaky.example", ip)
    with pytest.raises(UnsafeUrlError, match="'sneaky.example' resolves to a non-public address"):
        await check_public_url("https://sneaky.example/page")


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:9/admin", "http://[::1]:9/", "http://169.254.169.254/latest/meta-data/",
    "http://10.1.1.1/", "http://[::ffff:192.168.1.1]/", "http://[fd00::abcd]/",
])
async def test_ip_literals_of_non_public_addresses_are_blocked(dns, url):
    with pytest.raises(UnsafeUrlError, match="non-public address"):
        await check_public_url(url)


async def test_host_with_mixed_public_and_private_records_is_blocked(dns):
    dns.add("mixed.example", PUBLIC_V4, PUBLIC_V6, "10.0.0.1")
    with pytest.raises(UnsafeUrlError, match="non-public address"):
        await check_public_url("https://mixed.example/")


async def test_host_without_addresses_is_blocked(dns):
    dns.add("empty.example")
    with pytest.raises(UnsafeUrlError):
        await check_public_url("https://empty.example/")


async def test_dns_failure_is_reported(dns):
    with pytest.raises(WebPageError, match="cannot resolve host 'nowhere.example'") as info:
        await check_public_url("https://nowhere.example/")
    assert not isinstance(info.value, UnsafeUrlError)


@pytest.mark.parametrize(("url", "port"), [
    ("https://example.com/page", 443), ("http://example.com/", 80), ("http://example.com:8080/x", 8080),
])
async def test_public_host_is_allowed(public, url, port):
    assert await check_public_url(url) is None
    assert public.lookups == [("example.com", port)]


@pytest.mark.parametrize("ip", [PUBLIC_V4, PUBLIC_V6, "::ffff:8.8.8.8"])
async def test_public_addresses_are_allowed(dns, ip):
    dns.add("cdn.example", ip)
    await check_public_url("https://cdn.example/")
    await check_public_url(f"http://{ip if ':' not in ip else f'[{ip}]'}/")


async def test_nat64_address_embedding_a_private_ipv4_is_blocked(dns):
    dns.add("nat64.example", "64:ff9b::a00:5")  # NAT64 form of 10.0.0.5
    with pytest.raises(UnsafeUrlError):
        await check_public_url("http://nat64.example/")


async def test_out_of_range_port_is_rejected_as_a_web_page_error(public, site, settings):
    with pytest.raises(WebPageError):
        await read_web_page("http://example.com:99999/", settings)


# =============================================================================== read_web_page: direct
async def test_html_page_is_extracted_with_trafilatura(public, site, settings):
    site.on("GET", URL, site.bytes_reply(ARTICLE_HTML.encode(), content_type="text/html; charset=utf-8"))
    page = await read_web_page(URL, settings)
    assert (page.url, page.final_url, page.content_type, page.source) == (URL, URL, "text/html", "direct")
    assert page.title.lower().startswith("why the sky is blue")
    assert "Rayleigh scattering" in page.text
    assert "colour of the sky." in page.text
    assert "SECRET_TRACKER_CODE" not in page.text  # scripts are dropped
    assert "About us" not in page.text  # navigation is dropped
    (request,) = site.requests
    assert request.headers["user-agent"] == USER_AGENT
    assert request.headers["accept"].startswith("text/html")
    (http,) = site.clients
    assert http.follow_redirects is False
    assert http.timeout.read == settings.web_page_timeout_seconds
    assert http.is_closed


async def test_title_falls_back_to_the_title_tag(public, site, settings, monkeypatch):
    def broken_metadata(*args, **kwargs):
        raise RuntimeError("metadata parser crashed")

    monkeypatch.setattr(trafilatura, "extract_metadata", broken_metadata)
    site.on("GET", URL, site.bytes_reply(ARTICLE_HTML.encode(), content_type="text/html"))
    page = await read_web_page(URL, settings)
    assert page.title == "Why the Sky Is Blue | Science Corner"
    assert "Rayleigh scattering" in page.text


@pytest.mark.parametrize("content_type", [None, "application/octet-stream"])
async def test_html_is_sniffed_without_an_html_content_type(public, site, settings, content_type):
    site.on("GET", URL, site.bytes_reply(ARTICLE_HTML.encode(), content_type=content_type))
    page = await read_web_page(URL, settings)
    assert page.source == "direct"
    assert "Rayleigh scattering" in page.text
    assert page.content_type == (content_type or "text/html")


async def test_plain_text_is_returned_as_is(public, site, settings):
    url = "https://example.com/notes.txt"
    site.on("GET", url, site.bytes_reply("\n  Water boils at 100 °C at sea level.\n\n".encode(),
                                         content_type="Text/Plain; charset=UTF-8"))
    assert await read_web_page(url, settings) == WebPage(url, url, "", "Water boils at 100 °C at sea level.",
                                                         "text/plain", "direct")


async def test_json_is_returned_as_is(public, site, settings):
    url = "https://example.com/api/facts.json"
    body = '{"answer": 42, "unit": "km"}'
    site.on("GET", url, site.bytes_reply(body.encode(), content_type="application/json"))
    page = await read_web_page(url, settings)
    assert (page.text, page.content_type, page.title, page.source) == (body, "application/json", "", "direct")


async def test_url_is_stripped(public, site, settings):
    site.on("GET", URL, site.bytes_reply(b"ok text", content_type="text/plain"))
    page = await read_web_page(f"  {URL}\n", settings)
    assert page.url == page.final_url == URL


async def test_declared_charset_is_honoured(public, site, settings):
    url = "https://example.com/ru.txt"
    text = "Привет, мир! Небо голубое из-за рэлеевского рассеяния."
    site.on("GET", url, site.bytes_reply(text.encode("cp1251"), content_type="text/plain; charset=windows-1251"))
    page = await read_web_page(url, settings)
    assert page.text == text


# =============================================================================== redirects
async def test_redirects_are_followed_and_every_hop_is_checked(public, site, settings):
    site.on("GET", "https://example.com/old", site.bytes_reply(status=301, content_type=None,
                                                               headers={"location": "/moved"}))
    site.on("GET", "https://example.com/moved", site.bytes_reply(status=302, content_type=None,
                                                                 headers={"location": "https://www.example.org/final"}))
    site.on("GET", "https://www.example.org/final", site.bytes_reply(b"Final page text.", content_type="text/plain"))
    page = await read_web_page("https://example.com/old", settings)
    assert (page.url, page.final_url, page.text) == ("https://example.com/old", "https://www.example.org/final",
                                                     "Final page text.")
    assert public.hosts == ["example.com", "example.com", "www.example.org"]


@pytest.mark.parametrize("location", [
    "http://intranet.corp/admin", "http://169.254.169.254/latest/meta-data/", "http://[::1]:9/",
    "http://localhost:9/", "file:///etc/passwd",
])
async def test_redirect_to_a_non_public_target_is_blocked(public, site, settings, fetcher, location):
    public.add("intranet.corp", "10.0.0.8").add("localhost", "127.0.0.1", "::1")
    site.on("GET", URL, site.bytes_reply(status=302, content_type=None, headers={"location": location}))
    client = fetcher()
    with pytest.raises(UnsafeUrlError):
        await read_web_page(URL, settings, client=client)
    assert site.urls == [URL]  # the private target was never requested
    assert client.calls == []  # and never handed to the fallback


def _redirect_chain(site, hops: int) -> None:
    for i in range(hops):
        site.on("GET", f"https://example.com/r{i}", site.bytes_reply(status=302, content_type=None,
                                                                     headers={"location": f"/r{i + 1}"}))
    site.on("GET", f"https://example.com/r{hops}", site.bytes_reply(b"arrived", content_type="text/plain"))


async def test_five_redirects_are_allowed(public, site, settings):
    _redirect_chain(site, MAX_REDIRECTS)
    page = await read_web_page("https://example.com/r0", settings)
    assert (page.final_url, page.text) == (f"https://example.com/r{MAX_REDIRECTS}", "arrived")
    assert len(site.requests) == MAX_REDIRECTS + 1


async def test_more_than_five_redirects_fail(public, site, settings):
    _redirect_chain(site, MAX_REDIRECTS + 1)
    with pytest.raises(WebPageError, match=r"too many redirects \(>5\)"):
        await read_web_page("https://example.com/r0", settings)
    assert len(site.requests) == MAX_REDIRECTS + 1  # the 6th Location is never followed


async def test_redirect_without_location_fails(public, site, settings):
    site.on("GET", URL, site.bytes_reply(status=302, content_type=None))
    with pytest.raises(WebPageError, match=f"redirect without Location from {URL}"):
        await read_web_page(URL, settings)


# =============================================================================== size limit
async def test_size_limit_is_enforced_while_streaming(public, site, settings):
    small = settings.model_copy(update={"web_page_max_bytes": 10_000})
    produced: list[int] = []

    async def endless():
        for i in range(1000):  # ~1 MB if it were read to the end
            produced.append(i)
            yield b"x" * 1024

    site.on("GET", URL, site.bytes_reply(endless, content_type="text/plain"))
    with pytest.raises(WebPageError, match="page is larger than 10000 bytes"):
        await read_web_page(URL, small)
    assert len(produced) < 20  # reading stopped right after the limit


async def test_page_exactly_at_the_size_limit_is_accepted(public, site, settings):
    small = settings.model_copy(update={"web_page_max_bytes": 10_000})
    site.on("GET", URL, site.bytes_reply(b"y" * 10_000, content_type="text/plain"))
    assert len((await read_web_page(URL, small)).text) == 10_000


async def test_oversized_page_is_read_through_web_fetch_when_available(public, site, settings, fetcher):
    small = settings.model_copy(update={"web_page_max_bytes": 10_000})
    site.on("GET", URL, site.bytes_reply(b"z" * 20_000, content_type="text/plain"))
    client = fetcher()
    page = await read_web_page(URL, small, client=client)
    assert page.source == "openrouter_web_fetch"
    assert client.calls == [URL]


# =============================================================================== fallback to web_fetch
@pytest.mark.parametrize("status", [403, 429, 503])
async def test_blocked_direct_fetch_falls_back_to_web_fetch(public, site, settings, fetcher, status):
    site.on("GET", URL, site.bytes_reply(b"<html>Access denied</html>", status=status, content_type="text/html"))
    client = fetcher(text="  Article text via OpenRouter.  \n")
    page = await read_web_page(URL, settings, client=client)
    assert page == WebPage(URL, URL, "", "Article text via OpenRouter.", "text/plain", "openrouter_web_fetch")
    assert client.calls == [URL]


async def test_javascript_only_page_falls_back_to_web_fetch(public, site, settings, fetcher):
    site.on("GET", URL, site.bytes_reply(JS_ONLY_HTML.encode(), content_type="text/html"))
    client = fetcher()
    page = await read_web_page(URL, settings, client=client)
    assert page.source == "openrouter_web_fetch"
    assert page.text == "Text fetched through OpenRouter web_fetch."
    assert client.calls == [URL]


async def test_pdf_falls_back_to_web_fetch(public, site, settings, fetcher):
    url = "https://docs.example.net/report.pdf"
    site.on("GET", url, site.bytes_reply(b"%PDF-1.7\n%binary", content_type="application/pdf"))
    client = fetcher(text="Annual report: revenue grew 12%.")
    page = await read_web_page(url, settings, client=client)
    assert page == WebPage(url, url, "", "Annual report: revenue grew 12%.", "text/plain", "openrouter_web_fetch")


@pytest.mark.parametrize("error", [httpx.ConnectError("connection refused"), httpx.ReadTimeout("read timed out")])
async def test_transport_error_falls_back_to_web_fetch(public, site, settings, fetcher, error):
    site.on("GET", URL, error)
    client = fetcher()
    assert (await read_web_page(URL, settings, client=client)).source == "openrouter_web_fetch"
    with pytest.raises(WebPageError, match=f"cannot read {URL}: direct fetch failed"):
        await read_web_page(URL, settings)


@pytest.mark.parametrize("status", [404, 410])
async def test_missing_page_raises_without_fallback(public, site, settings, fetcher, status):
    site.on("GET", URL, site.bytes_reply(b"not here", status=status, content_type="text/html"))
    client = fetcher()
    with pytest.raises(WebPageError, match=f"{URL} returned HTTP {status}"):
        await read_web_page(URL, settings, client=client)
    assert client.calls == []


@pytest.mark.parametrize(("status", "content", "content_type", "reason"), [
    (403, b"denied", "text/html", "the site answered HTTP 403 to a direct fetch"),
    (200, JS_ONLY_HTML.encode(), "text/html", "the page has almost no readable text without JavaScript"),
    (200, b"%PDF-1.7", "application/pdf", "content type 'application/pdf' needs server-side extraction"),
], ids=["blocked", "javascript-only", "pdf"])
async def test_without_a_client_there_is_no_fallback(public, site, settings, status, content, content_type, reason):
    site.on("GET", URL, site.bytes_reply(content, status=status, content_type=content_type))
    with pytest.raises(WebPageError, match=f"cannot read {URL}: {reason}"):
        await read_web_page(URL, settings, client=None)


async def test_fallback_error_is_propagated(public, site, settings, fetcher):
    site.on("GET", URL, site.bytes_reply(b"denied", status=403, content_type="text/html"))
    error = OpenRouterError(f"web_fetch could not retrieve {URL}")
    with pytest.raises(WebPageError, match=(f"cannot read {URL}: the site answered HTTP 403 to a direct fetch; "
                                            f"OpenRouter web_fetch also failed: web_fetch could not retrieve")) as info:
        await read_web_page(URL, settings, client=fetcher(error=error))
    assert info.value.__cause__ is error


async def test_fallback_without_text_raises(public, site, settings, fetcher):
    site.on("GET", URL, site.bytes_reply(b"denied", status=403, content_type="text/html"))
    with pytest.raises(WebPageError, match="OpenRouter web_fetch returned no text"):
        await read_web_page(URL, settings, client=fetcher(text="  \n"))


@pytest.mark.parametrize("url", [
    "http://localhost/admin", "http://127.0.0.1:9/", "http://[::1]/", "http://169.254.169.254/latest/meta-data/",
    "file:///etc/passwd", "gopher://example.com/", "http://user:pw@example.com/",
])
async def test_unsafe_urls_are_never_sent_to_the_fallback(public, site, settings, fetcher, url):
    public.add("localhost", "127.0.0.1", "::1")
    client = fetcher()
    with pytest.raises(UnsafeUrlError):
        await read_web_page(url, settings, client=client)
    assert client.calls == []
    assert site.requests == []

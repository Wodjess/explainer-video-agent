"""OpenRouterClient.web_search / web_fetch and the pure helpers _citations, _absolute, _split_for_tts."""

from __future__ import annotations

import re

import pytest

from app.openrouter import OpenRouterError, _absolute, _citations, _split_for_tts
from app.prompts import SEARCH_SYSTEM_PROMPT

CHAT = "/api/v1/chat/completions"
QUERY = "why is the sky blue"

NESTED = [
    {"type": "url_citation", "url_citation": {"url": "https://a.example/rayleigh", "title": "  Rayleigh scattering ",
                                              "start_index": 0, "end_index": 40}},
    {"type": "url_citation", "url_citation": {"url": "https://a.example/rayleigh", "title": "duplicate"}},
]
FLAT = [
    {"type": "url_citation", "url": "https://b.example/sky", "title": "Sky colour"},
    {"type": "url_citation", "url": "https://a.example/rayleigh", "title": "duplicate again"},
]
SOURCES = [{"title": "Rayleigh scattering", "url": "https://a.example/rayleigh"},
           {"title": "Sky colour", "url": "https://b.example/sky"}]


# ----------------------------------------------------------------------------- web_search
async def test_web_search_uses_the_exa_server_tool(orc, router):
    router.on("POST", CHAT, router.chat_reply("  - Blue light scatters most.\nSources: ...  ",
                                              annotations=NESTED + FLAT))
    result = await orc.web_search(QUERY, max_results=3)
    (body,) = router.bodies("POST", CHAT)
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    assert body["tools"] == [{"type": "openrouter:web_search", "parameters": {"engine": "exa", "max_results": 3}}]
    assert "plugins" not in body
    assert body["messages"] == [
        {"role": "system", "content": SEARCH_SYSTEM_PROMPT + " Always run a web search before answering."},
        {"role": "user", "content": QUERY},
    ]
    assert result == {"query": QUERY, "digest": "- Blue light scatters most.\nSources: ...", "sources": SOURCES}


async def test_web_search_falls_back_to_the_web_plugin_when_the_tool_is_refused(orc, router, clock):
    router.on("POST", CHAT,
              router.json_reply({"error": {"message": "Tool type openrouter:web_search is not supported"}},
                                status=400),
              router.chat_reply("Plugin digest", annotations=FLAT))
    result = await orc.web_search(QUERY, max_results=4)
    first, second = router.bodies("POST", CHAT)
    assert first["tools"][0]["type"] == "openrouter:web_search"
    assert second["plugins"] == [{"id": "web", "engine": "exa", "max_results": 4}]
    assert "tools" not in second
    assert second["messages"] == first["messages"]
    assert result == {"query": QUERY, "digest": "Plugin digest",
                      "sources": [{"title": "Sky colour", "url": "https://b.example/sky"},
                                  {"title": "duplicate again", "url": "https://a.example/rayleigh"}]}
    assert clock.sleeps == []  # a 400 is not retried


async def test_web_search_falls_back_when_the_tool_did_not_search(orc, router):
    router.on("POST", CHAT, router.chat_reply("Answer from memory, no citations."),
              router.chat_reply("Searched digest", annotations=NESTED))
    result = await orc.web_search(QUERY)
    first, second = router.bodies("POST", CHAT)
    assert "tools" in first and "plugins" not in first
    assert second["plugins"] == [{"id": "web", "engine": "exa", "max_results": 5}]
    assert result["digest"] == "Searched digest"
    assert result["sources"] == [{"title": "Rayleigh scattering", "url": "https://a.example/rayleigh"}]


async def test_web_search_without_citations_anywhere_returns_the_plugin_digest(orc, router):
    router.on("POST", CHAT, router.chat_reply("no citations"), router.chat_reply("plugin answer"))
    result = await orc.web_search(QUERY)
    assert result == {"query": QUERY, "digest": "plugin answer", "sources": []}
    assert len(router.requests) == 2


async def test_web_search_caps_sources_at_twice_max_results(orc, router):
    many = [{"type": "url_citation", "url": f"https://s{i}.example/", "title": f"S{i}"} for i in range(9)]
    router.on("POST", CHAT, router.chat_reply("digest", annotations=many))
    result = await orc.web_search(QUERY, max_results=2)
    assert [s["url"] for s in result["sources"]] == [f"https://s{i}.example/" for i in range(4)]


async def test_web_search_raises_when_the_fallback_fails_too(orc, router):
    router.on("POST", CHAT, router.json_reply({"error": {"message": "invalid model"}}, status=400))
    with pytest.raises(OpenRouterError, match="HTTP 400: invalid model"):
        await orc.web_search(QUERY)
    assert len(router.requests) == 2


# ----------------------------------------------------------------------------- web_fetch
async def test_web_fetch_uses_the_exa_fetch_tool(orc, router):
    router.on("POST", CHAT, router.chat_reply("\n# Annual report\nRevenue grew 12%.\n"))
    text = await orc.web_fetch("https://example.com/report.pdf", max_words=1500)
    assert text == "# Annual report\nRevenue grew 12%."
    (body,) = router.bodies("POST", CHAT)
    assert body["tools"] == [{"type": "openrouter:web_fetch",
                              "parameters": {"engine": "exa", "max_uses": 2, "max_content_tokens": 30000}}]
    assert body["model"] == "z-ai/glm-5.3-flash"
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    system, user = body["messages"]
    assert system["role"] == "system"
    assert "about 1500 words" in system["content"]
    assert "FETCH_FAILED" in system["content"]
    assert user == {"role": "user", "content": "https://example.com/report.pdf"}


@pytest.mark.parametrize("reply", ["FETCH_FAILED", "  FETCH_FAILED\n"])
async def test_web_fetch_failed_reply_raises(orc, router, reply):
    router.on("POST", CHAT, router.chat_reply(reply))
    with pytest.raises(OpenRouterError, match="web_fetch could not retrieve https://example.com/x"):
        await orc.web_fetch("https://example.com/x")


# ----------------------------------------------------------------------------- _citations
def test_citations_reads_nested_and_flat_shapes_and_deduplicates():
    data = {"choices": [{"message": {"annotations": NESTED + FLAT}}]}
    assert _citations(data) == SOURCES


def test_citations_skips_other_annotations_and_bad_entries():
    data = {"choices": [
        {"message": {"annotations": [
            "not-a-dict",
            {"type": "file", "file": {"url": "https://ignored.example/"}},
            {"type": "url_citation", "url_citation": {"title": "no url"}},
            {"type": "url_citation", "url_citation": {"url": "https://c.example/", "title": None}},
        ]}},
        {"message": None},
        {"message": {"annotations": None}},
        {"message": {"annotations": [{"type": "url_citation", "url": "https://d.example/"}]}},
    ]}
    assert _citations(data) == [{"title": "", "url": "https://c.example/"}, {"title": "", "url": "https://d.example/"}]


@pytest.mark.parametrize("data", [None, {}, {"choices": None}, {"choices": []}])
def test_citations_of_empty_responses(data):
    assert _citations(data) == []


# ----------------------------------------------------------------------------- _absolute
@pytest.mark.parametrize(("url", "base", "expected"), [
    ("https://cdn.example/a.mp4?sig=1", "https://openrouter.ai/api/v1", "https://cdn.example/a.mp4?sig=1"),
    ("http://cdn.example/a.mp4", "https://openrouter.ai/api/v1", "http://cdn.example/a.mp4"),
    ("/api/v1/videos/j/content?index=0", "https://openrouter.ai/api/v1",
     "https://openrouter.ai/api/v1/videos/j/content?index=0"),
    ("api/v1/videos/j/content", "https://openrouter.ai/api/v1/", "https://openrouter.ai/api/v1/videos/j/content"),
    ("/files/x", "http://localhost:8080/", "http://localhost:8080/files/x"),
])
def test_absolute(url, base, expected):
    assert _absolute(url, base) == expected


# ----------------------------------------------------------------------------- _split_for_tts
def test_split_keeps_short_text_untouched():
    text = "  Short narration, kept exactly as it is.  "
    assert _split_for_tts(text, 1200) == [text]
    assert _split_for_tts("x" * 50, 50) == ["x" * 50]


def test_split_packs_whole_sentences_up_to_the_limit():
    sentences = ["Alpha is first.", "Bravo comes next!", "Charlie asks why?", "Delta ends…", "Echo closes."]
    text = " ".join(sentences)
    chunks = _split_for_tts(text, 40)
    assert chunks == ["Alpha is first. Bravo comes next!", "Charlie asks why? Delta ends…", "Echo closes."]
    assert " ".join(chunks) == text


def test_split_on_cjk_and_fullwidth_punctuation():
    text = "第一句话很长很长。 第二句话也很长！ 第三句话呢？ 结束。"
    chunks = _split_for_tts(text, 12)
    assert chunks == ["第一句话很长很长。", "第二句话也很长！", "第三句话呢？ 结束。"]


def test_split_never_exceeds_the_limit_and_keeps_every_word():
    words = [f"w{i}" for i in range(300)]
    text = ". ".join(" ".join(words[i:i + 7]) for i in range(0, 300, 7)) + "."
    chunks = _split_for_tts(text, 60)
    assert all(0 < len(chunk) <= 60 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_giant_sentence_is_hard_split_on_spaces():
    giant = " ".join(f"word{i:03d}" for i in range(100))  # 799 chars, no sentence boundary
    chunks = _split_for_tts(giant, 100)
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert all(re.fullmatch(r"word\d{3}( word\d{3})*", chunk) for chunk in chunks)  # no word is cut
    assert " ".join(chunks) == giant


def test_pending_text_is_flushed_before_a_giant_sentence():
    head = "Short intro sentence."
    giant = " ".join(["long"] * 40)  # 199 chars
    tail = "Short outro."
    chunks = _split_for_tts(f"{head} {giant}. {tail}", 60)
    assert chunks[0] == head
    assert chunks[-1].endswith("Short outro.")
    assert " ".join(chunks) == f"{head} {giant}. {tail}"
    assert all(len(chunk) <= 60 for chunk in chunks)


def test_word_longer_than_the_limit_is_cut_at_the_limit():
    chunks = _split_for_tts("a" * 250, 100)
    assert chunks == ["a" * 100, "a" * 100, "a" * 50]

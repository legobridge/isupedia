import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from telegram import Chat, Message, MessageEntity, User
from telegram.error import BadRequest

import bot
from bot import Page, Ranking, WikiClient, WikiError


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(bot.asyncio, "sleep", sleep)
    return sleep


def info(id, title, **extra):
    return {"pageid": id, "ns": 0, "title": title, "fullurl": f"https://w/{id}", **extra}


def pages_response(*pages):
    return httpx.Response(200, json={"query": {"pages": list(pages)}})


def wiki_with(handler):
    return WikiClient(transport=httpx.MockTransport(handler))


def ai_ranking(*matches, web_url=None):
    annotations = [SimpleNamespace(url=web_url)] if web_url else []
    message = SimpleNamespace(
        type="message", content=[SimpleNamespace(annotations=annotations)]
    )
    create = AsyncMock(return_value=SimpleNamespace(output=[message]))
    parse = AsyncMock(
        return_value=SimpleNamespace(output_parsed=Ranking(matches=list(matches)))
    )
    ai = SimpleNamespace(responses=SimpleNamespace(parse=parse, create=create))
    ai.with_options = lambda **_: ai
    return ai


# --- Wikipedia client ------------------------------------------------------
def test_retries_and_honours_retry_after(sleeps):
    replies = [
        httpx.Response(429, headers={"Retry-After": "7"}),
        pages_response(info(1, "A")),
    ]
    page = asyncio.run(wiki_with(lambda _: replies.pop(0)).get_page("A"))
    assert page.title == "A"
    sleeps.assert_awaited_once_with(7.0)


def test_gives_up_when_retry_after_is_long(sleeps):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "600"})

    with pytest.raises(WikiError):
        asyncio.run(wiki_with(handler).get_page("A"))
    assert len(calls) == 1
    sleeps.assert_not_awaited()


@pytest.mark.parametrize("reply", [
    httpx.Response(503),
    httpx.Response(200, text="<html>not json"),
    httpx.Response(403),
    httpx.Response(200, json={"error": {"code": "badvalue"}}),
])
def test_bad_replies_become_wiki_errors(reply):
    with pytest.raises(WikiError):
        asyncio.run(wiki_with(lambda _: reply).get_page("A"))


def test_timeouts_become_wiki_errors():
    def handler(request):
        raise httpx.ConnectTimeout("slow", request=request)

    with pytest.raises(WikiError):
        asyncio.run(wiki_with(handler).get_page("A"))


@pytest.mark.parametrize("body", [
    {"pages": [{"ns": 0, "title": "X", "missing": True}]},
    {"pages": [{"ns": -1, "title": "Special:Random", "special": True}]},
    {"interwiki": [{"title": "fr:Paris", "iw": "fr"}]},
])
def test_non_articles_are_not_found(body):
    wiki = wiki_with(lambda _: httpx.Response(200, json={"query": body}))
    assert asyncio.run(wiki.get_page("X")) is None


@pytest.mark.parametrize("title", ["C#", "a|b", "[x]"])
def test_unsafe_titles_are_not_looked_up_directly(title):
    def handler(request):
        raise AssertionError("should not be called")

    assert asyncio.run(wiki_with(handler).get_page(title)) is None


# --- Resolution ------------------------------------------------------------
def mercury_wiki(request):
    q = request.url.params
    if q.get("generator") == "links":
        return pages_response(
            info(1, "Mercury (planet)"), info(2, "Mercury (element)"),
            info(3, "Freddie Mercury"),
        )
    if q.get("generator") == "search":
        return pages_response(info(3, "Freddie Mercury", index=2),
                              info(1, "Mercury (planet)", index=1))
    if q.get("pageids") == "2":
        return pages_response(info(2, "Mercury (element)", extract="Hg."))
    if q.get("titles") == "Mercury":
        return pages_response(info(9, "Mercury", pageprops={"disambiguation": ""}))
    if q.get("titles") == "Found It":
        return pages_response(info(7, "Found It"))
    return pages_response({"ns": 0, "title": "?", "missing": True})


def resolve(ai, topic="Mercury"):
    return asyncio.run(bot.resolve_topic(wiki_with(mercury_wiki), ai, topic))


def test_direct_hit_skips_openai():
    ai = ai_ranking()
    assert resolve(ai, "Found It").page.id == 7
    ai.responses.parse.assert_not_awaited()


def test_ranking_picks_best_and_offers_the_rest():
    # -1, 99 and the repeat are all invalid and must be ignored
    result = resolve(ai_ranking(-1, 1, 99, 0, 1))
    assert result.page.title == "Mercury (element)"
    assert [p.id for p in result.alternatives] == [1]


def test_no_match_falls_back_to_web_search():
    ai = ai_ranking(web_url="https://en.wikipedia.org/wiki/Found_It?utm_source=openai")
    assert resolve(ai).page.id == 7


def test_nothing_found():
    result = resolve(ai_ranking())
    assert result.page is None and result.alternatives == []


@pytest.mark.parametrize("failure", [
    openai.OpenAIError("down"), ValueError("junk"),
])
def test_openai_failure_offers_search_results(failure):
    ai = ai_ranking()
    ai.responses.parse.side_effect = failure
    result = resolve(ai)
    assert result.page is None
    assert [p.id for p in result.alternatives] == [1, 3]


BUSY = {"error": {"code": "cirrussearch-too-busy-error"}}


def busy_search_wiki(request):
    if request.url.params.get("generator") == "search":
        return httpx.Response(200, json=BUSY)
    return mercury_wiki(request)


def test_busy_search_is_retried(sleeps):
    replies = [httpx.Response(200, json=BUSY), pages_response(info(1, "A", index=1))]
    found = asyncio.run(wiki_with(lambda _: replies.pop(0)).search("a"))
    assert [p.title for p in found] == ["A"]
    sleeps.assert_awaited_once()


def test_web_search_covers_for_busy_wikipedia_search():
    ai = ai_ranking(web_url="https://en.wikipedia.org/wiki/Found_It")
    wiki = wiki_with(busy_search_wiki)
    assert asyncio.run(bot.resolve_topic(wiki, ai, "found it")).page.id == 7


@pytest.mark.parametrize("ai_error", [None, openai.OpenAIError("down")])
def test_busy_search_is_reported_if_nothing_else_works(ai_error):
    ai = ai_ranking()
    ai.responses.create.side_effect = ai_error
    with pytest.raises(WikiError):
        asyncio.run(bot.resolve_topic(wiki_with(busy_search_wiki), ai, "found it"))


def test_openai_and_search_both_down_still_offers_links():
    ai = ai_ranking()
    ai.responses.parse.side_effect = openai.OpenAIError("down")
    result = asyncio.run(bot.resolve_topic(wiki_with(busy_search_wiki), ai, "Mercury"))
    assert [p.id for p in result.alternatives] == [1, 2, 3]


def test_web_search_landing_on_a_list_page_picks_from_it():
    ai = ai_ranking(web_url="https://en.wikipedia.org/wiki/Mercury")
    # Nothing fits among the search results, then the second list option does.
    ai.responses.parse.side_effect = [
        SimpleNamespace(output_parsed=Ranking(matches=[])),
        SimpleNamespace(output_parsed=Ranking(matches=[1, 0])),
    ]
    result = resolve(ai, "that metal")
    assert result.page.title == "Mercury (element)"
    assert [p.id for p in result.alternatives] == [1]


def test_title_from_url():
    assert bot.title_from_url("https://en.wikipedia.org/wiki/Caf%C3%A9_X#a") == "Café X"
    assert bot.title_from_url("https://evil.com/en.wikipedia.org/wiki/X") is None


# --- Formatting ------------------------------------------------------------
def test_trim_skips_abbreviations():
    text = ("Dr. Martin Luther King Jr. was a minister. "
            "He was born in the U.S. in 1929 and led a very long movement.")
    assert bot.trim_summary(text, 70) == "Dr. Martin Luther King Jr. was a minister."


def test_trim_uses_ellipsis_without_a_sentence_end():
    out = bot.trim_summary("Dr. Martin Luther King Jr. was an American minister", 40)
    assert out == "Dr. Martin Luther King Jr. was an…"


def test_trim_leaves_decimals_and_short_text_alone():
    assert bot.trim_summary("Short.", 100) == "Short."
    assert bot.trim_summary("One two three. Pi is 3.14159 or so", 23) == "One two three."


@pytest.mark.parametrize("char", ["a", "𝄞", "<"])
def test_captions_fit_telegram_limit(char):
    page = Page(1, "T<b>", summary=(char * 9 + " ") * 500, description="d & d")
    text = bot.format_page(page)
    assert text.startswith("<b>T&lt;b&gt;</b>\n<i>d &amp; d</i>")
    visible = bot.html.unescape(bot.re.sub(r"</?[bi]>", "", text))
    assert bot.utf16_len(visible) <= 1024


# --- Handlers --------------------------------------------------------------
def fake_message():
    message = AsyncMock(spec=Message)
    return message


def test_rejected_photo_falls_back_to_text():
    message = fake_message()
    message.reply_photo.side_effect = BadRequest("wrong file")
    asyncio.run(bot.send_page(message, Page(1, "A", "https://w/1", thumbnail="https://t")))
    message.reply_text.assert_awaited_once()


def test_wiki_outage_is_reported_to_the_user():
    message = fake_message()
    update = bot.Update(1, message=message)
    asyncio.run(bot.on_error(update, SimpleNamespace(error=WikiError("down"))))
    assert "Wikipedia isn't responding" in message.reply_text.await_args.args[0]


def test_commands_reach_their_handlers():
    """Route real updates through the app, as Telegram would deliver them."""
    app = bot.build_app("1:x")
    app.bot._bot_user = bot_user = User(1, "Isu", True, username="isu_bot")
    app.bot._bot_initialized = True

    def matches(text, edited=False):
        entity = MessageEntity("bot_command", 0, len(text.split()[0]))
        message = Message(1, datetime.now(timezone.utc), Chat(1, "group"),
                          from_user=bot_user, text=text, entities=[entity])
        message.set_bot(app.bot)
        kind = "edited_message" if edited else "message"
        update = bot.Update(1, **{kind: message})
        for handler in app.handlers[0]:
            check = handler.check_update(update)
            if check:
                return handler.callback, check[0]
        return None

    assert matches("/isu@isu_bot black holes") == (bot.get_wiki, ["black", "holes"])
    assert matches("/isu@other_bot black holes") is None
    assert matches("/isu black holes", edited=True) is None
    assert matches("/random") == (bot.random_article, [])
    assert matches("/help") == (bot.help_command, [])

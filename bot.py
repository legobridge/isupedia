import asyncio
import html
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
import openai
from pydantic import BaseModel, ValidationError
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQueryResultArticle,
    InputTextMessageContent,
    Message,
    Update,
)
from telegram.constants import MessageLimit, ParseMode
from telegram.error import BadRequest, TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    InlineQueryHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
# httpx logs full request URLs at INFO, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_TOPIC_LEN: int = 50
MAX_ALTERNATIVES: int = 4
INLINE_RESULTS: int = 8
INLINE_CACHE_SECONDS: int = 300
THUMB_SIZE: int = 500
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-6-luna")
WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "IsupediaBot/2.0 (kushal.agrawal@u.northwestern.edu)"

WIKI_MAX_TRIES: int = 3
WIKI_MAX_WAIT: float = 10.0
RETRY_STATUSES = {429, 500, 502, 503, 504}

# Characters that can't appear in a title, or that the API would treat specially
# (e.g. "a|b" is two titles, and "C#" is the page "C").
UNSAFE_TITLE_CHARS = re.compile(r"[#<>\[\]|{}]")


# ---------------------------------------------------------------------------
# Wikipedia
# ---------------------------------------------------------------------------
class WikiError(Exception):
    """Wikipedia could not be reached or returned an error."""


@dataclass(frozen=True)
class Page:
    id: int
    title: str
    url: str = ""
    summary: str = ""
    description: str = ""
    thumbnail: str | None = None
    is_disambiguation: bool = False


def parse_page(info: dict[str, Any]) -> Page | None:
    """Convert an API page object to a Page, or None if it isn't an article."""
    if info.get("ns") != 0 or "pageid" not in info:
        return None
    return Page(
        id=info["pageid"],
        title=info["title"],
        url=info.get("fullurl", ""),
        summary=re.sub(r"\n+", "\n\n", info.get("extract", "").strip()),
        description=info.get("description", ""),
        thumbnail=info.get("thumbnail", {}).get("source"),
        is_disambiguation="disambiguation" in info.get("pageprops", {}),
    )


class WikiClient:
    """Minimal async client for the MediaWiki API."""

    FULL = {
        "prop": "extracts|pageimages|info|pageprops|description",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": "max",
        "pithumbsize": THUMB_SIZE,
        "pilimit": "max",
        "inprop": "url",
        "ppprop": "disambiguation",
    }
    BRIEF = {"prop": "pageprops|description", "ppprop": "disambiguation"}

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, timeout=10, transport=transport
        )
        # Wikimedia asks clients to keep concurrency low.
        self._slots = asyncio.Semaphore(3)

    async def close(self) -> None:
        await self._http.aclose()

    async def _query(self, **params: Any) -> list[Page]:
        """Run a query and return its articles, in search order if there is one."""
        params |= {
            "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        }
        data = await self._get(params)
        infos = data.get("query", {}).get("pages", [])
        infos.sort(key=lambda info: info.get("index", 0))
        return [page for info in infos if (page := parse_page(info))]

    async def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(1, WIKI_MAX_TRIES + 1):
            wait = 2.0 ** (attempt - 1)
            try:
                async with self._slots:
                    resp = await self._http.get(WIKI_API_URL, params=params)
                if resp.status_code in RETRY_STATUSES:
                    problem = f"HTTP {resp.status_code}"
                    retry_after = resp.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        wait = max(wait, float(retry_after))
                else:
                    resp.raise_for_status()
                    data = resp.json()
                    if "error" not in data:
                        return data
                    problem = f"API error {data['error'].get('code')}"
                    if data["error"].get("code") not in {"ratelimited", "maxlag"}:
                        raise WikiError(problem)
            except httpx.HTTPStatusError as exc:
                raise WikiError(f"HTTP {exc.response.status_code}") from exc
            except (httpx.HTTPError, ValueError) as exc:
                problem = repr(exc)

            logger.warning("Wikipedia attempt %s failed: %s", attempt, problem)
            # Retrying sooner than we were told to would only prolong a rate limit.
            if attempt == WIKI_MAX_TRIES or wait > WIKI_MAX_WAIT:
                break
            await asyncio.sleep(wait)
        raise WikiError(problem)

    async def get_page(self, title: str) -> Page | None:
        if UNSAFE_TITLE_CHARS.search(title):
            return None
        pages = await self._query(titles=title, **self.FULL)
        return pages[0] if pages else None

    async def get_page_by_id(self, page_id: int) -> Page | None:
        pages = await self._query(pageids=page_id, **self.FULL)
        return pages[0] if pages else None

    async def search(self, text: str, limit: int = 10) -> list[Page]:
        pages = await self._query(
            generator="search", gsrsearch=text, gsrlimit=limit, **self.BRIEF
        )
        return [p for p in pages if not p.is_disambiguation]

    async def disambiguation_options(self, page: Page) -> list[Page]:
        """Every article linked from a disambiguation page, with descriptions."""
        pages = await self._query(
            generator="links", pageids=page.id, gplnamespace=0, gpllimit="max",
            **self.BRIEF,
        )
        return [p for p in pages if not p.is_disambiguation]


    async def suggest(self, text: str, limit: int = INLINE_RESULTS) -> list[Page]:
        """Full pages matching partially typed *text*, for inline mode."""
        pages = await self._query(
            generator="prefixsearch", gpssearch=text, gpslimit=limit, **self.FULL
        )
        if not pages:
            pages = await self._query(
                generator="search", gsrsearch=text, gsrlimit=limit, **self.FULL
            )
        return [p for p in pages if not p.is_disambiguation]

    async def random_page(self) -> Page | None:
        # Ask for a few, since some will be disambiguation pages.
        pages = await self._query(
            generator="random", grnnamespace=0, grnlimit=5, **self.FULL
        )
        return next((p for p in pages if p.summary and not p.is_disambiguation), None)


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
class Ranking(BaseModel):
    """Option numbers relevant to the query, best first. Empty if none are."""

    matches: list[int]


async def rank_options(
    ai: openai.AsyncOpenAI, topic: str, options: list[Page]
) -> list[Page]:
    """Ask the model which *options* fit *topic*, best first."""
    options_str = "\n".join(
        f"{i}: {p.title} - {p.description or 'no description'}"
        for i, p in enumerate(options)
    )
    response = await ai.responses.parse(
        model=OPENAI_MODEL,
        instructions=(
            "You match a user's query to Wikipedia articles. From the numbered "
            "options, return the numbers of the articles the user most likely "
            f"wants, best first, at most {MAX_ALTERNATIVES + 1}. The first is shown "
            "straight away; the rest are offered as alternatives, so only include "
            "plausible ones. Return an empty list if no option fits the query."
        ),
        input=f"Query: {topic}\n\nOptions:\n{options_str}",
        reasoning={"effort": "low"},
        text_format=Ranking,
    )
    ranking = response.output_parsed
    if ranking is None:
        raise ValueError("Model returned no ranking")
    # Drop repeats and numbers that aren't in the list.
    numbers = [n for n in dict.fromkeys(ranking.matches) if 0 <= n < len(options)]
    if ranking.matches and not numbers:
        raise ValueError(f"Model returned only invalid options: {ranking.matches}")
    chosen = [options[n] for n in numbers[: MAX_ALTERNATIVES + 1]]
    logger.info("Ranking for '%s': %s", topic, [p.title for p in chosen])
    return chosen


def title_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.hostname not in {"en.wikipedia.org", "en.m.wikipedia.org"}:
        return None
    if not parsed.path.startswith("/wiki/"):
        return None
    return unquote(parsed.path.removeprefix("/wiki/")).replace("_", " ") or None


async def web_search_title(ai: openai.AsyncOpenAI, topic: str) -> str | None:
    """Use OpenAI web search to find a Wikipedia page title for *topic*."""
    logger.info("Web search fallback for '%s'", topic)
    response = await ai.with_options(timeout=45).responses.create(
        model=OPENAI_MODEL,
        tools=[{
            "type": "web_search",
            "filters": {"allowed_domains": ["en.wikipedia.org"]},
        }],
        input=f"Find the most relevant English Wikipedia article for: {topic}",
    )
    for item in response.output:
        if item.type != "message":
            continue
        for content in item.content:
            for annotation in getattr(content, "annotations", None) or []:
                title = title_from_url(getattr(annotation, "url", ""))
                if title:
                    logger.info("Web search found '%s'", title)
                    return title
    logger.warning("Web search found no Wikipedia page for '%s'", topic)
    return None


# ---------------------------------------------------------------------------
# Topic resolution
# ---------------------------------------------------------------------------
AI_ERRORS = (openai.OpenAIError, ValidationError, ValueError)


@dataclass
class Result:
    """The page to show, if we're confident in one, plus others to offer."""

    page: Page | None = None
    alternatives: list[Page] = field(default_factory=list)


async def resolve_topic(
    wiki: WikiClient, ai: openai.AsyncOpenAI, topic: str
) -> Result:
    """Find the best page for *topic*, still offering options if OpenAI is down."""
    page = await wiki.get_page(topic)
    if page and not page.is_disambiguation:
        return Result(page)

    if page:
        options = await wiki.disambiguation_options(page)
    else:
        options = await wiki.search(topic)

    try:
        if options:
            ranked = await rank_options(ai, topic, options)
            if ranked:
                best = await wiki.get_page_by_id(ranked[0].id)
                if best:
                    return Result(best, ranked[1:])
        title = await web_search_title(ai, topic)
        found = await wiki.get_page(title) if title else None
        if found and not found.is_disambiguation:
            return Result(found)
        return Result()
    except AI_ERRORS:
        logger.exception("OpenAI failed for '%s'; offering search results", topic)
        if page:
            # Links are in no useful order, so let Wikipedia's search rank them.
            options = await wiki.search(topic) or options
        return Result(None, options[:MAX_ALTERNATIVES])


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "jr", "sr", "st", "gen", "col", "lt", "sgt",
    "capt", "rev", "hon", "gov", "sen", "rep", "pres", "vs", "etc", "no", "vol",
    "ca", "c", "fl", "approx", "inc", "ltd", "co", "corp", "mt", "ft", "lit",
}
SENTENCE_END = re.compile(r"""[.!?]["'”’)\]]*(?=\s|$)""")


def utf16_len(text: str) -> int:
    """Length as Telegram counts it."""
    return len(text.encode("utf-16-le")) // 2


def is_sentence_end(text: str, match: re.Match[str]) -> bool:
    if text[match.start()] != ".":
        return True
    words = text[: match.start()].split()
    word = words[-1].strip("(\"'“‘[") if words else ""
    # Reject "Dr.", initials like "J.", and dotted forms like "U.S."
    return not (
        word.lower() in ABBREVIATIONS
        or (len(word) == 1 and word.isalpha())
        or re.fullmatch(r"(?:\w\.)+\w", word)
    )


def trim_summary(summary: str, max_len: int) -> str:
    """Clip *summary* to *max_len* UTF-16 units, at a sentence end if possible."""
    if utf16_len(summary) <= max_len:
        return summary
    clipped = summary.encode("utf-16-le")[: max_len * 2].decode("utf-16-le", "ignore")
    ends = [
        m.end()
        for m in SENTENCE_END.finditer(summary)
        if m.end() <= len(clipped) and is_sentence_end(summary, m)
    ]
    # A very early sentence end would throw away most of the available text.
    if ends and ends[-1] >= len(clipped) // 3:
        return summary[: ends[-1]]
    return clipped[:-1].rsplit(maxsplit=1)[0].rstrip(",;:") + "…"


def format_page(page: Page, max_len: int = MessageLimit.CAPTION_LENGTH) -> str:
    """HTML message for *page*. Telegram's limit applies to the text without tags."""
    header = page.title
    header_html = f"<b>{html.escape(page.title)}</b>"
    if page.description:
        header += f"\n{page.description}"
        header_html += f"\n<i>{html.escape(page.description)}</i>"
    if not page.summary:
        return header_html
    summary = trim_summary(page.summary, max_len - utf16_len(header) - 2)
    return f"{header_html}\n\n{html.escape(summary)}"


def build_keyboard(
    page: Page | None, alternatives: list[Page]
) -> InlineKeyboardMarkup | None:
    rows = []
    if page:
        rows.append([InlineKeyboardButton("Full Article", url=page.url)])
    rows += [
        [InlineKeyboardButton(p.title, callback_data=f"page:{p.id}")]
        for p in alternatives
    ]
    return InlineKeyboardMarkup(rows) if rows else None


# ---------------------------------------------------------------------------
# Telegram handlers
# ---------------------------------------------------------------------------
COMMANDS = [
    ("isu", "Look up a topic on Wikipedia"),
    ("random", "Show a random article"),
    ("help", "How to use this bot"),
]


async def send_page(
    message: Message, page: Page, alternatives: list[Page] | None = None
) -> None:
    text = format_page(page)
    markup = build_keyboard(page, alternatives or [])
    if page.thumbnail:
        try:
            await message.reply_photo(
                page.thumbnail, caption=text, parse_mode=ParseMode.HTML,
                reply_markup=markup,
            )
            return
        except BadRequest as exc:
            # Telegram fetches the image itself and rejects some of them.
            logger.warning("Photo failed for '%s': %s", page.title, exc)
    await message.reply_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start handler: Greets the user."""
    assert update.message is not None
    await update.message.reply_text("Hello, I'm Ishanopedia II! What can I do you for?")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/help handler."""
    assert update.message is not None
    lines = [f"/{name} - {description}" for name, description in COMMANDS]
    lines.append("")
    lines.append("For example: /isu black holes")
    if context.bot.supports_inline_queries:
        lines.append(f"Or type @{context.bot.username} black holes in any chat.")
    await update.message.reply_text("\n".join(lines))


async def random_article(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/random handler."""
    assert update.message is not None
    page = await context.bot_data["wiki"].random_page()
    if page:
        await send_page(update.message, page)
    else:
        await update.message.reply_text("Came up empty. Please try again.")


async def inline_search(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Results for "@botname topic" typed in any chat. Doesn't use OpenAI."""
    query = update.inline_query
    assert query is not None
    topic = query.query.strip()[:MAX_TOPIC_LEN]
    pages = await context.bot_data["wiki"].suggest(topic) if topic else []
    results = [
        InlineQueryResultArticle(
            id=str(page.id),
            title=page.title,
            description=page.description or page.summary[:100],
            thumbnail_url=page.thumbnail,
            input_message_content=InputTextMessageContent(
                format_page(page), parse_mode=ParseMode.HTML
            ),
            reply_markup=build_keyboard(page, []),
        )
        for page in pages
    ]
    try:
        await query.answer(results, cache_time=INLINE_CACHE_SECONDS)
    except BadRequest as exc:
        # Normal while typing: the query expired before we answered.
        logger.info("Inline answer rejected: %s", exc)


async def get_wiki(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/isu command handler."""
    assert update.message is not None
    # context.args excludes the command itself, including the "/isu@botname" form
    topic = " ".join(context.args or [])

    if not topic:
        await update.message.reply_text("Say /isu <topic> and I'll go fetch.")
        return
    if len(topic) > MAX_TOPIC_LEN:
        await update.message.reply_text(
            f"Topic cannot exceed {MAX_TOPIC_LEN} characters."
        )
        return

    logger.info("Topic requested: '%s'", topic)
    result = await resolve_topic(
        context.bot_data["wiki"], context.bot_data["ai"], topic
    )
    if result.page:
        await send_page(update.message, result.page, result.alternatives)
    elif result.alternatives:
        await update.message.reply_text(
            f"I'm not sure which '{topic}' you mean. Is it one of these?",
            reply_markup=build_keyboard(None, result.alternatives),
        )
    else:
        await update.message.reply_text(
            f"Could not find a Wikipedia page for '{topic}'."
        )


async def show_alternative(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A tap on one of the alternative-page buttons."""
    query = update.callback_query
    assert query is not None and query.data is not None
    if not isinstance(query.message, Message):
        await query.answer("That message is too old. Please search again.")
        return
    await query.answer()
    page_id = int(query.data.removeprefix("page:"))
    page = await context.bot_data["wiki"].get_page_by_id(page_id)
    if page:
        await send_page(query.message, page)
    else:
        await query.message.reply_text("That page no longer exists.")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log any unhandled error and tell the user, so failures are never silent."""
    logger.error("Unhandled error", exc_info=context.error)
    if not isinstance(update, Update) or not isinstance(
        update.effective_message, Message
    ):
        return
    if isinstance(context.error, WikiError):
        text = "Wikipedia isn't responding right now. Please try again in a minute."
    else:
        text = "Something went wrong. Please try again."
    try:
        await update.effective_message.reply_text(text)
    except TelegramError:
        logger.exception("Could not report the error to the user")


# ---------------------------------------------------------------------------
# Application bootstrap
# ---------------------------------------------------------------------------
async def on_startup(app: Application) -> None:
    app.bot_data["wiki"] = WikiClient()
    app.bot_data["ai"] = openai.AsyncOpenAI(timeout=20, max_retries=1)
    try:
        await app.bot.set_my_commands(COMMANDS)
    except TelegramError:
        logger.exception("Could not set the command menu")


async def on_shutdown(app: Application) -> None:
    # Absent if startup failed part-way.
    if "wiki" in app.bot_data:
        await app.bot_data["wiki"].close()
    if "ai" in app.bot_data:
        await app.bot_data["ai"].close()


def build_app(token: str) -> Application:
    app = (
        ApplicationBuilder()
        .token(token)
        .concurrent_updates(True)
        .post_init(on_startup)
        .post_shutdown(on_shutdown)
        .build()
    )
    # Only new messages: re-running a command on every edit would be surprising.
    new_message = filters.UpdateType.MESSAGE
    app.add_handler(CommandHandler("start", start, new_message))
    app.add_handler(CommandHandler("isu", get_wiki, new_message))
    app.add_handler(CommandHandler("random", random_article, new_message))
    app.add_handler(CommandHandler("help", help_command, new_message))
    app.add_handler(InlineQueryHandler(inline_search))
    app.add_handler(CallbackQueryHandler(show_alternative, pattern=r"^page:\d+$"))
    app.add_error_handler(on_error)
    return app


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token or not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN and OPENAI_API_KEY must be set in environment variables."
        )
    logger.info("Starting Telegram bot …")
    build_app(token).run_polling(
        allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY, Update.INLINE_QUERY],
        bootstrap_retries=5,
    )


if __name__ == "__main__":
    main()

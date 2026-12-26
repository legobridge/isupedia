import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List
from urllib.parse import unquote, urlparse

import backoff
import openai
import requests
import wikipedia
import wikipedia.wikipedia as _wiki_mod
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (read from environment variables)
# ---------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if TELEGRAM_BOT_TOKEN is None or OPENAI_API_KEY is None:
    raise RuntimeError(
        "TELEGRAM_BOT_TOKEN and OPENAI_API_KEY must be set in environment variables."
    )

# Initialise OpenAI client
client = openai.OpenAI(api_key=OPENAI_API_KEY)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_TOPIC_LEN: int = 50
MAX_SUMMARY_LEN: int = 1_000
THUMB_SIZE: int = 500
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-6-luna")
USER_AGENT = "IsupediaBot/1.0 (kushal.agrawal@u.northwestern.edu)"
HEADERS = {"User-Agent": USER_AGENT}

wikipedia.set_user_agent(USER_AGENT)


@backoff.on_exception(
    backoff.expo,
    (requests.exceptions.JSONDecodeError,),
    max_tries=3,
)
def _logged_wiki_request(params):
    params["format"] = "json"
    if "action" not in params:
        params["action"] = "query"
    headers = {"User-Agent": _wiki_mod.USER_AGENT}
    r = requests.get(_wiki_mod.API_URL, params=params, headers=headers)
    try:
        return r.json()
    except requests.exceptions.JSONDecodeError:
        logger.error(
            "Wiki API non-JSON response: status=%s url=%s body=%r",
            r.status_code, r.url, r.text[:500],
        )
        raise

_wiki_mod._wiki_request = _logged_wiki_request

# ---------------------------------------------------------------------------


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/start handler: Greets the user."""
    assert update.message is not None
    assert update.effective_user is not None
    logger.info("/start invoked by user_id=%s", update.effective_user.id)
    await update.message.reply_text("Hello, I'm Ishanopedia II! What can I do you for?")


def get_page_summaries_concurrently(
    options: List[str], max_len: int = 50
) -> list[Optional[str]]:
    def fetch_summary(title):
        try:
            page = wikipedia.page(title, auto_suggest=False, redirect=True)
            return trim_summary(page.summary, max_len=max_len)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(fetch_summary, title): title for title in options}
        summaries = []
        for future in as_completed(futures):
            summaries.append(future.result())
    ordered_summaries = [None] * len(options)
    for idx, title in enumerate(options):
        for future, fut_title in futures.items():
            if fut_title == title:
                try:
                    ordered_summaries[idx] = future.result()
                except Exception:
                    ordered_summaries[idx] = None
                break
    return ordered_summaries


@backoff.on_exception(
    backoff.expo,
    (AssertionError, ValueError, openai.APIError),
    max_tries=3,
)
def disambiguate_using_gpt(topic: str, options: List[str]) -> Optional[str]:
    """Ask GPT to pick the best Wikipedia page title from *options*."""

    options = [o for o in options if "(disambiguation)" not in o]

    assert options, "The list of options must have at least one option"

    option_summaries = get_page_summaries_concurrently(options, max_len=200)

    options_str = "\n".join(
        f"{i}: '{opt}' - {opt_sum}"
        for i, (opt, opt_sum) in enumerate(zip(options, option_summaries))
    )
    dev_prompt = f"""
    You are an assistant that selects the single most relevant Wikipedia page title for a user query from the numbered list at the end. Use your knowledge to determine which of the pages might be most relevant to the user's query.
    
    Respond **only** with the number. Either the chosen option, or -999 if none of the options seem relevant to the user query.

    {options_str} 
    -999: No good match
    """

    logger.info("Disambiguating '%s' from options: %s", topic, options)
    oai_response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=dev_prompt,
        input=f"Which number is most relevant for the user query '{topic}'? If none of the options are a good match, output -999.",
        reasoning={"effort": "low"}
    )
    logger.info("OpenAI response: %s", oai_response)
    response_words = oai_response.output_text.strip().split()
    assert response_words, "OpenAI response cannot be empty"
    choice = int(response_words[0])
    if choice == -999:
        logger.warning("None of the options are a good match.")
        return None
    chosen_option = options[choice]
    logger.info(
        "Disambiguation selected '%s' for query '%s'", chosen_option, topic
    )
    return chosen_option


def search_wikipedia_via_openai(topic: str) -> Optional[str]:
    """Use OpenAI web search to find a Wikipedia page title for *topic*."""
    logger.info("Web search fallback for '%s'", topic)
    response = client.responses.create(
        model=OPENAI_MODEL,
        tools=[{
            "type": "web_search",
            "filters": {"allowed_domains": ["en.wikipedia.org"]},
        }],
        input=f"Find the most relevant English Wikipedia article for: {topic}",
    )
    logger.info(f"Web search usage: {response.usage}")
    for item in response.output:
        if item.type == "message":
            for content in item.content:
                for ann in getattr(content, "annotations", []):
                    url = getattr(ann, "url", "")
                    if "en.wikipedia.org/wiki/" in url:
                        path = urlparse(url).path
                        title = unquote(path.split("/wiki/")[-1]).replace("_", " ")
                        logger.info("Web search found title: '%s'", title)
                        return title
    logger.warning("Web search found no Wikipedia URL for '%s'", topic)
    return None


def get_wiki_page(topic: str) -> Optional[wikipedia.WikipediaPage]:
    """Return a WikipediaPage, resolving disambiguation or returning *None*."""
    try:
        logger.info("Fetching Wikipedia page for '%s' (direct)", topic)
        return wikipedia.page(topic, auto_suggest=False, redirect=True)
    except wikipedia.DisambiguationError as exc:
        logger.info("DisambiguationError for '%s': %s", topic, exc.options)
        candidates = exc.options
    except wikipedia.PageError:
        logger.info("PageError for '%s'; falling back to wikipedia.search", topic)
        candidates = wikipedia.search(topic)

    if candidates:
        title = disambiguate_using_gpt(topic, candidates)
        if title is not None:
            return wikipedia.page(title, auto_suggest=False, redirect=True)

    title = search_wikipedia_via_openai(topic)
    if title is not None:
        return wikipedia.page(title, auto_suggest=False, redirect=True)
    return None


def get_thumbnail(page: wikipedia.WikipediaPage) -> Optional[str]:
    """Return the thumbnail URL for *page*, if available."""
    api_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": page.title,
        "prop": "pageimages",
        "format": "json",
        "pithumbsize": THUMB_SIZE,
    }
    try:
        logger.info("Requesting thumbnail for '%s'", page.title)
        resp = requests.get(api_url, params=params, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        logger.exception("Thumbnail request failed for '%s'", page.title)
        return None

    pages = data.get("query", {}).get("pages", {})
    for _, info in pages.items():
        thumb = info.get("thumbnail", {}).get("source")
        if thumb:
            logger.info("Thumbnail found: %s", thumb)
            return thumb
    logger.info("No thumbnail for '%s'", page.title)
    return None


def trim_summary(summary: str, max_len: int = MAX_SUMMARY_LEN) -> str:
    """Clip *summary* to *max_len*, ending at the last sentence boundary."""
    clipped = summary[:max_len]
    match = re.match(r"^(.*[.!?])", clipped, re.DOTALL)
    return match.group(1) if match else clipped


async def get_wiki(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/isu command handler."""
    assert update.message is not None
    assert update.effective_user is not None

    # context.args excludes the command itself, including the "/isu@botname" form
    topic = " ".join(context.args or [])

    if not topic:
        await update.message.reply_text("Say /isu <topic> and I'll go fetch.")
        return

    user_id = update.effective_user.id
    logger.info("User %s requested topic '%s'", user_id, topic)

    if len(topic) > MAX_TOPIC_LEN:
        await update.message.reply_text(
            f"Topic cannot exceed {MAX_TOPIC_LEN} characters."
        )
        return

    page = get_wiki_page(topic)
    if page is None:
        await update.message.reply_text(
            f"Could not find a Wikipedia page for '{topic}'."
        )
        return

    thumbnail_url = get_thumbnail(page)
    summary = trim_summary(page.summary)
    markup = InlineKeyboardMarkup([[
        InlineKeyboardButton("Full Article", url=page.url)
    ]])

    if thumbnail_url:
        logger.info("Sending photo response for '%s'", page.title)
        await update.message.reply_photo(thumbnail_url, caption=summary, reply_markup=markup)
    else:
        logger.info("Sending text response for '%s'", page.title)
        await update.message.reply_text(summary, reply_markup=markup)


# ---------------------------------------------------------------------------
# Application bootstrap
# ---------------------------------------------------------------------------


def main() -> None:
    logger.info("Starting Telegram bot …")
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("isu", get_wiki))
    app.run_polling()


if __name__ == "__main__":
    main()

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Isupedia (aka "Ishanopedia II") is a Telegram bot that fetches Wikipedia summaries. Users send `/isu <topic>`, and the bot resolves the Wikipedia page (using OpenAI to pick between candidates when needed) and returns a trimmed summary with a thumbnail photo and a link. It also has `/random`, `/help` and inline mode.

## Architecture

Single-file async Python application (`bot.py`), with tests in `tests/`:
- **Wikipedia**: `WikiClient` is a small `httpx` client for the MediaWiki API with timeouts, retries and low concurrency. Failures surface as `WikiError`
- **Resolution**: `resolve_topic()` tries the exact title, then ranks disambiguation links or search results with OpenAI, then tries OpenAI web search. If OpenAI fails it returns search results for the user to choose from
- **OpenAI**: Responses API with structured output (`Ranking`). Model is `OPENAI_MODEL`, default `gpt-6-luna`
- **Formatting**: `format_page()` builds HTML within Telegram's 1024-character caption limit, counted in UTF-16 units
- **Telegram**: `python-telegram-bot` handlers wired up in `build_app()`. Shared clients live in `bot_data`. `on_error()` replies to the user on any unhandled error

Inline mode runs on every few keystrokes, so it must not call OpenAI.

## Running

```bash
# Required environment variables
export TELEGRAM_BOT_TOKEN=...
export OPENAI_API_KEY=...

# Install dependencies
pip install -r requirements.txt

# Run the bot (conflicts with the deployed bot if it uses the same token)
python bot.py
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

Tests use fake HTTP and OpenAI clients, so they need no network or keys.

## Deployment

Pushing to `main` runs the tests, then deploys to Fly.io (`fly.toml`, region: `iad`) via GitHub Actions. The Docker image is built from `Dockerfile` (Python 3.12-slim). The bot is a long-polling process (not a webhook), so it exposes no port and only one machine may run at a time.

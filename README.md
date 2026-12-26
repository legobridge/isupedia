# Isupedia (Ishanopedia II)

A Telegram bot that looks things up on Wikipedia.

- `/isu <topic>`: summary, photo and link. Vague topics work too, and other likely matches appear as buttons.
- `/random`: a random article
- `/help`: usage
- `@botname <topic>` in any chat: inline search. Enable it once with `/setinline` in [@BotFather](https://t.me/BotFather).

## Running

```bash
export TELEGRAM_BOT_TOKEN=...
export OPENAI_API_KEY=...
pip install -r requirements.txt
python bot.py
```

Set `OPENAI_MODEL` to override the default model (`gpt-6-luna`).

Telegram allows one running copy per token, so use a separate test bot locally while the deployed one is running.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Deployment

Pushes to `main` run the tests and then deploy to Fly.io.

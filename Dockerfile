FROM python:3.12-slim

WORKDIR /app

# Installed first so code changes don't invalidate the dependency layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py .

CMD ["python", "bot.py"]

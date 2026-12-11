FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    WRECK_PEG_DB=/app/data/hull_archive.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"

CMD ["python3", "-m", "wreck_peg_rank", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/app/data/hull_archive.sqlite3"]

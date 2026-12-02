FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY configs ./configs

RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

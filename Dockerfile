FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN pip install --no-cache-dir \
    pydantic==2.11.7 \
    pyyaml==6.0.2 \
    pytest==8.3.4

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

CMD ["sh", "-c", "pytest -v && python -m voiceguard.cli --scale-calls 10000"]

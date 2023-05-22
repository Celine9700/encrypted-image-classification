FROM python:3.13-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --extra cloud --no-install-project --no-dev
COPY src/encrypted_vision/*.py ./src/encrypted_vision/
RUN uv sync --locked --extra cloud --no-editable --no-dev \
    && useradd --create-home worker && mkdir /output && chown worker /output
USER worker
WORKDIR /output
ENTRYPOINT ["/app/.venv/bin/encrypted-vision"]
CMD ["--help"]

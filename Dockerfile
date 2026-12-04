# factordesk: the dashboard and its API in one container.
#
#   docker build -t factordesk .
#   docker run -p 8000:8000 -v factordesk-data:/data factordesk
#
# Stage 1 builds the dashboard page with Node; stage 2 runs the Python server, which serves the
# page and the API on one port. Factor files, price caches and the nowcast live in /data: mount a
# volume there so they survive restarts (the first nowcast build takes several minutes).

FROM node:26-slim AS web
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json frontend/
RUN npm --prefix frontend ci
# The type check reads the asset class library and the test fixtures from the backend folder.
COPY backend/factordesk/data/asset_class_library.json backend/factordesk/data/
COPY backend/factordesk/tests/fixtures backend/factordesk/tests/fixtures
COPY frontend frontend
RUN npm --prefix frontend run build

FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend \
    DATA_DIR=/data \
    PORT=8000
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/factordesk backend/factordesk
COPY --from=web /src/frontend/dist frontend/dist
RUN rm -rf backend/factordesk/tests \
    && useradd --create-home --uid 10001 factordesk \
    && mkdir -p /data && chown factordesk /data
USER factordesk
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"
# PORT is set by most hosts (Render, Railway, Fly.io, Cloud Run); 8000 otherwise.
CMD ["sh", "-c", "exec /app/.venv/bin/python -m factordesk.cli serve --host 0.0.0.0 --port \"$PORT\" --static /app/frontend/dist"]

# syntax=docker/dockerfile:1.7
# Nebulith control plane for shared servers (ADR-0020). Build from the repository root:
#   docker build -t nebulith:1.1.1 .

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG NODE_IMAGE=node:22-bookworm-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.6

FROM ${UV_IMAGE} AS uv

FROM ${NODE_IMAGE} AS web
WORKDIR /src
RUN corepack enable
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY apps/web/package.json apps/web/
RUN pnpm install --frozen-lockfile --filter @nebulith/web...
COPY apps/web apps/web
RUN pnpm --filter @nebulith/web build

FROM ${PYTHON_IMAGE} AS python
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY packages/nebulith/pyproject.toml packages/nebulith/README.md packages/nebulith/
RUN uv export --frozen --no-dev --no-emit-workspace --package nebulith \
        --extra server --extra sso --extra postgres --output-file requirements.txt \
    && uv venv /opt/nebulith/venv \
    && uv pip install --python /opt/nebulith/venv/bin/python --require-hashes \
        --requirement requirements.txt
COPY packages/nebulith packages/nebulith
RUN uv build --wheel --out-dir /tmp/wheel packages/nebulith \
    && uv pip install --python /opt/nebulith/venv/bin/python --no-deps /tmp/wheel/*.whl

FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.title="Nebulith" \
      org.opencontainers.image.description="Control plane for training and fine-tuning LLMs" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="1.1.1"
RUN useradd --system --uid 10001 --user-group --home-dir /data --shell /usr/sbin/nologin nebulith \
    && mkdir -p /data \
    && chown 10001:10001 /data
COPY --from=python /opt/nebulith/venv /opt/nebulith/venv
COPY --from=web /src/apps/web/dist /opt/nebulith/web
ENV PATH=/opt/nebulith/venv/bin:$PATH \
    NEBULITH_HOME=/data \
    NEBULITH_MULTI_USER=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
WORKDIR /data
VOLUME ["/data"]
EXPOSE 8470
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8470/api/v1/health', timeout=4)"]
ENTRYPOINT ["nebulith"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8470", "--web-dir", "/opt/nebulith/web"]

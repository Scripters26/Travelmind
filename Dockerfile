# syntax=docker/dockerfile:1

# ── Stage 1: Build Node API server bundle ───────────────────────────────────
FROM node:22-slim AS node-builder
WORKDIR /app

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml tsconfig.base.json tsconfig.json ./
COPY lib/ ./lib/
COPY scripts/package.json ./scripts/package.json
COPY artifacts/travelmind/ ./artifacts/travelmind/
COPY artifacts/travelmind-mobile/package.json ./artifacts/travelmind-mobile/package.json
COPY artifacts/mockup-sandbox/package.json ./artifacts/mockup-sandbox/package.json
COPY artifacts/api-server/ ./artifacts/api-server/

RUN corepack enable && \
    corepack prepare pnpm@11.5.3 --activate && \
    pnpm install --frozen-lockfile --filter @workspace/api-server --filter @workspace/travelmind --filter @workspace/api-client-react --filter @workspace/api-zod --filter @workspace/db && \
    pnpm exec tsc --build lib/db lib/api-zod && \
    pnpm --filter @workspace/api-server typecheck && \
    pnpm --filter @workspace/api-server build && \
    pnpm --filter @workspace/travelmind typecheck && \
    pnpm --filter @workspace/travelmind build

# ── Stage 2: Unified Python FastAPI + Node Express runtime ──────────────────
FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NODE_ENV=production \
    SERVE_STATIC=true \
    PORT=3000 \
    PYTHON_BACKEND_URL=http://127.0.0.1:8000

# Install Node.js 22 runtime + curl for healthchecks
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates gnupg && \
    mkdir -p /etc/apt/keyrings && \
    curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg && \
    echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" > /etc/apt/sources.list.d/nodesource.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends nodejs && \
    rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r ./backend/requirements.txt

COPY backend/ ./backend/
COPY --from=node-builder /app/artifacts/api-server/dist ./artifacts/api-server/dist
COPY --from=node-builder /app/artifacts/travelmind/dist/public ./artifacts/travelmind/dist/public
COPY docker/start-backend.sh ./docker/start-backend.sh
RUN chmod +x ./docker/start-backend.sh && \
    useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

USER appuser
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${PORT:-3000}/api/healthz || exit 1

CMD ["./docker/start-backend.sh"]

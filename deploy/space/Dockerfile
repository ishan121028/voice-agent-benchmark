# Hugging Face Space image (free CPU tier: 2 vCPU, 16 GB RAM). deploy/hf_space.py uploads this as the Space's Dockerfile.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
RUN useradd --create-home --uid 1000 app && mkdir -p /app /data && chown app /app /data
USER app
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 HOME=/home/app
COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra smart-turn --extra emotion
COPY --chown=app backend backend
COPY --chown=app benchmarks benchmarks
COPY --chown=app frontend frontend
COPY --chown=app evals/fixtures evals/fixtures
ENV APP_DB=/data/app.db HOST=0.0.0.0 PORT=8080 PYTHONPATH=/app COOKIE_SECURE=1 \
    VOICE_TURN=smart VOICE_EMOTION=emotion2vec VOICE_TTS=openai VOICE_MARKET=live
EXPOSE 8080
CMD ["uv", "run", "--no-sync", "python", "-m", "backend.app"]

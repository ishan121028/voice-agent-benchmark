# The founder web app. Build:  docker build -t voice-agent .
# Optional local models: docker build --build-arg EXTRAS="--extra backup --extra smart-turn" -t voice-agent .  (then VOICE_TURN=smart)
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
ARG EXTRAS="--extra backup"
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev $EXTRAS
COPY backend backend
COPY benchmarks benchmarks
COPY frontend frontend
COPY evals/fixtures evals/fixtures
RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app
ENV APP_DB=/data/app.db HOST=0.0.0.0 PORT=8080 PYTHONPATH=/app
EXPOSE 8080
VOLUME ["/data"]
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz')" || exit 1
CMD ["uv", "run", "--no-sync", "python", "-m", "backend.app"]

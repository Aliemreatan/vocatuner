FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    espeak-ng \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml LICENSE README.md* ./
COPY backend ./backend
COPY scripts ./scripts

RUN pip install --no-cache-dir uv && \
    uv pip install --system -e ".[audio]" && \
    chmod +x /app/scripts/start_runpod.sh

EXPOSE 7860
CMD ["/app/scripts/start_runpod.sh"]

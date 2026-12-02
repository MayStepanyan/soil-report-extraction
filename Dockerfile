FROM python:3.11-slim

# Tesseract for the value re-read; libGL and glib for RapidOCR's OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-ita tesseract-ocr-rus tesseract-ocr-hye libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra ocr --extra gemini --extra anthropic --extra serve
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --extra ocr --extra gemini --extra anthropic --extra serve \
    && python -c "from soil_report_extraction.ingest import RapidOcr; RapidOcr()"

EXPOSE 8000
VOLUME /data
ENTRYPOINT ["soil-report-extraction"]
CMD ["serve", "--host", "0.0.0.0", "--runs-dir", "/data/runs", "--cache-dir", "/data/cache"]

# GridSense AI — Single-Container Production Image (Render / Railway / HF Spaces / Cloud Run)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRIDSENSE_AUTH_ENABLED=true \
    GRIDSENSE_API_BASE_URL=http://127.0.0.1:8000

WORKDIR /app

# System libraries needed for scientific ML wheels & healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN mkdir -p /app/data/exports /app/models

EXPOSE 7860 8501

CMD ["python", "scripts/start_production.py"]

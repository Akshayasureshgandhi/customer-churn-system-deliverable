# Multi-purpose image: the CMD is overridden per-service in docker-compose.yml
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

# Default: run the API. docker-compose overrides this for the dashboard service.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

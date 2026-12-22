FROM python:3.14-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY models/ models/
ENV MODEL_DIR=/app/models
EXPOSE 8000
CMD ["uvicorn", "api.main:create_default_app", "--factory", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]

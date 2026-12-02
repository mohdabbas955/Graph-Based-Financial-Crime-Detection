FROM python:3.12-slim

WORKDIR /app

# curl is used by the docker-compose healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# The graph (data/graph.pt) and trained model (models/) are mounted as
# volumes by docker-compose — run the training pipeline on the host first.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

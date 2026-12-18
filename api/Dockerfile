# Build from the repo root:  docker build -f api/Dockerfile -t readmission-api .
# Run:                       docker run -p 8000:8000 readmission-api
FROM python:3.12-slim

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY models/ models/
COPY api/ api/
ENV PYTHONPATH=/app/src

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

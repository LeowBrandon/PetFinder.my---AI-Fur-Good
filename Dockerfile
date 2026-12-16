FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ml_engine ./ml_engine
COPY models ./models
COPY benchmarks ./benchmarks
COPY web_app ./web_app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')" || exit 1

CMD ["uvicorn", "web_app.server:app", "--host", "0.0.0.0", "--port", "8000"]

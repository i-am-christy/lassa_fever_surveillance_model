FROM python:3.11-slim

WORKDIR /app

# Install dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m nltk.downloader -d /usr/local/share/nltk_data stopwords punkt punkt_tab

# App code and model artifacts (build from the deploy/ folder: docker build -t lassa-api deploy)
COPY . .

ENV ARTIFACTS_DIR=/app
EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

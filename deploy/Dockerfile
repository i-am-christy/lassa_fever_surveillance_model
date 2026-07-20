FROM python:3.11-slim

# set work dir
WORKDIR /app

# copy requirements first (better layer caching)
COPY lassa_deploy/requirements.txt .

# install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# copy everything inside lassa_deploy
COPY lassa_deploy/ .

# set environment variable
ENV ARTIFACTS_DIR=/app

# expose port
EXPOSE 8000

# run the FastAPI app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

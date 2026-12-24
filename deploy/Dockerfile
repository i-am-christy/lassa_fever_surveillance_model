FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Build from the deploy/ folder: docker build -t lassa-api deploy
# The model is read from MODEL_DIR; if it is not there and HF_MODEL_REPO is set, it is
# downloaded from the Hugging Face Hub at start (HF_TOKEN for a private repo).
COPY --chown=user app.py ./
COPY --chown=user lassa_infer/ lassa_infer/

ENV MODEL_DIR=/home/user/app/model \
    PORT=8000 \
    TOKENIZERS_PARALLELISM=false \
    MALLOC_ARENA_MAX=2
EXPOSE 8000

# One worker: each worker loads its own copy of the model (about 300 MB).
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1"]

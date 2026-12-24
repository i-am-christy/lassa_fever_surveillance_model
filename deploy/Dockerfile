FROM python:3.11-slim

# Hugging Face Spaces run the container as user 1000; give it a home it can write to.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Build from the deploy/ folder: docker build -t lassa-api deploy
# The model is read from MODEL_DIR; if it is not there and HF_MODEL_REPO is set, it is
# downloaded from the Hugging Face Hub at start (HF_TOKEN for a private repo).
COPY --chown=user . .

ENV MODEL_DIR=/home/user/app/model \
    PORT=7860 \
    TOKENIZERS_PARALLELISM=false
EXPOSE 7860

# One worker: the model takes about 1.2 GB of memory, each extra worker loads another copy.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1"]

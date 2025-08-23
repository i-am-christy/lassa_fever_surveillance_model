
# Lassa Fever Tweet Surveillance – API Deployment

This package wraps your trained notebook artifacts (`final_model.joblib`, `tfidf_vectorizer.joblib`)
into a clean FastAPI service that:
- Accepts a tweet string
- Cleans and vectorizes text with the saved TF‑IDF
- Predicts relevance with the saved classifier
- If relevant, extracts a location using spaCy NER (GPE/LOC) with a Nigeria-specific fallback
- Returns JSON suitable for a frontend

## Project layout
```
lassa_deploy/
├─ lassa_infer/
│  ├─ __init__.py
│  └─ model.py
├─ app.py
├─ requirements.txt
└─ README.md
```

## Expected model artifacts
Place your trained artifacts next to `app.py` (or set `ARTIFACTS_DIR`):
- `final_model.joblib`
- `tfidf_vectorizer.joblib`

You already have these in the notebook (`joblib.dump(final_model, "final_model.joblib")` and
`joblib.dump(tfidf_vectorizer, "tfidf_vectorizer.joblib")`). Export them from your notebook into
the same folder as `app.py` before running the API.

## Run locally
```bash
pip install -r requirements.txt
# If spaCy model doesn't auto-install, run:
# python -m spacy download en_core_web_sm

export ARTIFACTS_DIR=.
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Endpoints
- `GET /health` → `{"status":"ok"}`
- `POST /predict`
  ```json
  { "tweet": "Suspected Lassa fever case reported in Abakaliki, Ebonyi." }
  ```
  Response:
  ```json
  {
    "is_relevant": true,
    "score": 0.93,
    "location": "Abakaliki",
    "label": 1
  }
  ```

- `POST /predict/batch`
  ```json
  { "tweets": ["...", "..."] }
  ```
  Response:
  ```json
  { "results": [ {...}, {...} ] }
  ```

## Docker (optional)
```
# Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV ARTIFACTS_DIR=/app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```
Build & run:
```
docker build -t lassa-api .
docker run -p 8000:8000 -e ARTIFACTS_DIR=/app -v $(pwd):/app lassa-api
```

## Notes
- Location extraction uses spaCy NER first; if the model isn't available, it falls back to a
  simple keyword matcher for Nigerian states (so you still get something reasonable).
- `score` is populated when your classifier exposes `predict_proba`. If your model doesn't support
  probabilities, the field may be `null`.

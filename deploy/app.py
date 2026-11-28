from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import os
from fastapi.middleware.cors import CORSMiddleware
from lassa_infer.model import InferenceService
import numpy as np

ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", ".")
service = InferenceService(artifacts_dir=ARTIFACTS_DIR)

app = FastAPI(title="Lassa Fever Tweet Surveillance API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all domains
    allow_credentials=True,
    allow_methods=["*"],  # allow all HTTP methods
    allow_headers=["*"],  # allow all headers
)

class TweetIn(BaseModel):
    tweet: str

class BatchIn(BaseModel):
    tweets: List[str]

def to_python(obj):
    """Helper to convert numpy types to Python native types."""
    if isinstance(obj, (np.generic,)):  
        return obj.item()
    return obj

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(body: TweetIn):
    """Predict relevance, and if relevant extract a location."""
    result = service.predict(body.tweet)
    return {
        "is_relevant": bool(to_python(result["is_relevant"])),
        "location": str(to_python(result["location"])) if result.get("location") else None
    }

@app.post("/predict/batch")
def predict_batch(body: BatchIn):
    """Batch version of /predict; returns a list aligned with input order."""
    outputs = []
    for t in body.tweets:
        r = service.predict(t)
        outputs.append({
            "is_relevant": bool(to_python(r["is_relevant"])),
            "location": str(to_python(r["location"])) if r.get("location") else None
        })
    return {"results": outputs}

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import os

from lassa_infer.model import InferenceService
import numpy as np

ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", ".")
service = InferenceService(artifacts_dir=ARTIFACTS_DIR)

app = FastAPI(title="Lassa Fever Tweet Surveillance API", version="1.0.0")

class TweetIn(BaseModel):
    tweet: str

class BatchIn(BaseModel):
    tweets: List[str]

def to_python(obj):
    """Helper to convert numpy types to Python native types."""
    if isinstance(obj, (np.generic,)):  # catches numpy.int64, numpy.float32, etc.
        return obj.item()
    return obj

@app.post("/predict")
def predict(body: TweetIn):
    """Predict relevance, and if relevant extract a location."""
    result = service.predict(body.tweet)
    return {
        "is_relevant": bool(to_python(result["is_relevant"])),
        "score": float(to_python(result["score"])) if result.get("score") is not None else None,
        "location": str(to_python(result["location"])) if result.get("location") else None,
        "label": str(to_python(result["label"])) if result.get("label") else None,
    }

@app.post("/predict/batch")
def predict_batch(body: BatchIn):
    """Batch version of /predict; returns a list aligned with input order."""
    outputs = []
    for t in body.tweets:
        r = service.predict(t)
        outputs.append({
            "is_relevant": bool(to_python(r["is_relevant"])),
            "score": float(to_python(r["score"])) if r.get("score") is not None else None,
            "location": str(to_python(r["location"])) if r.get("location") else None,
            "label": str(to_python(r["label"])) if r.get("label") else 0,
        })
    return {"results": outputs}

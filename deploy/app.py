from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from lassa_infer.model import InferenceService

service = InferenceService()

app = FastAPI(title="Lassa Fever Tweet Surveillance API", version="2.0.0",
              description="Is a tweet about actual Lassa fever activity, and where? "
                          f"Model: {service.base_model}, fine-tuned on 19,565 labeled tweets.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MAX_BATCH = 64


class TweetIn(BaseModel):
    tweet: str


class BatchIn(BaseModel):
    tweets: List[str] = Field(..., max_length=MAX_BATCH)


class Entity(BaseModel):
    text: str
    label: str = Field(description="LOC (place), ORG (organisation) or FAC (health facility)")
    start: int = Field(description="character offset in `text` of the prediction")
    end: int
    state: Optional[str] = Field(description="Nigerian state the place or facility is in, if known")


class Prediction(BaseModel):
    is_relevant: bool = Field(description="reports or responds to actual Lassa fever activity")
    score: float = Field(description="probability that the tweet is relevant")
    location: Optional[str] = Field(description="first Nigerian place named (else first place); null if not relevant")
    state: Optional[str] = Field(description="first Nigerian state the tweet points to; null if not relevant")
    states: List[str]
    entities: List[Entity] = Field(description="places, organisations and health facilities, relevant or not")
    text: str = Field(description="the tweet after cleaning; entity offsets point into it")


class BatchOut(BaseModel):
    results: List[Prediction]


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "model": service.base_model}


@app.post("/predict", response_model=Prediction)
def predict(body: TweetIn):
    return service.predict(body.tweet)


@app.post("/predict/batch", response_model=BatchOut)
def predict_batch(body: BatchIn):
    if not body.tweets:
        raise HTTPException(422, "tweets is empty")
    return {"results": service.predict_batch(body.tweets)}

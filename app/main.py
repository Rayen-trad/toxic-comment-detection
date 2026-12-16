import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from pydantic import BaseModel, Field
from pymongo import MongoClient

from app.model import THRESHOLD, ToxicityModel

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "toxicity")


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000, tz_aware=True)
    client.admin.command("ping")
    app.state.predictions = client[MONGO_DB]["predictions"]
    app.state.model = ToxicityModel()
    yield
    client.close()


app = FastAPI(title="API de détection de commentaires toxiques", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000, examples=["You are a stupid idiot"])


class PredictResponse(BaseModel):
    id: str
    prediction: list[str]
    probabilities: dict[str, float]
    is_toxic: bool
    timestamp: str


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    probs = {l: round(p, 4) for l, p in app.state.model.predict([req.text])[0].items()}
    labels = [l for l, p in probs.items() if p >= THRESHOLD]
    now = datetime.now(timezone.utc)
    doc = {
        "input_text": req.text,
        "prediction": labels,
        "probabilities": probs,
        "is_toxic": bool(labels),
        "timestamp": now,
    }
    inserted = app.state.predictions.insert_one(doc)
    return PredictResponse(
        id=str(inserted.inserted_id),
        prediction=labels,
        probabilities=probs,
        is_toxic=bool(labels),
        timestamp=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


@app.get("/health")
def health():
    app.state.predictions.database.client.admin.command("ping")
    return {"status": "ok", "model": app.state.model.name, "device": app.state.model.device}

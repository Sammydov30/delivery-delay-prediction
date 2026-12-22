"""
FastAPI service — score an order's delivery-delay risk at order time.

Run:   uvicorn src.app:app --reload
Docs:  http://localhost:8000/docs
"""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import RAW_COLUMNS, build_pipeline
from src.datagen import load_orders
from src.features import TARGET
from sklearn.linear_model import LogisticRegression

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


def _load_bundle():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    df = load_orders()                          # fallback so the demo always runs
    model = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(df[RAW_COLUMNS], df[TARGET])
    return {"model": model, "threshold": 0.5}


_bundle = _load_bundle()
model = _bundle["model"]
THRESHOLD = float(_bundle["threshold"])
app = FastAPI(title="Delivery Delay Prediction API", version="1.0")


class Order(BaseModel):
    distance_km: float = Field(..., ge=0)
    promised_days: int = Field(..., ge=1, le=30)
    weight_kg: float = Field(..., ge=0)
    price: float = Field(..., ge=0)
    is_peak: Literal[0, 1] = 0
    seller_prior_orders: int = Field(..., ge=0)
    seller_prior_late_rate: float = Field(..., ge=0, le=1)
    category: str
    carrier: str


class RiskResponse(BaseModel):
    late_risk: float
    high_risk: bool
    send_sms: bool


@app.get("/")
def health():
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/predict", response_model=RiskResponse)
def predict(order: Order):
    row = pd.DataFrame([order.model_dump()])[RAW_COLUMNS]
    risk = float(model.predict_proba(row)[0, 1])
    high = risk >= THRESHOLD
    return RiskResponse(late_risk=round(risk, 4), high_risk=high, send_sms=high)

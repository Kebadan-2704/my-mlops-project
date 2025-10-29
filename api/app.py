# api/app.py
from fastapi import FastAPI
from pydantic import BaseModel, Field
import numpy as np
from model.utils import load_pickle
from pathlib import Path

app = FastAPI(title="Career Recommendation API", version="1.0")

MODEL_PATH = Path("model_artifacts/career_model.pkl")
SCALER_PATH = Path("model_artifacts/scaler.pkl")
LE_PATH = Path("model_artifacts/label_encoder.pkl")

if not MODEL_PATH.exists():
    raise RuntimeError("Model not found. Run model/train_model.py first to create artifacts in model_artifacts/")

model = load_pickle(MODEL_PATH)
scaler = load_pickle(SCALER_PATH)
le = load_pickle(LE_PATH)

class StudentInput(BaseModel):
    math_score: float = Field(..., ge=0, le=100)
    programming: float = Field(..., ge=0, le=100)
    creativity: float = Field(..., ge=0, le=100)
    communication: float = Field(..., ge=0, le=100)
    management: float = Field(..., ge=0, le=100)
    problem_solving: float = Field(..., ge=0, le=100)

@app.get("/")
def root():
    return {"message": "Career Recommendation API. POST to /predict with student features."}

@app.post("/predict")
def predict(inp: StudentInput):
    features = np.array([[inp.math_score, inp.programming, inp.creativity,
                          inp.communication, inp.management, inp.problem_solving]])
    features_scaled = scaler.transform(features)
    pred_idx = model.predict(features_scaled)[0]
    proba = model.predict_proba(features_scaled)[0]
    pred_label = le.inverse_transform([pred_idx])[0]
    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [{"domain": le.inverse_transform([i])[0], "probability": float(proba[i])} for i in top3_idx]
    return {"recommended_domain": pred_label, "top3": top3}

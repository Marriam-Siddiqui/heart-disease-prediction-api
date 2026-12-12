import os
import sys
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, conint, confloat
import pandas as pd
import joblib

# Ensure the repo root is on the Python path so `src.feature_engineering` imports work
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.feature_engineering import engineer_features

API_PORT = int(os.getenv("API_PORT", "8000"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
MODEL_FILE = os.getenv("MODEL_FILE", "models/model_v1.joblib")
PREPROCESSOR_FILE = os.getenv("PREPROCESSOR_FILE", "models/preprocessor_v1.joblib")
FEATURES_FILE = os.getenv("FEATURES_FILE", "models/feature_names.json")

RAW_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# ============================================
# DATA MODEL - Updated for Heart Disease
# ============================================

class PatientInput(BaseModel):
    age: conint(ge=18, le=120) = Field(..., description="Patient age in years")
    sex: conint(ge=0, le=1) = Field(..., description="Sex (0=female, 1=male)")
    cp: conint(ge=0, le=3) = Field(..., description="Chest pain type (0-3)")
    trestbps: conint(ge=80, le=300) = Field(..., description="Resting blood pressure")
    chol: conint(ge=100, le=600) = Field(..., description="Serum cholesterol in mg/dl")
    fbs: conint(ge=0, le=1) = Field(..., description="Fasting blood sugar > 120 mg/dl")
    restecg: conint(ge=0, le=2) = Field(..., description="Resting ECG result")
    thalach: conint(ge=50, le=250) = Field(..., description="Maximum heart rate achieved")
    exang: conint(ge=0, le=1) = Field(..., description="Exercise-induced angina")
    oldpeak: confloat(ge=0.0, le=10.0) = Field(..., description="ST depression induced by exercise")
    slope: conint(ge=0, le=2) = Field(..., description="Slope of peak exercise ST segment")
    ca: conint(ge=0, le=4) = Field(..., description="Number of major vessels colored by fluoroscopy")
    thal: conint(ge=0, le=3) = Field(..., description="Thalassemia type")

class PredictionResponse(BaseModel):
    disease_prediction: str
    probability: float
    confidence: float

class HealthResponse(BaseModel):
    status: str
    version: str

class ModelInfoResponse(BaseModel):
    model_type: str
    model_version: str
    input_features: list[str]
    model_features: list[str]

# ============================================
# INITIALIZE APP
# ============================================

app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predict whether a patient has heart disease using a versioned Random Forest model.",
    version=MODEL_VERSION,
)

# ============================================
# LOAD MODEL
# ============================================

model = None
preprocessor = None
features = []

MODEL_FILE_PATH = ROOT / MODEL_FILE
PREPROCESSOR_FILE_PATH = ROOT / PREPROCESSOR_FILE
FEATURES_FILE_PATH = ROOT / FEATURES_FILE

try:
    model = joblib.load(MODEL_FILE_PATH)
    preprocessor = joblib.load(PREPROCESSOR_FILE_PATH)
    if FEATURES_FILE_PATH.exists():
        with open(FEATURES_FILE_PATH, "r", encoding="utf-8") as f:
            features = json.load(f)
    print(f"✅ Loaded model from {MODEL_FILE_PATH}")
    print(f"✅ Loaded preprocessor from {PREPROCESSOR_FILE_PATH}")
except Exception as e:
    print(f"❌ Error loading model artifacts: {e}")
    model = None
    preprocessor = None
    features = []

# ============================================
# ENDPOINTS
# ============================================

@app.get("/health", response_model=HealthResponse)
def health_check():
    return {"status": "healthy", "version": MODEL_VERSION}

@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not available")
    
    try:
        data = pd.DataFrame([patient.model_dump()])
        data = engineer_features(data)
        transformed = preprocessor.transform(data)

        prediction = int(model.predict(transformed)[0])
        probability = float(model.predict_proba(transformed)[0][1])
        confidence = abs(probability - 0.5) * 2

        return PredictionResponse(
            disease_prediction="Yes" if prediction == 1 else "No",
            probability=round(probability, 3),
            confidence=round(confidence, 3)
        )
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    return {
        "model_type": type(model).__name__ if model is not None else "Unknown",
        "model_version": MODEL_VERSION,
        "input_features": RAW_FEATURES,
        "model_features": features,
    }
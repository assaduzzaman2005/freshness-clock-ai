import io
import json
import os
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 1. Load Trained Models from ../models
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

with open(os.path.join(MODELS_DIR, "class_names.json"), "r") as f:
    CLASS_NAMES = json.load(f)

cnn_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "freshness_mobilenetv2.keras"))
rf_regressor = joblib.load(os.path.join(MODELS_DIR, "shelf_life_rf.pkl"))

# 2. Setup FastAPI App
app = FastAPI(title="Freshness Clock AI Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def parse_fruit_name(class_label: str) -> str:
    low = class_label.lower()
    if "banana" in low:
        return "Banana"
    if "orange" in low:
        return "Orange"
    return "Apple"


def predict_hours(freshness_score: float, temp_c: float, humidity_pct: float) -> int:
    if freshness_score < 25:
        return 0
    X = np.array([[float(freshness_score), float(temp_c), float(humidity_pct)]])
    hours = float(rf_regressor.predict(X)[0])
    return max(0, round(hours))


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASS_NAMES}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    temp_c: float = Form(28.0),
    humidity: float = Form(70.0),
):
    # Preprocess image to 224x224 and normalize [0, 1]
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)

    # Model 1: MobileNetV2 CNN Prediction
    probs = cnn_model.predict(arr, verbose=0)[0]
    best_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[best_idx]
    confidence = round(float(probs[best_idx]) * 100.0, 1)
    fruit = parse_fruit_name(pred_class)

    # Compute continuous Freshness Score (0-100) from fresh vs rotten probabilities
    fresh_prob = sum(
        float(probs[i]) for i, c in enumerate(CLASS_NAMES)
        if fruit.lower() in c.lower() and "fresh" in c.lower()
    )
    rotten_prob = sum(
        float(probs[i]) for i, c in enumerate(CLASS_NAMES)
        if fruit.lower() in c.lower() and "rotten" in c.lower()
    )
    total = fresh_prob + rotten_prob or 1.0
    freshness_score = int(round((fresh_prob / total) * 100))

    # Model 2: Random Forest Shelf-Life Prediction
    remaining_hours = predict_hours(freshness_score, temp_c, humidity)

    return {
        "mode": "Local Trained AI (.keras + .pkl)",
        "fruit": fruit,
        "predictedClass": pred_class,
        "confidence": confidence,
        "freshnessScore": freshness_score,
        "remainingHours": remaining_hours,
    }


class ShelfLifeRequest(BaseModel):
    freshness_score: float
    temp_c: float
    humidity: float


@app.post("/shelf-life")
def shelf_life_only(req: ShelfLifeRequest):
    hours = predict_hours(req.freshness_score, req.temp_c, req.humidity)
    return {"remainingHours": hours}

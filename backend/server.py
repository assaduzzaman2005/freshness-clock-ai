import io
import json
import os
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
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


def make_multiscale_crops(img: Image.Image) -> np.ndarray:
    """
    Creates 3 aspect-ratio-preserving center crops (100%, 75%, 60%) so phone
    photos with hands/backgrounds don't distort the fruit into the wrong class.
    """
    w, h = img.size
    side = min(w, h)
    crops = []

    for scale in (1.0, 0.75, 0.60):
        crop_side = max(32, int(side * scale))
        left = (w - crop_side) // 2
        top = (h - crop_side) // 2
        cropped = img.crop((left, top, left + crop_side, top + crop_side))
        resized = cropped.resize((224, 224), Image.Resampling.LANCZOS)
        crops.append(np.array(resized, dtype=np.float32) / 255.0)

    return np.stack(crops, axis=0)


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
    img_bytes = await file.read()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes))).convert("RGB")

    # Model 1: Multi-Scale Center-Crop TTA (prevents aspect-ratio distortion)
    batch = make_multiscale_crops(img)
    all_probs = cnn_model.predict(batch, verbose=0)  # shape (3, 6)

    # Weighted average favoring focused center crops where the fruit sits
    weights = np.array([0.25, 0.35, 0.40], dtype=np.float32)
    probs = np.tensordot(weights, all_probs, axes=1)

    # Determine fruit by summing fresh + rotten probability per fruit
    fruit_scores = {"Apple": 0.0, "Banana": 0.0, "Orange": 0.0}
    for i, c in enumerate(CLASS_NAMES):
        fruit_scores[parse_fruit_name(c)] += float(probs[i])
    fruit = max(fruit_scores, key=fruit_scores.get)

    # Compute freshness score for the detected fruit
    # Also check peak rotten signal in the focused 60% crop so localized rot is caught!
    fresh_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "fresh" in c.lower())
    rotten_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "rotten" in c.lower())

    avg_fresh = float(probs[fresh_idx])
    avg_rotten = float(probs[rotten_idx])
    focused_rotten = float(all_probs[2][rotten_idx])

    effective_rotten = max(avg_rotten, focused_rotten * 0.85)
    total = avg_fresh + effective_rotten or 1.0
    freshness_score = int(round((avg_fresh / total) * 100))

    pred_class = CLASS_NAMES[fresh_idx] if freshness_score >= 50 else CLASS_NAMES[rotten_idx]
    confidence = round(fruit_scores[fruit] * 100.0, 1)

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

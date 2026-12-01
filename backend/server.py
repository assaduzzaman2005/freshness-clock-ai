import base64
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

# Sub-layers for real Grad-CAM attention heatmap (no retraining required!)
BASE_MODEL = cnn_model.layers[0]
HEAD_LAYERS = cnn_model.layers[1:]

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


def make_multiscale_crops(img: Image.Image):
    """
    Creates 3 aspect-ratio-preserving center crops (100%, 75%, 60%) so phone
    photos with hands/backgrounds don't distort the fruit into the wrong class.
    """
    w, h = img.size
    side = min(w, h)
    crops = []
    boxes = []

    for scale in (1.0, 0.75, 0.60):
        crop_side = max(32, int(side * scale))
        left = (w - crop_side) // 2
        top = (h - crop_side) // 2
        box = (left, top, left + crop_side, top + crop_side)
        boxes.append(box)
        cropped = img.crop(box)
        resized = cropped.resize((224, 224), Image.Resampling.LANCZOS)
        crops.append(np.array(resized, dtype=np.float32) / 255.0)

    return np.stack(crops, axis=0), boxes


def generate_gradcam_data_url(orig_img: Image.Image, crop_tensor: np.ndarray, crop_box, target_idx: int) -> str:
    """
    Computes real MobileNetV2 Grad-CAM on the focused fruit crop and blends a
    clean translucent red/orange highlight onto the original aspect-ratio image,
    leaving the background completely untouched.
    """
    x_in = tf.convert_to_tensor(crop_tensor[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out = BASE_MODEL(x_in, training=False)
        tape.watch(conv_out)
        h = conv_out
        for layer in HEAD_LAYERS:
            h = layer(h, training=False)
        score = h[:, target_idx]

    grads = tape.gradient(score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1).numpy()
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    # Keep only strong activations (> 0.42) so background stays clean
    cam = np.clip((cam - 0.42) / 0.58, 0.0, 1.0)

    # Resize original image preserving aspect ratio (max 360px)
    disp = orig_img.copy()
    disp.thumbnail((360, 360), Image.Resampling.LANCZOS)
    scale_x = disp.width / orig_img.width
    scale_y = disp.height / orig_img.height

    left = int(crop_box[0] * scale_x)
    top = int(crop_box[1] * scale_y)
    right = int(crop_box[2] * scale_x)
    bottom = int(crop_box[3] * scale_y)
    cw, ch = max(1, right - left), max(1, bottom - top)

    # Smoothly upsample 7x7 CAM to the fruit crop size
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((cw, ch), Image.Resampling.BICUBIC)
    cam_arr = np.array(cam_img, dtype=np.float32) / 255.0

    # Soft radial falloff near crop edges so borders never look boxy
    yy, xx = np.ogrid[:ch, :cw]
    cy, cx = ch / 2.0, cw / 2.0
    dist = np.sqrt(((xx - cx) / (cw * 0.52)) ** 2 + ((yy - cy) / (ch * 0.52)) ** 2)
    radial = np.clip(1.0 - np.maximum(0.0, dist - 0.55) / 0.45, 0.0, 1.0)
    alpha = (cam_arr * radial * 0.65)[..., None]

    # Blend warm red-orange highlight onto the fruit region only
    base_arr = np.array(disp, dtype=np.float32)
    region = base_arr[top:bottom, left:right]
    # Ensure exact shape match
    rh, rw = region.shape[:2]
    alpha = alpha[:rh, :rw]
    tint = np.array([239.0, 45.0, 35.0], dtype=np.float32)
    base_arr[top:top + rh, left:left + rw] = region * (1.0 - alpha) + tint * alpha

    out_img = Image.fromarray(np.clip(base_arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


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
    batch, boxes = make_multiscale_crops(img)
    all_probs = cnn_model.predict(batch, verbose=0)  # shape (3, 6)

    weights = np.array([0.25, 0.35, 0.40], dtype=np.float32)
    probs = np.tensordot(weights, all_probs, axes=1)

    fruit_scores = {"Apple": 0.0, "Banana": 0.0, "Orange": 0.0}
    for i, c in enumerate(CLASS_NAMES):
        fruit_scores[parse_fruit_name(c)] += float(probs[i])
    fruit = max(fruit_scores, key=fruit_scores.get)

    fresh_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "fresh" in c.lower())
    rotten_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "rotten" in c.lower())

    avg_fresh = float(probs[fresh_idx])
    avg_rotten = float(probs[rotten_idx])
    focused_rotten = float(all_probs[2][rotten_idx])

    effective_rotten = max(avg_rotten, focused_rotten * 0.85)
    total = avg_fresh + effective_rotten or 1.0
    freshness_score = int(round((avg_fresh / total) * 100))

    target_idx = fresh_idx if freshness_score >= 50 else rotten_idx
    pred_class = CLASS_NAMES[target_idx]
    confidence = round(fruit_scores[fruit] * 100.0, 1)

    # Real Grad-CAM heatmap focused on the fruit (background stays untouched!)
    heatmap_url = generate_gradcam_data_url(img, batch[2], boxes[2], rotten_idx if freshness_score < 75 else fresh_idx)

    # Model 2: Random Forest Shelf-Life Prediction
    remaining_hours = predict_hours(freshness_score, temp_c, humidity)

    return {
        "mode": "Local Trained AI (.keras + .pkl)",
        "fruit": fruit,
        "predictedClass": pred_class,
        "confidence": confidence,
        "freshnessScore": freshness_score,
        "remainingHours": remaining_hours,
        "heatmapUrl": heatmap_url,
    }


class ShelfLifeRequest(BaseModel):
    freshness_score: float
    temp_c: float
    humidity: float


@app.post("/shelf-life")
def shelf_life_only(req: ShelfLifeRequest):
    hours = predict_hours(req.freshness_score, req.temp_c, req.humidity)
    return {"remainingHours": hours}

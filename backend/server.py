import base64
import io
import json
import os
import cv2
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps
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
    crops, boxes = [], []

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


def detect_multi_fruit_boxes(pil_img: Image.Image):
    """
    Detects multiple distinct fruits in an image with a clean/uniform background
    using OpenCV foreground segmentation and connected components.
    Returns list of (x1, y1, x2, y2) boxes sorted left-to-right.
    """
    rgb = np.array(pil_img)
    h, w = rgb.shape[:2]

    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    bg_std = float(np.mean(np.std(border, axis=0)))

    # Skip multi-object split on busy/cluttered backgrounds
    if bg_std > 45.0:
        return []

    diff = np.linalg.norm(rgb.astype(np.float32) - bg_med.astype(np.float32), axis=-1)
    mask = (diff > 32.0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    num, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = (w * h) * 0.03
    boxes = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area >= min_area and bw > 30 and bh > 30:
            pad_x, pad_y = int(bw * 0.06), int(bh * 0.06)
            boxes.append((
                max(0, int(x - pad_x)),
                max(0, int(y - pad_y)),
                min(w, int(x + bw + pad_x)),
                min(h, int(y + bh + pad_y)),
            ))

    boxes.sort(key=lambda b: b[0])
    return boxes[:6]


def draw_multi_fruit_overlay(pil_img: Image.Image, items_with_boxes) -> str:
    """
    Draws clean color-coded bounding boxes and numbered labels (#1, #2, ...)
    for each detected fruit and returns a base64 PNG data URL.
    """
    annotated = np.array(pil_img.copy())
    h, w = annotated.shape[:2]
    thickness = max(2, min(w, h) // 160)
    font_scale = max(0.45, min(w, h) / 620.0)

    for idx, (box, item) in enumerate(items_with_boxes, 1):
        x1, y1, x2, y2 = box
        score = item["freshnessScore"]
        if score >= 75:
            color = (22, 163, 74)      # Fresh Green
            tag = "Fresh"
        elif score >= 40:
            color = (217, 119, 6)      # Ripening Amber
            tag = "Use Soon"
        else:
            color = (220, 38, 38)      # Spoiled Red
            tag = "Spoiled"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        label = f"#{idx} {item['fruit']} {score}% ({tag})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ly = max(th + 10, y1)
        cv2.rectangle(annotated, (x1, ly - th - 10), (min(w, x1 + tw + 12), ly), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 6, ly - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    out_img = Image.fromarray(annotated)
    out_img.thumbnail((720, 480), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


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

    cam = np.clip((cam - 0.42) / 0.58, 0.0, 1.0)

    disp = orig_img.copy()
    disp.thumbnail((360, 360), Image.Resampling.LANCZOS)
    scale_x = disp.width / orig_img.width
    scale_y = disp.height / orig_img.height

    left = int(crop_box[0] * scale_x)
    top = int(crop_box[1] * scale_y)
    right = int(crop_box[2] * scale_x)
    bottom = int(crop_box[3] * scale_y)
    cw, ch = max(1, right - left), max(1, bottom - top)

    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((cw, ch), Image.Resampling.BICUBIC)
    cam_arr = np.array(cam_img, dtype=np.float32) / 255.0

    yy, xx = np.ogrid[:ch, :cw]
    cy, cx = ch / 2.0, cw / 2.0
    dist = np.sqrt(((xx - cx) / (cw * 0.52)) ** 2 + ((yy - cy) / (ch * 0.52)) ** 2)
    radial = np.clip(1.0 - np.maximum(0.0, dist - 0.55) / 0.45, 0.0, 1.0)
    alpha = (cam_arr * radial * 0.65)[..., None]

    base_arr = np.array(disp, dtype=np.float32)
    region = base_arr[top:bottom, left:right]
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


def classify_crop_probs(probs: np.ndarray, temp_c: float, humidity: float):
    fruit_scores = {"Apple": 0.0, "Banana": 0.0, "Orange": 0.0}
    for i, c in enumerate(CLASS_NAMES):
        fruit_scores[parse_fruit_name(c)] += float(probs[i])
    fruit = max(fruit_scores, key=fruit_scores.get)

    fresh_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "fresh" in c.lower())
    rotten_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "rotten" in c.lower())

    f_prob = float(probs[fresh_idx])
    r_prob = float(probs[rotten_idx])
    total = f_prob + r_prob or 1.0
    freshness_score = int(round((f_prob / total) * 100))

    pred_class = CLASS_NAMES[fresh_idx] if freshness_score >= 50 else CLASS_NAMES[rotten_idx]
    confidence = round(fruit_scores[fruit] * 100.0, 1)
    remaining_hours = predict_hours(freshness_score, temp_c, humidity)

    return {
        "fruit": fruit,
        "predictedClass": pred_class,
        "confidence": confidence,
        "freshnessScore": freshness_score,
        "remainingHours": remaining_hours,
    }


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

    # Check if image contains multiple separate fruits (e.g., 2+ apples/bananas/oranges)
    multi_boxes = detect_multi_fruit_boxes(img)
    if len(multi_boxes) >= 2:
        crops = [
            np.array(img.crop(b).resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            for b in multi_boxes
        ]
        batch = np.stack(crops, axis=0)
        all_probs = cnn_model.predict(batch, verbose=0)

        items = []
        items_with_boxes = []
        for idx, (box, p) in enumerate(zip(multi_boxes, all_probs), 1):
            item = classify_crop_probs(p, temp_c, humidity)
            item["index"] = idx
            items.append(item)
            items_with_boxes.append((box, item))

        annotated_url = draw_multi_fruit_overlay(img, items_with_boxes)
        primary = items[0]
        return {
            "mode": "Local Trained AI (.keras + .pkl)",
            "isMultiFruit": True,
            "items": items,
            "fruit": primary["fruit"],
            "predictedClass": primary["predictedClass"],
            "confidence": primary["confidence"],
            "freshnessScore": primary["freshnessScore"],
            "remainingHours": primary["remainingHours"],
            "heatmapUrl": annotated_url,
        }

    # Single-Fruit Mode: Multi-Scale Center-Crop TTA + Real Grad-CAM
    batch, boxes = make_multiscale_crops(img)
    all_probs = cnn_model.predict(batch, verbose=0)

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

    heatmap_url = generate_gradcam_data_url(img, batch[2], boxes[2], rotten_idx if freshness_score < 75 else fresh_idx)
    remaining_hours = predict_hours(freshness_score, temp_c, humidity)

    single_item = {
        "index": 1,
        "fruit": fruit,
        "predictedClass": pred_class,
        "confidence": confidence,
        "freshnessScore": freshness_score,
        "remainingHours": remaining_hours,
    }

    return {
        "mode": "Local Trained AI (.keras + .pkl)",
        "isMultiFruit": False,
        "items": [single_item],
        **single_item,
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

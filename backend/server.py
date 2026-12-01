import base64
import io
import json
import os
import cv2
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO

# 1. Load All 3 Models (YOLOv8 Detector + MobileNetV2 Freshness CNN + Random Forest Regressor)
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

with open(os.path.join(MODELS_DIR, "class_names.json"), "r") as f:
    CLASS_NAMES = json.load(f)

cnn_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "freshness_mobilenetv2.keras"))
rf_regressor = joblib.load(os.path.join(MODELS_DIR, "shelf_life_rf.pkl"))

YOLO_PATH = os.path.join(MODELS_DIR, "yolov8n.pt")
yolo_model = YOLO(YOLO_PATH if os.path.exists(YOLO_PATH) else "yolov8n.pt")
YOLO_FRUIT_CLASSES = {46: "Banana", 47: "Apple", 49: "Orange"}

# Sub-layers for real Grad-CAM attention heatmap
BASE_MODEL = cnn_model.layers[0]
HEAD_LAYERS = cnn_model.layers[1:]

# 2. Setup FastAPI App
app = FastAPI(title="Freshness Clock AI Backend (YOLOv8 + MobileNetV2 + RF)")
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


def detect_fruits_yolo(pil_img: Image.Image):
    """
    Stage 1: Uses YOLOv8 to find every Apple, Banana, or Orange in ANY scene
    (dirt, dense piles, hands, kitchen counters, or studio photos).
    Returns list of dicts: {box: (x1, y1, x2, y2), yolo_fruit, yolo_conf}.
    """
    w, h = pil_img.size
    res = yolo_model.predict(pil_img, classes=[46, 47, 49], conf=0.20, iou=0.45, verbose=False)[0]
    dets = []
    for b in res.boxes:
        cls_id = int(b.cls[0])
        conf = float(b.conf[0])
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 24 or bh < 24:
            continue
        pad_x, pad_y = bw * 0.04, bh * 0.04
        box = (
            max(0, int(x1 - pad_x)),
            max(0, int(y1 - pad_y)),
            min(w, int(x2 + pad_x)),
            min(h, int(y2 + pad_y)),
        )
        dets.append({
            "box": box,
            "yolo_fruit": YOLO_FRUIT_CLASSES[cls_id],
            "yolo_conf": conf,
        })

    # Keep top 8 highest-confidence detections, then sort left-to-right for clean numbering
    dets.sort(key=lambda d: -d["yolo_conf"])
    dets = dets[:8]
    dets.sort(key=lambda d: d["box"][0])
    return dets


def draw_multi_fruit_overlay(pil_img: Image.Image, items_with_boxes) -> str:
    """
    Draws clean color-coded bounding boxes and numbered labels (#1, #2, ...)
    for each detected fruit and returns a base64 PNG data URL.
    """
    annotated = np.array(pil_img.copy())
    h, w = annotated.shape[:2]
    thickness = max(2, min(w, h) // 170)
    font_scale = max(0.42, min(w, h) / 680.0)

    for idx, (box, item) in enumerate(items_with_boxes, 1):
        x1, y1, x2, y2 = box
        score = item["freshnessScore"]
        if score >= 75:
            color = (22, 163, 74)      # Fresh Green
            tag = "Fresh"
        elif score >= 40:
            color = (217, 119, 6)      # Ripening Amber
            tag = "Soon"
        else:
            color = (220, 38, 38)      # Spoiled Red
            tag = "Spoiled"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        label = f"#{idx} {item['fruit']} {score}% ({tag})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ly = max(th + 8, y1)
        cv2.rectangle(annotated, (x1, ly - th - 8), (min(w, x1 + tw + 10), ly), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, ly - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    out_img = Image.fromarray(annotated)
    out_img.thumbnail((760, 520), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_gradcam_data_url(orig_img: Image.Image, crop_tensor: np.ndarray, crop_box, target_idx: int) -> str:
    """
    Computes real MobileNetV2 Grad-CAM locked inside the fruit's bounding box
    and blends a smooth red highlight onto the original aspect-ratio image.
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

    cam = np.clip((cam - 0.40) / 0.60, 0.0, 1.0)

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


def classify_fruit_crop(probs: np.ndarray, temp_c: float, humidity: float, yolo_hint: str = None, yolo_conf: float = 0.0):
    """
    Combines YOLOv8 real-world fruit identity with MobileNetV2 CNN freshness scoring.
    """
    cnn_fruit_scores = {"Apple": 0.0, "Banana": 0.0, "Orange": 0.0}
    for i, c in enumerate(CLASS_NAMES):
        cnn_fruit_scores[parse_fruit_name(c)] += float(probs[i])

    # Fuse YOLO fruit identity + CNN fruit probability
    fused = dict(cnn_fruit_scores)
    if yolo_hint and yolo_hint in fused:
        weight = 0.75 if yolo_conf >= 0.30 else 0.50
        for k in fused:
            fused[k] = (1.0 - weight) * cnn_fruit_scores[k] + (weight if k == yolo_hint else 0.0)

    fruit = max(fused, key=fused.get)

    fresh_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "fresh" in c.lower())
    rotten_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "rotten" in c.lower())

    f_prob = float(probs[fresh_idx])
    r_prob = float(probs[rotten_idx])

    # Also consider overall rotten signal across classes in case extreme rot shifts class probs
    total_fresh_all = sum(float(probs[i]) for i, c in enumerate(CLASS_NAMES) if "fresh" in c.lower())
    total_rotten_all = sum(float(probs[i]) for i, c in enumerate(CLASS_NAMES) if "rotten" in c.lower())

    if (f_prob + r_prob) < 0.15:
        freshness_score = int(round((total_fresh_all / (total_fresh_all + total_rotten_all + 1e-6)) * 100))
    else:
        freshness_score = int(round((f_prob / (f_prob + r_prob + 1e-6)) * 100))

    target_idx = fresh_idx if freshness_score >= 50 else rotten_idx
    pred_class = CLASS_NAMES[target_idx]
    confidence = round(max(fused[fruit], yolo_conf) * 100.0, 1)
    remaining_hours = predict_hours(freshness_score, temp_c, humidity)

    return {
        "fruit": fruit,
        "predictedClass": pred_class,
        "confidence": min(99.9, confidence),
        "freshnessScore": freshness_score,
        "remainingHours": remaining_hours,
        "_target_idx": rotten_idx if freshness_score < 75 else fresh_idx,
    }


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASS_NAMES, "detector": "YOLOv8n"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    temp_c: float = Form(28.0),
    humidity: float = Form(70.0),
):
    img_bytes = await file.read()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes))).convert("RGB")
    w, h = img.size

    # Stage 1: YOLOv8 Fruit Detection (handles single fruit, multi-fruit, dirt, piles, hands!)
    dets = detect_fruits_yolo(img)

    # Case A: 2+ Fruits Detected -> Multi-Fruit Mode with Color-Coded Bounding Boxes
    if len(dets) >= 2:
        crops = [
            np.array(img.crop(d["box"]).resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            for d in dets
        ]
        batch = np.stack(crops, axis=0)
        all_probs = cnn_model.predict(batch, verbose=0)

        items = []
        items_with_boxes = []
        for idx, (det, p) in enumerate(zip(dets, all_probs), 1):
            item = classify_fruit_crop(p, temp_c, humidity, det["yolo_fruit"], det["yolo_conf"])
            item.pop("_target_idx", None)
            item["index"] = idx
            items.append(item)
            items_with_boxes.append((det["box"], item))

        annotated_url = draw_multi_fruit_overlay(img, items_with_boxes)
        primary = items[0]
        return {
            "mode": "YOLOv8 + MobileNetV2 + Random Forest",
            "isMultiFruit": True,
            "items": items,
            "fruit": primary["fruit"],
            "predictedClass": primary["predictedClass"],
            "confidence": primary["confidence"],
            "freshnessScore": primary["freshnessScore"],
            "remainingHours": primary["remainingHours"],
            "heatmapUrl": annotated_url,
        }

    # Case B: Exactly 1 Fruit Detected by YOLOv8 -> Locked Fruit Crop + Real Grad-CAM
    if len(dets) == 1:
        det = dets[0]
        crop_arr = np.array(
            img.crop(det["box"]).resize((224, 224), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        probs = cnn_model.predict(crop_arr[None, ...], verbose=0)[0]
        item = classify_fruit_crop(probs, temp_c, humidity, det["yolo_fruit"], det["yolo_conf"])
        target_idx = item.pop("_target_idx")
        item["index"] = 1
        heatmap_url = generate_gradcam_data_url(img, crop_arr, det["box"], target_idx)

        return {
            "mode": "YOLOv8 + MobileNetV2 + Random Forest",
            "isMultiFruit": False,
            "items": [item],
            **item,
            "heatmapUrl": heatmap_url,
        }

    # Case C: Fallback (extreme close-up where YOLO detects 0 boxes) -> Center Crop + Grad-CAM
    side = min(w, h)
    crop_side = max(32, int(side * 0.75))
    left, top = (w - crop_side) // 2, (h - crop_side) // 2
    box = (left, top, left + crop_side, top + crop_side)
    crop_arr = np.array(
        img.crop(box).resize((224, 224), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    probs = cnn_model.predict(crop_arr[None, ...], verbose=0)[0]
    item = classify_fruit_crop(probs, temp_c, humidity)
    target_idx = item.pop("_target_idx")
    item["index"] = 1
    heatmap_url = generate_gradcam_data_url(img, crop_arr, box, target_idx)

    return {
        "mode": "MobileNetV2 + Random Forest",
        "isMultiFruit": False,
        "items": [item],
        **item,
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

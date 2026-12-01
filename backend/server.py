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

class _CompatDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


cnn_model = tf.keras.models.load_model(
    os.path.join(MODELS_DIR, "freshness_mobilenetv2.keras"),
    compile=False,
    custom_objects={"Dense": _CompatDense},
)
rf_regressor = joblib.load(os.path.join(MODELS_DIR, "shelf_life_rf.pkl"))

YOLO_PATH = os.path.join(MODELS_DIR, "yolov8s.pt")
if not os.path.exists(YOLO_PATH):
    YOLO_PATH = os.path.join(MODELS_DIR, "yolov8n.pt")
yolo_model = YOLO(YOLO_PATH if os.path.exists(YOLO_PATH) else "yolov8s.pt")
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


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def box_containment(inner, outer) -> float:
    """Fraction of `inner` box area that lies inside `outer` box."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_inner = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_inner


def sort_reading_order(dets):
    """Sorts bounding boxes top-to-bottom by rows, then left-to-right within each row."""
    if not dets:
        return dets
    avg_h = float(np.mean([d["box"][3] - d["box"][1] for d in dets]))
    row_thresh = max(25.0, avg_h * 0.55)

    dets_sorted_y = sorted(dets, key=lambda d: (d["box"][1] + d["box"][3]) / 2.0)
    rows = []
    for d in dets_sorted_y:
        cy = (d["box"][1] + d["box"][3]) / 2.0
        if not rows or abs(cy - rows[-1]["cy"]) > row_thresh:
            rows.append({"cy": cy, "items": [d]})
        else:
            rows[-1]["items"].append(d)
            rows[-1]["cy"] = float(np.mean([(x["box"][1] + x["box"][3]) / 2.0 for x in rows[-1]["items"]]))

    ordered = []
    for r in rows:
        ordered.extend(sorted(r["items"], key=lambda d: d["box"][0]))
    return ordered


def detect_fruits_yolo(pil_img: Image.Image):
    """
    Stage 1: Uses YOLOv8 to find every Apple, Banana, or Orange in ANY scene.
    On clean/uniform backgrounds, also supplements any missed extreme-rot fruits
    via OpenCV connected components (ignoring thin watermark bars).
    """
    w, h = pil_img.size
    res = yolo_model.predict(
        pil_img,
        classes=[46, 47, 49],
        conf=0.14,
        iou=0.55,
        imgsz=960,
        max_det=30,
        agnostic_nms=True,
        device="cpu",
        verbose=False,
    )[0]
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

    # Supplement on clean/uniform backgrounds (sample upper borders so bottom watermark bars don't skew std)
    rgb = np.array(pil_img)
    upper_border = np.concatenate([rgb[0, :], rgb[: h // 2, 0], rgb[: h // 2, -1]], axis=0)
    bg_med = np.median(upper_border, axis=0)
    bg_std = float(np.mean(np.std(upper_border, axis=0)))
    if bg_std < 35.0:
        diff = np.linalg.norm(rgb.astype(np.float32) - bg_med.astype(np.float32), axis=-1)
        mask = (diff > 32.0).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        num, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        min_area = (w * h) * 0.015
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            aspect = bw / max(1.0, float(bh))
            # Skip thin banner/watermark bars (e.g. alamy footer)
            if area < min_area or bw < 28 or bh < 28 or aspect > 3.5 or aspect < 0.25:
                continue
            cand = (max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh)))
            if all(box_iou(cand, d["box"]) < 0.25 for d in dets):
                dets.append({"box": cand, "yolo_fruit": None, "yolo_conf": 0.0})

    # Step A: Drop outer group/bunch wrapper boxes that enclose 2+ individual fruits
    # (e.g., a big box around an entire banana bunch or orange cluster)
    areas = [(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in dets]
    drop_indices = set()
    for i, big in enumerate(dets):
        children = [
            j for j, small in enumerate(dets)
            if j != i
            and areas[j] < areas[i] * 0.80
            and box_containment(small["box"], big["box"]) >= 0.65
        ]
        if len(children) >= 2:
            drop_indices.add(i)

    dets = [d for i, d in enumerate(dets) if i not in drop_indices]

    # Step B: Remove single redundant nested sub-boxes on the same fruit (only 1 child)
    dets.sort(key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), reverse=True)
    filtered = []
    for d in dets:
        is_dup = any(
            box_iou(d["box"], kept["box"]) >= 0.55
            or (
                box_containment(d["box"], kept["box"]) >= 0.78
                and (d["yolo_fruit"] == kept["yolo_fruit"] or d["yolo_fruit"] is None)
            )
            for kept in filtered
        )
        if not is_dup:
            filtered.append(d)

    # Keep up to 24 fruits, sorted in clean reading order (row-by-row, left-to-right)
    filtered.sort(key=lambda d: -d["yolo_conf"])
    filtered = filtered[:24]
    return sort_reading_order(filtered)


def draw_multi_fruit_overlay(pil_img: Image.Image, items_with_boxes) -> str:
    """
    Draws clean color-coded bounding boxes and non-overlapping numbered labels.
    Uses compact '#1', '#2' badges when >4 fruits so labels never overlap.
    """
    annotated = np.array(pil_img.copy())
    h, w = annotated.shape[:2]
    thickness = max(2, min(w, h) // 180)
    compact = len(items_with_boxes) > 4
    font_scale = max(0.45, min(w, h) / (580.0 if compact else 680.0))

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
        label = f"#{idx}" if compact else f"#{idx} {item['fruit']} {score}% ({tag})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ly = y1 + th + 8 if compact else max(th + 8, y1)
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
    out_img.thumbnail((760, 560), Image.Resampling.LANCZOS)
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
    try:
        X = np.array([[float(freshness_score), float(temp_c), float(humidity_pct)]])
        hours = float(rf_regressor.predict(X)[0])
        return max(0, round(hours))
    except Exception:
        base_hours = (float(freshness_score) / 100.0) * 168.0
        temp_factor = float(np.exp(-0.065 * (float(temp_c) - 4.0)))
        hum_factor = 1.0 - 0.003 * abs(float(humidity_pct) - 65.0)
        return max(0, round(base_hours * temp_factor * hum_factor))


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
    return {"status": "ok", "classes": CLASS_NAMES, "detector": os.path.basename(YOLO_PATH)}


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
            bx1, by1, bx2, by2 = det["box"]
            item["boxPct"] = {
                "x": round((bx1 / w) * 100.0, 2),
                "y": round((by1 / h) * 100.0, 2),
                "w": round(((bx2 - bx1) / w) * 100.0, 2),
                "h": round(((by2 - by1) / h) * 100.0, 2),
            }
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

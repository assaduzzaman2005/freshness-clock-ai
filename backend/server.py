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

# 1. Load All 3 Models (YOLOv8s Detector + MobileNetV2 Freshness CNN + Random Forest Regressor)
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

BASE_MODEL = cnn_model.layers[0]
HEAD_LAYERS = cnn_model.layers[1:]

app = FastAPI(title="Freshness Clock AI Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# def parse_fruit_name(class_label: str) -> str:
#     low = class_label.lower()
#     if "banana" in low:
#         return "Banana"
#     if "orange" in low:
#         return "Orange"
#     return "Apple"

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
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_inner = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_inner


def sort_reading_order(dets):
    if not dets:
        return dets
    avg_h = float(np.mean([d["box"][3] - d["box"][1] for d in dets]))
    row_thresh = max(22.0, avg_h * 0.52)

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


def _extract_yolo_dets(res, offset_x=0, offset_y=0, full_w=1, full_h=1):
    out = []
    for b in res.boxes:
        cls_id = int(b.cls[0])
        conf = float(b.conf[0])
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        x1 += offset_x
        x2 += offset_x
        y1 += offset_y
        y2 += offset_y
        bw, bh = x2 - x1, y2 - y1
        if bw < 22 or bh < 22:
            continue
        box = (
            max(0, int(round(x1))),
            max(0, int(round(y1))),
            min(full_w, int(round(x2))),
            min(full_h, int(round(y2))),
        )
        out.append({
            "box": box,
            "yolo_fruit": YOLO_FRUIT_CLASSES[cls_id],
            "yolo_conf": conf,
        })
    return out


def detect_fruits_yolo(pil_img: Image.Image):
    """
    High-recall multi-scale fruit detection:
    1) Full-frame YOLOv8s (imgsz=960)
    2) If >= 3 fruits detected (dense pile/bunch scene), runs 2x2 overlapping tiles
       (SAHI-style) to separate individual bananas, oranges, and apples!
    3) Supplements uniform studio backgrounds via OpenCV connected components.
    4) Drops outer bunch/cluster wrapper boxes & tiny occluded edge slivers.
    """
    w, h = pil_img.size
    res_full = yolo_model.predict(
        pil_img,
        classes=[46, 47, 49],
        conf=0.14,
        iou=0.55,
        imgsz=960,
        max_det=40,
        agnostic_nms=True,
        device="cpu",
        verbose=False,
    )[0]
    dets = _extract_yolo_dets(res_full, 0, 0, w, h)

    # SAHI-style 2x2 overlapping tiled pass for dense bunches/piles
    if len(dets) >= 2 and w >= 360 and h >= 300:
        tw, th = int(w * 0.62), int(h * 0.62)
        offsets = [(0, 0), (w - tw, 0), (0, h - th), (w - tw, h - th)]
        tiles = [pil_img.crop((ox, oy, ox + tw, oy + th)) for ox, oy in offsets]
        tile_results = yolo_model.predict(
            tiles,
            classes=[46, 47, 49],
            conf=0.18,
            iou=0.55,
            imgsz=640,
            max_det=25,
            agnostic_nms=True,
            device="cpu",
            verbose=False,
        )
        for (ox, oy), tr in zip(offsets, tile_results):
            for td in _extract_yolo_dets(tr, ox, oy, w, h):
                bx1, by1, bx2, by2 = td["box"]
                # Ignore boxes sliced sharply by internal tile seam
                touches_internal_x = (ox > 0 and abs(bx1 - ox) <= 3) or (ox == 0 and abs(bx2 - tw) <= 3)
                touches_internal_y = (oy > 0 and abs(by1 - oy) <= 3) or (oy == 0 and abs(by2 - th) <= 3)
                if touches_internal_x or touches_internal_y:
                    continue
                dets.append(td)

    # Supplement uniform backgrounds (white studio grids with shriveled fruits)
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
            if area < min_area or bw < 28 or bh < 28 or aspect > 3.5 or aspect < 0.25:
                continue
            cand = (max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh)))
            if all(box_iou(cand, d["box"]) < 0.25 for d in dets):
                dets.append({"box": cand, "yolo_fruit": None, "yolo_conf": 0.0})

    if not dets:
        return []

    # Step A: NMS deduplication (keep higher-confidence box when IoU >= 0.50)
    dets.sort(key=lambda d: -d["yolo_conf"])
    deduped = []
    for d in dets:
        if all(box_iou(d["box"], k["box"]) < 0.50 for k in deduped):
            deduped.append(d)
    dets = deduped

    # Step B: Drop outer group/bunch wrapper boxes that enclose 2+ smaller fruits
    areas = [(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in dets]
    drop_indices = set()
    for i, big in enumerate(dets):
        children = [
            j for j, small in enumerate(dets)
            if j != i
            and areas[j] < areas[i] * 0.78
            and box_containment(small["box"], big["box"]) >= 0.62
        ]
        if len(children) >= 2:
            drop_indices.add(i)
    dets = [d for i, d in enumerate(dets) if i not in drop_indices]

    # Step C: Drop single redundant nested sub-boxes inside one fruit
    dets.sort(key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), reverse=True)
    cleaned = []
    for d in dets:
        if not any(box_containment(d["box"], k["box"]) >= 0.75 for k in cleaned):
            cleaned.append(d)

    # Step D: In multi-fruit piles (>= 5 items), filter only tiny occluded background slivers
    if len(cleaned) >= 5:
        med_area = float(np.median([(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in cleaned]))
        cleaned = [
            d for d in cleaned
            if ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) >= med_area * 0.22
            and not (
                ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) < med_area * 0.45
                and 0.0 < d["yolo_conf"] < 0.22
            )
        ]

    # Consensus Fruit Smoothing for uniform grids/piles (e.g., 12 apples where 1-2 brown rotten apples look orange)
    votes = [d["yolo_fruit"] for d in cleaned if d["yolo_fruit"] and d["yolo_conf"] >= 0.35]
    if len(votes) >= 3:
        top_fruit = max(set(votes), key=votes.count)
        if votes.count(top_fruit) / len(votes) >= 0.72:
            for d in cleaned:
                if d["yolo_fruit"] != top_fruit and d["yolo_conf"] < 0.72:
                    d["yolo_fruit"] = top_fruit
                    d["yolo_conf"] = max(d["yolo_conf"], 0.55)

    cleaned.sort(key=lambda d: -d["yolo_conf"])
    cleaned = cleaned[:30]
    return sort_reading_order(cleaned)


def evaluate_peel_and_texture(crop_rgb: np.ndarray, fruit: str):
    """
    Border-aware foreground extraction + HSV peel health + Sobel wrinkle/necrosis
    analysis across Apple, Banana, and Orange.
    - On light backgrounds, pitch-black shriveled pixels ARE fruit (100% rotten!), not background.
    - On dark backgrounds, pitch-black background shadows are excluded so fresh oranges stay fresh.
    """
    h, w = crop_rgb.shape[:2]
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    h_ch = hsv[:, :, 0].astype(np.float32)
    s_ch = hsv[:, :, 1].astype(np.float32)
    v_ch = hsv[:, :, 2].astype(np.float32)

    bw_px = max(2, int(min(h, w) * 0.06))
    border_rgb = np.concatenate([
        crop_rgb[:bw_px, :, :].reshape(-1, 3),
        crop_rgb[-bw_px:, :, :].reshape(-1, 3),
        crop_rgb[:, :bw_px, :].reshape(-1, 3),
        crop_rgb[:, -bw_px:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border_rgb, axis=0)
    bg_is_dark = float(np.mean(bg_med)) < 65.0
    bg_is_light = float(np.mean(bg_med)) > 195.0

    rgb_diff = np.linalg.norm(crop_rgb.astype(np.float32) - bg_med.astype(np.float32), axis=-1)
    if bg_is_light:
        fg = (rgb_diff > 26.0) & ~((s_ch < 25) & (v_ch > 218))
    elif bg_is_dark:
        fg = (v_ch >= 42) & (rgb_diff > 24.0)
    else:
        yy, xx = np.ogrid[:h, :w]
        ell = (((xx - w / 2.0) / (w * 0.42)) ** 2 + ((yy - h / 2.0) / (h * 0.42)) ** 2) <= 1.0
        fg = ell & ~((s_ch < 22) & (v_ch > 225))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_eroded = cv2.erode(fg.astype(np.uint8), kernel) > 0
    if int(np.sum(fg_eroded)) >= 100:
        fg = fg_eroded

    fg_count = int(np.sum(fg))
    if fg_count < 60:
        return 50.0, 0.0, bg_is_light

    fh, fs, fv = h_ch[fg], s_ch[fg], v_ch[fg]

    # Check localized dark wormholes / necrotic bruises (exclude deep saturated crimson apple skin!)
    interior = cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    has_wormhole = False
    if int(np.sum(interior)) > 80:
        hi, si, vi = h_ch[interior], s_ch[interior], v_ch[interior]
        is_deep_crimson = ((hi <= 10) | (hi >= 168)) & (si >= 135) & (vi >= 45)
        dark_hole_px = int(np.sum((vi < 62.0) & ~is_deep_crimson))
        if dark_hole_px >= max(16, int(np.sum(interior) * 0.012)):
            has_wormhole = True

    # Surface shriveling / wrinkle roughness inside fruit interior
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    wrinkle_density = float(np.mean(grad_mag[interior] > 28.0)) if int(np.sum(interior)) > 50 else 0.0

    hole_penalty = 28.0 if has_wormhole else 0.0

    if fruit == "Orange":
        healthy = (fh >= 5) & (fh <= 28) & (fs >= 85) & (fv >= 95)
        necrotic = ((fv < 75) & (fs < 140)) | ((fh >= 35) & (fh <= 105) & (fs >= 35)) | ((fs < 50) & (fv < 155))
        h_ratio = float(np.sum(healthy)) / fg_count
        n_ratio = float(np.sum(necrotic)) / fg_count
        score = 92.0 * h_ratio + 15.0 * (1.0 - n_ratio) - 125.0 * n_ratio - 25.0 * max(0.0, wrinkle_density - 0.35) - hole_penalty
        return float(np.clip(score, 0.0, 100.0)), n_ratio + (0.25 if has_wormhole else 0.0), bg_is_light

    if fruit == "Banana":
        healthy = (fh >= 17) & (fh <= 75) & (fs >= 55) & (fv >= 110)
        necrotic = (fv < 92) | ((fh < 17) & (fv < 155) & (fs >= 40))
        h_ratio = float(np.sum(healthy)) / fg_count
        n_ratio = float(np.sum(necrotic)) / fg_count
        score = 98.0 * h_ratio + 10.0 * (1.0 - n_ratio) - 115.0 * n_ratio
        return float(np.clip(score, 0.0, 100.0)), n_ratio, bg_is_light

    # Apple: red (including deep crimson), crisp green, or bright yellow vs brown/charcoal rot
    healthy_red = ((fh <= 11) | (fh >= 165)) & (fs >= 65) & (fv >= 65)
    healthy_yellow_green = (fh >= 18) & (fh <= 80) & (fs >= 55) & (fv >= 125)
    healthy_blush = (fh > 11) & (fh < 18) & (fs >= 70) & (fv >= 145)
    healthy = healthy_red | healthy_yellow_green | healthy_blush

    black_rot = (fv < 62) & ~(((fh <= 10) | (fh >= 168)) & (fs >= 135))
    brown_rot = ((fh >= 6) & (fh <= 25) & (fv < 155) & (fs < 185)) | ((fs < 55) & (fv < 135))
    necrotic = black_rot | brown_rot

    h_ratio = float(np.sum(healthy)) / fg_count
    n_ratio = float(np.sum(necrotic)) / fg_count
    wrinkle_penalty = 55.0 * max(0.0, wrinkle_density - 0.18)

    score = 96.0 * h_ratio + 12.0 * (1.0 - n_ratio) - 110.0 * n_ratio - wrinkle_penalty - hole_penalty
    return float(np.clip(score, 0.0, 100.0)), n_ratio + wrinkle_density * 0.5 + (0.25 if has_wormhole else 0.0), bg_is_light


def classify_fruit_crop(
    crop_uint8: np.ndarray,
    probs: np.ndarray,
    temp_c: float,
    humidity: float,
    yolo_hint: str = None,
    yolo_conf: float = 0.0,
):
    """
    Fuses YOLOv8 object identity + MobileNetV2 CNN freshness + Border-Aware Peel & Texture Veto.
    """
    cnn_fruit_scores = {"Apple": 0.0, "Banana": 0.0, "Orange": 0.0}
    for i, c in enumerate(CLASS_NAMES):
        cnn_fruit_scores[parse_fruit_name(c)] += float(probs[i])

    fused = dict(cnn_fruit_scores)
    if yolo_hint and yolo_hint in fused:
        weight = 0.78 if yolo_conf >= 0.28 else 0.55
        for k in fused:
            fused[k] = (1.0 - weight) * cnn_fruit_scores[k] + (weight if k == yolo_hint else 0.0)

    fruit = max(fused, key=fused.get)

    fresh_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "fresh" in c.lower())
    rotten_idx = next(i for i, c in enumerate(CLASS_NAMES) if fruit.lower() in c.lower() and "rotten" in c.lower())

    f_prob = float(probs[fresh_idx])
    r_prob = float(probs[rotten_idx])

    total_fresh_all = sum(float(probs[i]) for i, c in enumerate(CLASS_NAMES) if "fresh" in c.lower())
    total_rotten_all = sum(float(probs[i]) for i, c in enumerate(CLASS_NAMES) if "rotten" in c.lower())

    if (f_prob + r_prob) < 0.15:
        cnn_score = (total_fresh_all / (total_fresh_all + total_rotten_all + 1e-6)) * 100.0
    else:
        cnn_score = (f_prob / (f_prob + r_prob + 1e-6)) * 100.0

    peel_score, rot_signal, bg_is_light = evaluate_peel_and_texture(crop_uint8, fruit)

    # 1. Hard Food-Safety Veto: Severe rot/charcoal/mold/shriveling can NEVER be masked by CNN hallucination!
    if peel_score < 38.0 or rot_signal >= 0.52:
        freshness_score = int(round(min(cnn_score, peel_score)))
    # 1b. Genuine CNN rotten conviction on the matched fruit (only when peel isn't clean)
    elif (f_prob + r_prob) >= 0.40 and cnn_score < 15.0 and peel_score < 72.0:
        freshness_score = int(round(0.75 * cnn_score + 0.25 * min(peel_score, 45.0)))
    # 2. Clean vibrant smooth fruit -> Fresh!
    elif peel_score >= 82.0 and rot_signal < 0.24:
        freshness_score = int(round(max(cnn_score, 0.15 * cnn_score + 0.85 * peel_score)))
    # 3. Moderate aging/wrinkling/wormholes/brown spots -> Ripening or Spoiled band
    elif peel_score < 72.0 or rot_signal >= 0.28:
        blended = 0.35 * cnn_score + 0.65 * peel_score
        freshness_score = int(round(min(blended, 70.0)))
    elif not bg_is_light and peel_score >= 76.0 and rot_signal < 0.26 and cnn_score < 65.0:
        freshness_score = int(round(0.20 * cnn_score + 0.80 * peel_score))
    else:
        freshness_score = int(round(0.65 * cnn_score + 0.35 * peel_score))

    freshness_score = int(np.clip(freshness_score, 0, 100))
    pred_class = CLASS_NAMES[fresh_idx] if freshness_score >= 50 else CLASS_NAMES[rotten_idx]
    confidence = round(max(fused[fruit], yolo_conf) * 100.0, 1)
    remaining_hours = predict_hours(freshness_score, temp_c, humidity)

    return {
        "fruit": fruit,
        "predictedClass": pred_class,
        "confidence": min(99.9, confidence),
        "freshnessScore": freshness_score,
        "remainingHours": remaining_hours,
        "_rotten_idx": rotten_idx,
    }


def draw_multi_fruit_overlay(pil_img: Image.Image, items_with_boxes) -> str:
    annotated = np.array(pil_img.copy())
    h, w = annotated.shape[:2]
    thickness = max(2, min(w, h) // 180)
    compact = len(items_with_boxes) > 4
    font_scale = max(0.45, min(w, h) / (580.0 if compact else 680.0))

    for idx, (box, item) in enumerate(items_with_boxes, 1):
        x1, y1, x2, y2 = box
        score = item["freshnessScore"]
        if score >= 75:
            color = (22, 163, 74)
            tag = "Fresh"
        elif score >= 40:
            color = (217, 119, 6)
            tag = "Soon"
        else:
            color = (220, 38, 38)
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


def generate_gradcam_data_url(
    orig_img: Image.Image,
    crop_tensor: np.ndarray,
    crop_box,
    rotten_idx: int,
    freshness_score: int,
) -> str:
    """
    Computes real MobileNetV2 Grad-CAM strictly for the ROTTEN class!
    If the fruit is fresh (>= 80%), applies minimal/zero red tint so clean fresh
    fruits NEVER show misleading red smudges.
    """
    disp = orig_img.copy()
    disp.thumbnail((360, 360), Image.Resampling.LANCZOS)

    # Clean fresh fruit -> draw a subtle green bounding indicator, no fake red rot tint!
    if freshness_score >= 80:
        scale_x = disp.width / orig_img.width
        scale_y = disp.height / orig_img.height
        x1, y1 = int(crop_box[0] * scale_x), int(crop_box[1] * scale_y)
        x2, y2 = int(crop_box[2] * scale_x), int(crop_box[3] * scale_y)
        arr = np.array(disp)
        cv2.rectangle(arr, (x1, y1), (x2, y2), (22, 163, 74), 2)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

    x_in = tf.convert_to_tensor(crop_tensor[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out = BASE_MODEL(x_in, training=False)
        tape.watch(conv_out)
        h = conv_out
        for layer in HEAD_LAYERS:
            h = layer(h, training=False)
        score = h[:, rotten_idx]

    grads = tape.gradient(score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1).numpy()
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    cam = np.clip((cam - 0.40) / 0.60, 0.0, 1.0)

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

    severity = float(np.clip((85.0 - freshness_score) / 60.0, 0.25, 1.0))
    alpha = (cam_arr * radial * 0.65 * severity)[..., None]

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

    dets = detect_fruits_yolo(img)

    # Case A: 2+ Fruits Detected -> Multi-Fruit Mode
    if len(dets) >= 2:
        crops_uint8 = [
            np.array(img.crop(d["box"]).resize((224, 224), Image.Resampling.LANCZOS), dtype=np.uint8)
            for d in dets
        ]
        batch = np.stack([c.astype(np.float32) / 255.0 for c in crops_uint8], axis=0)
        all_probs = cnn_model.predict(batch, verbose=0)

        items = []
        items_with_boxes = []
        for idx, (det, c_u8, p) in enumerate(zip(dets, crops_uint8, all_probs), 1):
            item = classify_fruit_crop(c_u8, p, temp_c, humidity, det["yolo_fruit"], det["yolo_conf"])
            item.pop("_rotten_idx", None)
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
            "mode": "YOLOv8s + SAHI + MobileNetV2 + HSV + RF",
            "isMultiFruit": True,
            "items": items,
            "fruit": primary["fruit"],
            "predictedClass": primary["predictedClass"],
            "confidence": primary["confidence"],
            "freshnessScore": primary["freshnessScore"],
            "remainingHours": primary["remainingHours"],
            "heatmapUrl": annotated_url,
        }

    # Case B: Single Fruit Detected by YOLOv8s
    if len(dets) == 1:
        det = dets[0]
        crop_u8 = np.array(img.crop(det["box"]).resize((224, 224), Image.Resampling.LANCZOS), dtype=np.uint8)
        crop_arr = crop_u8.astype(np.float32) / 255.0
        probs = cnn_model.predict(crop_arr[None, ...], verbose=0)[0]
        item = classify_fruit_crop(crop_u8, probs, temp_c, humidity, det["yolo_fruit"], det["yolo_conf"])
        rotten_idx = item.pop("_rotten_idx")
        item["index"] = 1
        heatmap_url = generate_gradcam_data_url(img, crop_arr, det["box"], rotten_idx, item["freshnessScore"])

        return {
            "mode": "YOLOv8s + MobileNetV2 + HSV + RF",
            "isMultiFruit": False,
            "items": [item],
            **item,
            "heatmapUrl": heatmap_url,
        }

    # Case C: Extreme Close-Up Fallback
    side = min(w, h)
    crop_side = max(32, int(side * 0.75))
    left, top = (w - crop_side) // 2, (h - crop_side) // 2
    box = (left, top, left + crop_side, top + crop_side)
    crop_u8 = np.array(img.crop(box).resize((224, 224), Image.Resampling.LANCZOS), dtype=np.uint8)
    crop_arr = crop_u8.astype(np.float32) / 255.0
    probs = cnn_model.predict(crop_arr[None, ...], verbose=0)[0]
    item = classify_fruit_crop(crop_u8, probs, temp_c, humidity)
    rotten_idx = item.pop("_rotten_idx")
    item["index"] = 1
    heatmap_url = generate_gradcam_data_url(img, crop_arr, box, rotten_idx, item["freshnessScore"])

    return {
        "mode": "MobileNetV2 + HSV + RF",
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

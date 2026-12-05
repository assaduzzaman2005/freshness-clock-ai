<p align="center">
  <img src="assets/banner.svg" alt="Freshness Clock AI Banner" width="100%" />
</p>
 
<p align="center">
  <a href="https://freshness-clock-ai.vercel.app">
    <img src="https://img.shields.io/badge/Live%20Web%20App-Vercel-16a34a?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Web App" />
  </a>
  <a href="https://assaduzzaman2005-freshness-clock-api.hf.space/health">
    <img src="https://img.shields.io/badge/24%2F7%20Cloud%20API-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Cloud API" />
  </a>
  <img src="https://img.shields.io/badge/CNN%20Test%20Accuracy-99%25-15803d?style=for-the-badge" alt="99% Test Accuracy" />
  <img src="https://img.shields.io/badge/YOLOv8s%20%2B%20SAHI-Multi--Fruit%20Detection-00B4D8?style=for-the-badge" alt="YOLOv8s + SAHI" />
  <img src="https://img.shields.io/badge/TensorFlow-MobileNetV2-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/FastAPI%20%2B%20React-Full--Stack-0284c7?style=for-the-badge&logo=react&logoColor=white" alt="FastAPI + React" />
</p>

---

## Project Summary

**Freshness Clock AI** is a full-stack **3-Model Hybrid AI System** that inspects single or multi-fruit photos (**Apple, Banana, and Orange**) to determine visual freshness, remaining edible shelf-life, food-safety risks, and ripeness-adjusted nutritional value.

- **Live Web Application (Mobile & Desktop):** https://freshness-clock-ai.vercel.app
- **24/7 Cloud Inference API (Hugging Face Spaces):** https://assaduzzaman2005-freshness-clock-api.hf.space
- **Complete 23-Step Training & Analytics Notebook:** [Freshness_Clock_AI_Training.ipynb](Freshness_Clock_AI_Training.ipynb)

### Core Capabilities
1. **Single & Multi-Fruit Detection (Up to 30 Fruits per Photo):** Uses high-resolution **YOLOv8s (`960px`) + SAHI `2×2` Overlapping Tiled Scan** with outer bunch-wrapper suppression to detect individual Apples, Bananas, and Oranges even in dense piles, bunches, or cluttered surfaces.
2. **99%-Accuracy Freshness Scoring + HSV Peel Verification:** Combines our fine-tuned **MobileNetV2 Transfer Learning CNN** (`99%` test accuracy on 2,698 unseen images) with **HSV Peel Health Analysis** so dark studio shadows never cause false spoilage readings on vibrant fruit.
3. **Spoilage-Only Explainable AI (Grad-CAM):** Computes real `MobileNetV2` Grad-CAM strictly on the `rotten` class—highlighting bruised/decaying areas on aging fruit while keeping clean fresh fruit free of false red marks.
4. **Interactive Freshness Clock (Shelf-Life Regressor):** A **Random Forest Regressor** recalculates exact remaining hours/days live as you switch between **Fridge (`4°C`)**, **AC Room (`22°C`)**, **Counter (`30°C`)**, or custom Temperature & Humidity sliders.
5. **Interactive Fullscreen Lightbox & Synced Hotspots:** Expand either the original or AI-annotated image to fullscreen and **click directly on any numbered fruit box (`#1`, `#2`, ...)** to inspect its individual shelf-life, safety verdict, and nutrition.
6. **3-Tier Food Safety, Disease Warnings & Dynamic Nutrition:** Displays storage tips for fresh fruit, zero-waste smoothie/cooking ideas for ripening fruit, and **toxin/foodborne illness warnings** (with clearly labeled reference nutrition) for spoiled fruit.

---

## Visual Output Showcase

| Mode 1: Single Fruit + Real Grad-CAM Spot Check | Mode 2: Multi-Fruit Detection + Interactive Inspector |
| :---: | :---: |
| <img src="assets/demo_single_gradcam.png" alt="Single Fruit Grad-CAM" height="270" /> | <img src="assets/demo_multi_fruit.png" alt="Multi-Fruit Detection" height="270" /> |
| **Apple (`rottenapples`) — 26% Freshness**<br/>Real `MobileNetV2` Grad-CAM highlights **only the bruised/rotten spot** on the fruit while keeping the dark background untouched. | **3 Fruits Detected Automatically (`1 Fresh • 1 Use Soon • 1 Spoiled`)**<br/>`#1 Apple 100%` • `#2 Apple 50%` • `#3 Apple 0%`<br/>Click any fruit box on the photo or card list to inspect its own clock & nutrition. |

---

## End-to-End 3-Model Architecture

```mermaid
flowchart TD
    A["User Uploads Photo (Mobile / Tablet / Desktop)"] --> B["Stage 1: YOLOv8s (960px) + SAHI 2x2 Tiled Scan"]
    B -->|"2+ Fruits Found"| C["Drop Outer Bunch Wrappers + Reading-Order Sort"]
    B -->|"1 Fruit Found"| D["Locked Fruit Bounding Box"]

    C --> E["Stage 2: MobileNetV2 CNN (99% Acc) + HSV Peel Health Check"]
    D --> E

    E --> F["Per-Fruit Freshness Score (0% - 100%) + Fruit Identity"]
    D --> G["Spoilage-Only Grad-CAM (out_relu layer)"]
    C --> H["Color-Coded Clickable Boxes (#1, #2, #3...)"]

    F --> I["Stage 3: Random Forest Shelf-Life Regressor"]
    J["Live Storage Sliders: Temp (°C) + Humidity (%)"] --> I

    I --> K["Remaining Shelf-Life Countdown (Days / Hours)"]
    F --> L["3-Tier Safety Verdict + Disease Risk Warnings"]
    F --> M["Dynamic Nutrition (Calories, Vitamin C, Sugar, Minerals)"]

    G --> N["Responsive React Web UI on Vercel (Fullscreen Zoom + Synced Inspector)"]
    H --> N
    K --> N
    L --> N
    M --> N
```

---

## What You Can Upload

| Supported Fruits | Supported Stages | Supported Scenes |
| :--- | :--- | :--- |
| **Apple** | Fresh, Ripening/Aging, Bruised, Rotten | Close-up or hand-held mobile photos |
| **Banana** | Fresh Green/Yellow, Spotted/Overripe, Spoiled | Dense market piles, banana bunches, or multi-stage grids |
| **Orange** | Fresh Whole/Sliced, Aging, Moldy/Spoiled | Mixed fruits on white, dark studio, wooden, or outdoor surfaces |

---

## Freshness Scoring, Safety Rules & Output Matrix

| Freshness Score | Status Pill | Safety Verdict | What the App Shows |
| :---: | :---: | :--- | :--- |
| **75% – 100%** | **Fresh (Green)** | **Safe to Eat Raw** | Full shelf-life countdown, clean green Spot Check, **Best Storage Tip**, and live nutrition with health roles |
| **40% – 74%** | **Ripening (Amber)** | **Use Soon (Cook or Smoothie)** | Shorter shelf-life, **Zero-Waste Recipe Idea** (smoothie/baking), and **Rising Sugar Alert** for diabetics |
| **0% – 39%** | **Spoiled (Red)** | **Not Safe — Discard Immediately** | Red warning theme, **Health Risk & Disease Warning** (patulin/mold/food poisoning), and **Reference Nutrition** (*what a fresh fruit would normally provide*) |

---

## Storage Environment Impact (Shelf-Life Regressor)

| Storage Preset | Temperature | Humidity | Shelf-Life Effect |
| :--- | :---: | :---: | :--- |
| **Fridge** | `4°C` | `60%` | **Lasts the longest** (slows microbial & enzymatic decay) |
| **AC Room** | `22°C` | `55%` | **Moderate shelf-life** (comfortable indoor storage) |
| **Counter** | `30°C` | `75%` | **Spoils fastest** (warm & humid weather accelerates decay) |
| **Custom Sliders** | `0°C – 40°C` | `30% – 95%` | **Live Q10 spoilage prediction** for any environment |

---

## 23-Step Colab Notebook Overview

Every part of the AI backend is documented step-by-step in [Freshness_Clock_AI_Training.ipynb](Freshness_Clock_AI_Training.ipynb):

- **Steps 1–4:** Google Drive mount & automated Kaggle dataset ingestion (`13,599` images)
- **Steps 5–7:** Exploratory Data Analysis (class distribution chart & sample grid)
- **Steps 8–10:** `80/20` train-validation split, separate `2,698`-image test set & `[0, 1]` normalization
- **Steps 11–15:** **Model 1 — MobileNetV2 Transfer Learning CNN** training, accuracy/loss curves, Classification Report (`99%` accuracy) & Confusion Matrix
- **Steps 16–18:** **Model 2 — Random Forest Shelf-Life Regressor** training, `MAE` / $R^2$ evaluation & scatter plot
- **Steps 19–21:** Dynamic Vitamin C / Sugar calculator, end-to-end sample test & saving `.keras` / `.pkl` models to Google Drive
- **Step 22:** **Explainable AI (Grad-CAM)** spoilage region visualization
- **Step 23:** **Multi-Fruit Detection Pipeline (`YOLOv8s + MobileNetV2 + Random Forest`)**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `freshapples` | 0.96 | 0.99 | 0.97 | 395 |
| `freshbanana` | 1.00 | 1.00 | 1.00 | 381 |
| `freshoranges` | 0.99 | 0.98 | 0.99 | 388 |
| `rottenapples` | 0.99 | 0.97 | 0.98 | 601 |
| `rottenbanana` | 1.00 | 1.00 | 1.00 | 530 |
| `rottenoranges` | 0.98 | 1.00 | 0.99 | 403 |
| **Overall Accuracy** | **0.99** | **0.99** | **0.99** | **2,698** |

- **Primary Dataset:** [Fruits Fresh and Rotten for Classification (Kaggle)](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
- **Nutrition Reference:** [USDA FoodData Central](https://fdc.nal.usda.gov/)

---

## Project Structure

```text
freshness-clock-ai/
├── assets/                             # Banner & real AI output showcase images
├── Freshness_Clock_AI_Training.ipynb   # Complete 23-step Colab training & XAI notebook
├── models/                             # Saved trained weights (no retraining needed)
│   ├── freshness_mobilenetv2.keras     # Trained MobileNetV2 CNN (99% accuracy)
│   ├── shelf_life_rf.pkl               # Trained Random Forest Shelf-Life Regressor
│   ├── yolov8s.pt                      # YOLOv8s multi-fruit object detector
│   └── class_names.json                # 6 class labels
├── backend/
│   ├── server.py                       # FastAPI server (YOLOv8s + SAHI + CNN + HSV + Grad-CAM + RF)
│   └── requirements.txt                # Python backend dependencies
├── Dockerfile                          # Cloud container definition
└── web/                                # Responsive React + Vite Web UI (deployed on Vercel)
    ├── src/
    │   ├── App.jsx                     # Unified UI, Lightbox zoom, clickable fruit boxes & history
    │   ├── index.css                   # Fluid responsive styles (320px phones to 2K+ monitors)
    │   ├── data/nutritionData.js       # Nutrient roles, storage tips & disease risk warnings
    │   └── utils/aiEngine.js           # Cloud API client & offline fallback
    ├── vercel.json
    └── package.json
```

---

## Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/assaduzzaman2005/freshness-clock-ai.git
cd freshness-clock-ai

# 2. (Optional) Run the AI backend locally on port 8000
cd backend
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000

# 3. Run the Web UI (connects to 24/7 Cloud API by default, or set VITE_API_URL=http://127.0.0.1:8000)
cd ../web
npm install
npm run dev
```

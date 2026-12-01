<p align="center">
  <img src="assets/banner.svg" alt="Freshness Clock AI Banner" width="100%" />
</p>

<p align="center">
  <a href="https://freshness-clock-ai.vercel.app">
    <img src="https://img.shields.io/badge/Live%20Demo-Vercel-16a34a?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Demo" />
  </a>
  <img src="https://img.shields.io/badge/CNN%20Test%20Accuracy-99%25-15803d?style=for-the-badge" alt="99% Test Accuracy" />
  <img src="https://img.shields.io/badge/TensorFlow-MobileNetV2-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React%20%2B%20Vite-Frontend-0284c7?style=for-the-badge&logo=react&logoColor=white" alt="React + Vite" />
  <img src="https://img.shields.io/badge/YOLOv8-Object%20Detection-00FFFF?style=for-the-badge" alt="YOLOv8" />
  <img src="https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
</p>

---

## Overview

**Freshness Clock AI** is an end-to-end **Hybrid Machine Learning & Deep Learning** web application that analyzes fruit photos to tell you:

1. **What fruit it is** (Single fruit or multiple fruits in one photo)
2. **How fresh it is** (`0% – 100%` Freshness Score)
3. **Exactly how long it will last** (Dynamic Shelf-Life Clock based on Fridge / AC Room / Counter temperature & humidity)
4. **Where spoilage is happening** (Real **MobileNetV2 Grad-CAM** or **Color-Coded Multi-Fruit Bounding Boxes**)
5. **Whether it is safe to eat** (3-tier food safety verdict + disease/toxin risk warnings + zero-waste recipe ideas)
6. **What nutrients it provides** (Dynamic Vitamin C decay, rising sugar alerts, calories, minerals, and health benefits)

> **Live Web App:** https://freshness-clock-ai.vercel.app

---

## Visual Output Showcase

| Mode 1: Single Fruit + Real Grad-CAM Spot Check | Mode 2: Multi-Fruit Detection + Per-Fruit Scoring |
| :---: | :---: |
| <img src="assets/demo_single_gradcam.png" alt="Single Fruit Grad-CAM" height="270" /> | <img src="assets/demo_multi_fruit.png" alt="Multi-Fruit Detection" height="270" /> |
| **Apple (`rottenapples`) — 26% Freshness**<br/>Real `MobileNetV2` Grad-CAM highlights **only the bruised/rotten spot** on the fruit while keeping the dark background untouched. | **3 Fruits Detected Automatically**<br/>`#1 Apple 100% (Fresh)` • `#2 Apple 50% (Use Soon)` • `#3 Apple 0% (Spoiled)`<br/>Click any detected fruit card in the UI to inspect its own clock & nutrition. |

---

## System Architecture & Decision Flow

```mermaid
flowchart TD
    A["User Uploads Photo (Single or Multiple Fruits)"] --> B["OpenCV Foreground Segmentation"]
    B -->|"2+ Fruits Detected"| C["Crop Each Fruit (Left to Right)"]
    B -->|"Single Fruit"| D["Multi-Scale Center-Crop TTA (100%, 75%, 60%)"]

    C --> E["Model 1: MobileNetV2 CNN (99% Accuracy)"]
    D --> E

    E --> F["Freshness Score (0% - 100%) + Fruit Class"]
    D --> G["Real Grad-CAM Heatmap (out_relu layer)"]
    C --> H["Color-Coded Bounding Boxes (#1, #2, #3...)"]

    F --> I["Model 2: Random Forest Shelf-Life Regressor"]
    J["Storage Inputs: Temp (°C) + Humidity (%)"] --> I

    I --> K["Remaining Shelf-Life (Days / Hours)"]
    F --> L["3-Tier Safety Engine + Health Risk Warnings"]
    F --> M["Dynamic Nutrition Engine (Calories, Vitamin C, Sugar, Minerals)"]

    G --> N["Responsive React Web UI (Vercel)"]
    H --> N
    K --> N
    L --> N
    M --> N
```

---

## What You Can Upload

| Supported Fruits | Supported Stages | Supported Photo Styles |
| :--- | :--- | :--- |
| **Apple** | Fresh, Ripening/Aging, Bruised, Rotten | Single close-up or hand-held mobile photo |
| **Banana** | Fresh, Spotted/Overripe, Spoiled | Multiple fruits of the same type at different stages |
| **Orange** | Fresh, Aging, Moldy/Spoiled | Mixed fruits (Apple + Banana + Orange together) on a clean surface |

---

## Freshness Scoring, Safety Rules & Output Guide

| Freshness Score | Status Badge | Safety Action | What the UI Displays |
| :---: | :---: | :--- | :--- |
| **75% – 100%** | **Fresh (Green)** | **Safe to Eat Raw** | Full shelf-life countdown, **Best Storage Tip**, and live nutrition with health benefits |
| **40% – 74%** | **Ripening (Amber)** | **Use Soon (Cook or Smoothie)** | Shorter shelf-life, **Zero-Waste Recipe Tip** (smoothie/baking), and **Rising Sugar Alert** for diabetics |
| **0% – 39%** | **Spoiled (Red)** | **Not Safe — Discard Immediately** | Red warning card, **Disease & Toxin Risk Warning** (e.g., patulin/mold food poisoning), and clearly labeled **Reference Nutrition** (*what a fresh fruit would normally provide*) |

---

## How Storage Conditions Change Shelf-Life (Model 2)

Our **Random Forest Regressor** recalculates remaining shelf-life live as you click presets or drag the Temperature & Humidity sliders:

| Storage Preset | Temperature | Humidity | Shelf-Life Impact |
| :--- | :---: | :---: | :--- |
| **Fridge** | `4°C` | `60%` | **Lasts the longest** (slows microbial & enzymatic decay) |
| **AC Room** | `22°C` | `55%` | **Moderate shelf-life** (balanced indoor storage) |
| **Counter** | `30°C` | `75%` | **Spoils fastest** (warm & humid environments accelerate spoilage) |
| **Custom Sliders** | `0°C – 40°C` | `30% – 95%` | **Real-time Q10 decay prediction** for any climate |

---

## Model Evaluation & Datasets

Trained in Google Colab ([Freshness_Clock_AI_Training.ipynb](Freshness_Clock_AI_Training.ipynb)) across **21 modular cells** and evaluated on **2,698 unseen test images**:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `freshapples` | 0.96 | 0.99 | 0.97 | 395 |
| `freshbanana` | 1.00 | 1.00 | 1.00 | 381 |
| `freshoranges` | 0.99 | 0.98 | 0.99 | 388 |
| `rottenapples` | 0.99 | 0.97 | 0.98 | 601 |
| `rottenbanana` | 1.00 | 1.00 | 1.00 | 530 |
| `rottenoranges` | 0.98 | 1.00 | 0.99 | 403 |
| **Overall Accuracy** | **0.99** | **0.99** | **0.99** | **2,698** |

- **Image Dataset (13,599 images):** [Fruits Fresh and Rotten for Classification (Kaggle)](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
- **Nutrition Reference:** [USDA FoodData Central](https://fdc.nal.usda.gov/)

---

## Project Structure

```text
freshness-clock-ai/
├── assets/
│   ├── banner.svg                      # Custom hero banner
│   ├── demo_single_gradcam.png         # Real Grad-CAM output sample
│   └── demo_multi_fruit.png            # Real Multi-Fruit detection sample
├── Freshness_Clock_AI_Training.ipynb   # 21-step Colab training & analytics notebook
├── models/                             # Pre-trained saved models (no retraining needed)
│   ├── freshness_mobilenetv2.keras     # Trained MobileNetV2 CNN (99% accuracy)
│   ├── shelf_life_rf.pkl               # Trained Random Forest Shelf-Life Regressor
│   └── class_names.json                # 6 class labels
├── backend/
│   ├── server.py                       # FastAPI server (Multi-Fruit + TTA + Grad-CAM + RF)
│   └── requirements.txt                # Python dependencies
└── web/                                # Vercel-ready React + Vite frontend
    ├── src/
    │   ├── App.jsx                     # Single-screen responsive consumer UI
    │   ├── index.css                   # Bright theme & micro-animations
    │   ├── data/nutritionData.js       # Dynamic nutrition, benefits & disease risk DB
    │   └── utils/aiEngine.js           # Backend connector & offline fallback
    ├── vercel.json
    └── package.json
```

---

## Run Locally (Full Live AI Mode)

### 1. Clone the Repository
```bash
git clone https://github.com/assaduzzaman2005/freshness-clock-ai.git
cd freshness-clock-ai
```

### 2. Start the AI Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000
```

### 3. Start the Web UI (React + Vite)
```bash
cd web
npm install
npm run dev
```

Open **http://localhost:5173** (or the live Vercel app **https://freshness-clock-ai.vercel.app** while your local backend is running) — the header will display **`● Live AI Ready`**.

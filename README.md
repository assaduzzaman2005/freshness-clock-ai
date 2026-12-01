# Freshness Clock AI

> **Smart Fruit Freshness, Shelf-Life Countdown & Food Safety Intelligence**  
> **Live Web App:** https://freshness-clock-ai.vercel.app  
> A hybrid Machine Learning & Deep Learning system combining **MobileNetV2 Transfer Learning (99% Test Accuracy)** with a **Random Forest Shelf-Life Regressor** and a bright, responsive **React Web Application**.

---

## Key Features

- **Visual Freshness Analysis (99% Test Accuracy):** Identifies **Apple, Banana, and Orange** freshness vs. spoilage from uploaded photos using a fine-tuned MobileNetV2 CNN.
- **Interactive Freshness Clock (Storage Simulator):** Predicts exact remaining shelf-life in hours/days based on where you store the fruit (**Fridge 4°C**, **AC Room 22°C**, **Counter 30°C**, or custom Temperature & Humidity sliders).
- **Spot Check Overlay:** Visually highlights bruised, dark, or aging regions on the uploaded fruit photo.
- **Smart Food Safety & Health Risk Warnings:**
  - **Safe to Eat Raw** (with best storage tips)
  - **Use Soon** (smoothie, baking, or cooking recommendations to prevent food waste)
  - **Discard Immediately** (clear disease & toxin risk warnings such as patulin/mold food poisoning)
- **Context-Aware Dynamic Nutrition:** Adjusts Vitamin C decay and rising natural sugar levels by ripeness. When a fruit is **spoiled**, nutrition is collapsed by default and clearly marked as *reference nutrition if fresh*.
- **Recent Scan History:** Keeps a quick visual strip of recently scanned items.

---

## Hybrid AI Architecture

| Component | Model / Algorithm | Purpose | Performance |
| :--- | :--- | :--- | :--- |
| **Model 1 (Vision)** | MobileNetV2 CNN (Transfer Learning) | Fruit & Freshness Classification (6 classes) | **99% Test Accuracy** (2,698 test images) |
| **Model 2 (Shelf-Life)** | Random Forest Regressor | Predicts remaining hours from `[freshness, temp, humidity]` | High $R^2$ & low MAE |
| **Backend API** | FastAPI + Uvicorn | Serves `.keras` & `.pkl` models via REST API | Local & Cloud Ready |
| **Frontend UI** | React + Vite | Responsive single-screen consumer web app | Deployed on Vercel |

---

## Project Structure

```text
Freshness-Clock-AI/
├── Freshness_Clock_AI_Training.ipynb   # 21-step Colab training & analytics notebook
├── models/                             # Pre-trained saved models (no retraining needed)
│   ├── freshness_mobilenetv2.keras     # Trained MobileNetV2 CNN (99% accuracy)
│   ├── shelf_life_rf.pkl               # Trained Random Forest Regressor
│   └── class_names.json                # 6 class labels
├── backend/
│   ├── server.py                       # FastAPI inference server
│   └── requirements.txt                # Python dependencies
└── web/                                # Vercel-ready React + Vite frontend
    ├── src/
    │   ├── App.jsx
    │   ├── index.css
    │   ├── data/nutritionData.js
    │   └── utils/aiEngine.js
    ├── vercel.json
    └── package.json
```

---

## Public Datasets Used

- **Primary Image Dataset (13,599 images):** [Fruits Fresh and Rotten for Classification (Kaggle)](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
- **Nutrition Reference:** [USDA FoodData Central](https://fdc.nal.usda.gov/)

---

## Run Locally

### 1. Start the AI Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000
```

### 2. Start the Web UI (React + Vite)
```bash
cd web
npm install
npm run dev
```
Open **http://localhost:5173** in your browser — you should see `● Live AI Ready` in the header.

---

## Retraining in Google Colab
Open `Freshness_Clock_AI_Training.ipynb` in Google Colab, paste your Kaggle API token in **Step 3** (`YOUR_KAGGLE_TOKEN`), and run all 21 cells. Trained models are saved automatically to Google Drive (`MyDrive/Freshness_Clock_AI/`).

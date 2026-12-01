import { NUTRITION_DB } from "../data/nutritionData";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

/**
 * Checks if the local Python FastAPI backend (real .keras + .pkl models) is running.
 */
export async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    return res.ok;
  } catch {
    return false;
  }
}

/**
 * Sends the uploaded image file to the local FastAPI server (real MobileNetV2 CNN + RF Regressor).
 * Falls back to a browser pixel estimator only if the local backend is offline.
 */
export async function analyzeFruitFile(file, imgElement, tempC, humidity) {
  try {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("temp_c", String(tempC));
    formData.append("humidity", String(humidity));

    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body: formData,
    });
    if (res.ok) {
      return await res.json();
    }
  } catch {
    // Fallback below if backend is offline
  }
  return estimateFromPixels(imgElement);
}

/**
 * Calls the real Random Forest Regressor on the backend when storage sliders change.
 */
export async function fetchShelfLifeFromBackend(freshnessScore, tempC, humidity) {
  try {
    const res = await fetch(`${API_BASE}/shelf-life`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        freshness_score: freshnessScore,
        temp_c: tempC,
        humidity: humidity,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      return formatShelfLife(data.remainingHours, freshnessScore);
    }
  } catch {
    // Fallback to formula below
  }
  return predictShelfLifeLocal("Apple", freshnessScore, tempC, humidity);
}

export function formatShelfLife(hours, freshnessScore) {
  if (freshnessScore < 25 || hours <= 0) {
    return { hours: 0, label: "Expired (0 hrs)", status: "discard" };
  }

  let label = `${hours} Hours`;
  if (hours >= 48) {
    const days = Math.floor(hours / 24);
    const remH = hours % 24;
    label = remH > 0 ? `${days} Days ${remH} Hrs` : `${days} Days`;
  }

  let status = "safe";
  if (freshnessScore < 40 || hours < 6) status = "discard";
  else if (freshnessScore < 75 || hours < 36) status = "smoothie";

  return { hours, label, status };
}

export function predictShelfLifeLocal(fruitName, freshnessScore, tempC, humidityPct) {
  const fruitInfo = NUTRITION_DB[fruitName] || NUTRITION_DB.Apple;
  if (freshnessScore < 25) {
    return { hours: 0, label: "Expired (0 hrs)", status: "discard" };
  }
  const baseHours = (freshnessScore / 100) * fruitInfo.maxShelfHoursAt4C;
  const tempFactor = Math.exp(-0.065 * (tempC - 4.0));
  const humidityFactor = 1.0 - 0.003 * Math.abs(humidityPct - 65.0);
  const hours = Math.max(0, Math.round(baseHours * tempFactor * humidityFactor));
  return formatShelfLife(hours, freshnessScore);
}

function estimateFromPixels(imgElement) {
  const canvas = document.createElement("canvas");
  canvas.width = 112;
  canvas.height = 112;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, 112, 112);
  const { data } = ctx.getImageData(0, 0, 112, 112);

  let rSum = 0, gSum = 0, bSum = 0, darkPixels = 0, count = 0;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    if (r > 235 && g > 235 && b > 235) continue;
    rSum += r; gSum += g; bSum += b;
    count++;
    if ((r < 95 && g < 80 && b < 70) || (r > 60 && r < 130 && g < 90 && b < 55)) {
      darkPixels++;
    }
  }

  count = count || 1;
  const avgR = rSum / count, avgG = gSum / count, avgB = bSum / count;
  let fruit = "Apple";
  if (avgR > 140 && avgG > 115 && avgB < 95) {
    fruit = avgG > avgR * 0.72 ? "Banana" : "Orange";
  } else if (avgR > avgG * 1.35 && avgG > 75) {
    fruit = "Orange";
  }

  const darkRatio = darkPixels / count;
  const freshnessScore = Math.max(12, Math.min(98, Math.round((1 - darkRatio * 2.1) * 100)));

  return {
    mode: "Offline Estimator",
    fruit,
    predictedClass: freshnessScore >= 50 ? `fresh${fruit.toLowerCase()}` : `rotten${fruit.toLowerCase()}`,
    confidence: 90.0,
    freshnessScore,
  };
}

/**
 * Generates an Explainable AI Spot Check overlay on a Canvas.
 */
export function drawSpoilageHeatmap(imgElement, canvasElement) {
  const w = 280;
  const h = 280;
  canvasElement.width = w;
  canvasElement.height = h;
  const ctx = canvasElement.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;

  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], g = d[i + 1], b = d[i + 2];
    if (r > 235 && g > 235 && b > 235) continue;
    const isSpoiled = (r < 95 && g < 80 && b < 70) || (r > 60 && r < 130 && g < 85 && b < 55);
    if (isSpoiled) {
      d[i] = Math.min(255, r + 150);
      d[i + 1] = Math.max(0, g - 30);
      d[i + 2] = Math.max(0, b - 40);
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

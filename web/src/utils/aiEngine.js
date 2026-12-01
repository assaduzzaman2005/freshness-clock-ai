import { NUTRITION_DB } from "../data/nutritionData";

const API_BASE =
  import.meta.env.VITE_API_URL ||
  "https://assaduzzaman2005-freshness-clock-api.hf.space";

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
  if (freshnessScore < 40 || hours <= 0) {
    return { hours: 0, label: "Expired (0 hrs)", status: "discard" };
  }

  let label = `${hours} Hours`;
  if (hours >= 48) {
    const days = Math.floor(hours / 24);
    const remH = hours % 24;
    label = remH > 0 ? `${days} Days ${remH} Hrs` : `${days} Days`;
  }

  // Align safety verdict strictly with Freshness Score so 99% fresh fruit at 30°C never says 'Ripening'
  const status = freshnessScore >= 75 ? "safe" : "smoothie";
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
 * Offline fallback Spot Check overlay on a Canvas.
 * Preserves exact aspect ratio and ignores dark/gray/white backgrounds so
 * only brownish/bruised spots inside the central fruit area are highlighted.
 */
export function drawSpoilageHeatmap(imgElement, canvasElement) {
  const maxDim = 280;
  const natW = imgElement.naturalWidth || 280;
  const natH = imgElement.naturalHeight || 280;
  const scale = Math.min(maxDim / natW, maxDim / natH, 1);
  const w = Math.max(1, Math.round(natW * scale));
  const h = Math.max(1, Math.round(natH * scale));

  canvasElement.width = w;
  canvasElement.height = h;
  const ctx = canvasElement.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;

  const cx = w / 2;
  const cy = h / 2;
  const rx = w * 0.34;
  const ry = h * 0.34;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      // Only inspect central fruit region (ignore outer background)
      const normDist = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
      if (normDist > 1.0) continue;

      const idx = (y * w + x) * 4;
      const r = d[idx], g = d[idx + 1], b = d[idx + 2];

      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC === 0 ? 0 : (maxC - minC) / maxC;

      // Ignore neutral gray/black/white background pixels (low saturation)
      if (sat < 0.14 || maxC < 45 || minC > 220) continue;

      // Highlight warm dark-brown / bruised spots on fruit surface
      const isBrownSpot = r > g && r > b && r >= 55 && r <= 155 && g >= 35 && g <= 115 && b <= 95;
      if (isBrownSpot) {
        const blend = 0.55 * (1 - normDist * 0.5);
        d[idx] = Math.min(255, Math.round(r * (1 - blend) + 239 * blend));
        d[idx + 1] = Math.round(g * (1 - blend) + 45 * blend);
        d[idx + 2] = Math.round(b * (1 - blend) + 35 * blend);
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

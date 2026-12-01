import React, { useState, useEffect, useRef } from "react";
import {
  Clock,
  Upload,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Thermometer,
  Droplets,
  Leaf,
  HeartPulse,
  ShieldAlert,
  Sparkles,
  RotateCcw,
  Flame,
  History,
  Trash2,
  Maximize2,
  X,
} from "lucide-react";
import {
  checkBackendHealth,
  analyzeFruitFile,
  fetchShelfLifeFromBackend,
  formatShelfLife,
  drawSpoilageHeatmap,
} from "./utils/aiEngine";
import { getDynamicNutrition } from "./data/nutritionData";

function FreshnessClockLoader({ size = 56, spinning = true }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      className="fc-clock-svg"
      aria-hidden="true"
    >
      {/* Soft pulsing outer halo when analyzing */}
      {spinning && (
        <circle
          cx="32"
          cy="32"
          r="28"
          fill="#dcfce7"
          className="fc-clock-halo"
        />
      )}
      {/* Brand organic green badge */}
      <rect x="8" y="8" width="48" height="48" rx="14" fill="#16a34a" />
      {/* Clock dial */}
      <circle cx="32" cy="33" r="15" stroke="#ffffff" strokeWidth="2.6" />
      {/* Leaf accent on top-right of dial */}
      <path
        d="M39 16c3.5-4.5 9.5-5 12-2.2-2.2 4.8-7 6.5-12 2.2z"
        fill="#86efac"
      />
      {/* Hour hand */}
      <line
        x1="32"
        y1="33"
        x2="32"
        y2="24"
        stroke="#ffffff"
        strokeWidth="2.8"
        strokeLinecap="round"
        className={spinning ? "fc-hand-slow" : ""}
      />
      {/* Minute hand */}
      <line
        x1="32"
        y1="33"
        x2="40"
        y2="33"
        stroke="#bbf7d0"
        strokeWidth="2.4"
        strokeLinecap="round"
        className={spinning ? "fc-hand-fast" : ""}
      />
      <circle cx="32" cy="33" r="2.2" fill="#ffffff" />
    </svg>
  );
}

export default function App() {
  const [backendOnline, setBackendOnline] = useState(false);

  // Image & Analysis State
  const [selectedFile, setSelectedFile] = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [heatmapUrl, setHeatmapUrl] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [shelfLife, setShelfLife] = useState(null);

  // Fullscreen Lightbox Modal ('original' | 'detected' | null)
  const [lightboxView, setLightboxView] = useState(null);

  // Recent Scan History
  const [history, setHistory] = useState([]);

  // Storage Conditions (default: Counter / Room Temp)
  const [storageMode, setStorageMode] = useState("room");
  const [tempC, setTempC] = useState(30);
  const [humidity, setHumidity] = useState(75);

  const imgRef = useRef(null);
  const heatmapRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    checkBackendHealth().then((ok) => setBackendOnline(ok));
  }, []);

  // Close fullscreen modal with Escape key
  useEffect(() => {
    if (!lightboxView) return;
    const onKey = (e) => {
      if (e.key === "Escape") setLightboxView(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightboxView]);

  const activeItem =
    result?.items && result.items.length > 0
      ? result.items[selectedIdx] || result.items[0]
      : result;

  // Re-query Random Forest Regressor whenever active item or storage sliders change
  useEffect(() => {
    if (!activeItem) return;
    let active = true;
    fetchShelfLifeFromBackend(activeItem.freshnessScore, tempC, humidity).then((sl) => {
      if (active) setShelfLife(sl);
    });
    return () => {
      active = false;
    };
  }, [activeItem, tempC, humidity]);

  const handleFileChange = (file) => {
    if (!file) return;
    setSelectedFile(file);
    setAnalyzing(true);
    setHeatmapUrl(null);
    setResult(null);
    setSelectedIdx(0);
    setShelfLife(null);
    setImageUrl(URL.createObjectURL(file));
  };

  const handleReset = () => {
    setSelectedFile(null);
    setImageUrl(null);
    setHeatmapUrl(null);
    setAnalyzing(false);
    setResult(null);
    setSelectedIdx(0);
    setShelfLife(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const runAnalysis = async () => {
    if (!imgRef.current || !selectedFile) return;
    setAnalyzing(true);
    try {
      const pred = await analyzeFruitFile(selectedFile, imgRef.current, tempC, humidity);
      const sl =
        typeof pred.remainingHours === "number"
          ? formatShelfLife(pred.remainingHours, pred.freshnessScore)
          : await fetchShelfLifeFromBackend(pred.freshnessScore, tempC, humidity);

      setResult(pred);
      setSelectedIdx(0);
      setShelfLife(sl);

      if (pred.heatmapUrl) {
        setHeatmapUrl(pred.heatmapUrl);
      } else if (heatmapRef.current) {
        drawSpoilageHeatmap(imgRef.current, heatmapRef.current);
      }

      // Add to recent history (keep latest 6)
      setHistory((prev) => [
        {
          id: Date.now(),
          thumb: imageUrl,
          fruit: pred.fruit,
          freshnessScore: pred.freshnessScore,
          status: sl.status,
          label: sl.label,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
        ...prev.slice(0, 5),
      ]);
    } finally {
      setAnalyzing(false);
    }
  };

  const applyPreset = (mode, t, h) => {
    setStorageMode(mode);
    setTempC(t);
    setHumidity(h);
  };

  const nutrition = activeItem
    ? getDynamicNutrition(activeItem.fruit, activeItem.freshnessScore)
    : null;
  const isSpoiled = shelfLife?.status === "discard";
  const isMulti = Boolean(result?.isMultiFruit && result?.items?.length > 1);

  const statusMeta = {
    safe: {
      pill: "pill-green",
      bg: "#f0fdf4",
      border: "#bbf7d0",
      title: "Safe to Eat Raw",
      desc: "This fruit looks fresh, nutritious, and safe to enjoy directly.",
      icon: <CheckCircle2 size={20} color="#16a34a" />,
    },
    smoothie: {
      pill: "pill-amber",
      bg: "#fffbeb",
      border: "#fde68a",
      title: "Use Soon (Cook or Smoothie)",
      desc: nutrition?.smoothieTip || "Best used soon in smoothies, baking, or cooking.",
      icon: <AlertTriangle size={20} color="#d97706" className="pulse-icon" />,
    },
    discard: {
      pill: "pill-red",
      bg: "#fef2f2",
      border: "#fca5a5",
      title: "Not Safe to Eat — Discard Immediately",
      desc: "Visible spoilage detected. Eating spoiled fruit can harm your health.",
      icon: <XCircle size={20} color="#dc2626" className="pulse-icon" />,
    },
  };

  return (
    <div className="app-shell">
      {/* Clean Consumer Header */}
      <header className="header">
        <div className="brand">
          <div className="brand-logo">
            <Leaf size={22} />
          </div>
          <div>
            <h1>Freshness Clock</h1>
            <p>Check how fresh your fruit is, how long it will last &amp; if it is safe to eat</p>
          </div>
        </div>

        <span className={`pill ${backendOnline ? "pill-green" : "pill-amber"}`}>
          <span className={backendOnline ? "pulse-icon" : ""}>●</span>
          {backendOnline ? "Live AI Ready" : "Offline Mode"}
        </span>
      </header>

      {/* Main Single-Screen Layout */}
      <main className="main-grid">
        {/* Left Column: Photo Upload & Storage Selector */}
        <section className="card">
          <div className="section-head">
            <div>
              <h2>1. Upload a Fruit Photo</h2>
              <p>Upload a clear photo of an Apple, Banana, or Orange</p>
            </div>
            {imageUrl && (
              <button type="button" className="btn btn-outline" onClick={handleReset}>
                <RotateCcw size={14} /> New Scan
              </button>
            )}
          </div>

          {/* Supported Fruits Visual Guide */}
          <div className="supported-fruits" aria-label="Supported fruits">
            <span className="fruit-chip">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M12 6c0-2 1.5-3.5 3.5-4" stroke="#65a30d" strokeWidth="1.8" strokeLinecap="round" />
                <path d="M12.5 5.5c1.5-1.5 4-1.5 5-0.5-1 1.8-3 2.5-5 1.5z" fill="#22c55e" />
                <path d="M12 7c-2.8-1.4-6.5.4-6.5 4.6 0 4.6 3.1 9.4 6.5 9.4s6.5-4.8 6.5-9.4C18.5 7.4 14.8 5.6 12 7z" fill="#ef4444" />
                <ellipse cx="9.2" cy="11.2" rx="1.2" ry="2.2" fill="#fca5a5" opacity="0.65" />
              </svg>
              Apple
            </span>
            <span className="fruit-chip">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M17.5 4.5c.8 4.8-1.8 10.6-7.6 13.4-2.1 1-4.3 1.1-5.9.5 1.8 2.4 6.2 2.8 10.4.6 4.7-2.5 7.1-7.8 5.2-13.5l-2.1-1z" fill="#facc15" stroke="#ca8a04" strokeWidth="1.2" strokeLinejoin="round" />
                <path d="M17.2 4.2l1.8-1.2" stroke="#854d0e" strokeWidth="2" strokeLinecap="round" />
              </svg>
              Banana
            </span>
            <span className="fruit-chip">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle cx="12" cy="13" r="7.5" fill="#f97316" />
                <path d="M12 5.5c1.2-1.8 3.2-2.2 4.5-1.5-.8 1.6-2.5 2.4-4.5 1.5z" fill="#22c55e" />
                <circle cx="9.5" cy="11" r="1.4" fill="#fed7aa" opacity="0.7" />
                <circle cx="15" cy="15" r="0.6" fill="#c2410c" opacity="0.6" />
                <circle cx="13.5" cy="17" r="0.6" fill="#c2410c" opacity="0.6" />
              </svg>
              Orange
            </span>
          </div>

          <div
            className="upload-box"
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleFileChange(e.dataTransfer.files[0]);
            }}
          >
            <Upload size={28} color="#16a34a" style={{ marginBottom: 6 }} />
            <div style={{ fontWeight: 600, fontSize: "0.95rem" }}>
              Click to upload or drag photo here
            </div>
            <div style={{ fontSize: "0.78rem", color: "#5c6b60", marginTop: 3 }}>
              Supports fresh, ripening, or spoiled fruit photos (JPG, PNG, WEBP)
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                handleFileChange(e.target.files[0]);
                e.target.value = "";
              }}
            />
          </div>

          {imageUrl && (
            <div className="preview-grid animate-in">
              <div className="preview-card">
                <button
                  type="button"
                  className="zoom-btn"
                  title="View full size"
                  aria-label="Expand original photo"
                  onClick={() => setLightboxView("original")}
                >
                  <Maximize2 size={15} />
                </button>
                <div className="preview-media-wrap">
                  <img
                    key={imageUrl}
                    ref={imgRef}
                    src={imageUrl}
                    alt="Uploaded fruit"
                    onLoad={runAnalysis}
                    onClick={() => setLightboxView("original")}
                    style={{ cursor: "zoom-in" }}
                  />
                </div>
                <div className="preview-caption">Your Photo (click to zoom)</div>
              </div>

              <div className="preview-card">
                {heatmapUrl && (
                  <button
                    type="button"
                    className="zoom-btn"
                    title="View detection full size"
                    aria-label="Expand detection photo"
                    onClick={() => setLightboxView("detected")}
                  >
                    <Maximize2 size={15} />
                  </button>
                )}
                <div className="preview-media-wrap" style={{ width: "100%" }}>
                  {analyzing ? (
                    <div className="preview-scanning">
                      <FreshnessClockLoader size={46} spinning={true} />
                      <span>Scanning fruit...</span>
                    </div>
                  ) : heatmapUrl ? (
                    <>
                      <img
                        src={heatmapUrl}
                        alt="AI Spot Check & Multi-Fruit Detection"
                        onClick={() => !isMulti && setLightboxView("detected")}
                        style={{ cursor: isMulti ? "default" : "zoom-in" }}
                      />
                      {isMulti &&
                        result.items.map((item, idx) =>
                          item.boxPct ? (
                            <button
                              key={item.index}
                              type="button"
                              className={`fruit-hotspot ${selectedIdx === idx ? "active" : ""}`}
                              title={`Select #${item.index} ${item.fruit} (${item.freshnessScore}%)`}
                              aria-label={`Select #${item.index} ${item.fruit}`}
                              onClick={() => setSelectedIdx(idx)}
                              style={{
                                left: `${item.boxPct.x}%`,
                                top: `${item.boxPct.y}%`,
                                width: `${item.boxPct.w}%`,
                                height: `${item.boxPct.h}%`,
                              }}
                            />
                          ) : null
                        )}
                    </>
                  ) : (
                    <canvas ref={heatmapRef} />
                  )}
                </div>
                <div className="preview-caption">
                  {analyzing
                    ? "Running AI spot & freshness detection..."
                    : isMulti
                    ? `Multi-Fruit Scan (${result.items.length} items — click a fruit or expand)`
                    : activeItem?.freshnessScore >= 80
                    ? "Spot Check (No spoilage detected — clean fruit)"
                    : "Spot Check (red = bruised or aging areas on fruit)"}
                </div>
              </div>
            </div>
          )}

          {/* Storage Place Selector */}
          <div className="storage-box">
            <div className="section-head" style={{ marginBottom: 8 }}>
              <div>
                <h2>2. Where Will You Store It?</h2>
                <p>
                  Food spoils faster in warm rooms and lasts longer in the fridge. Pick a place
                  to update the remaining time live.
                </p>
              </div>
            </div>

            <div className="preset-grid">
              <button
                type="button"
                className={`preset-btn ${storageMode === "fridge" ? "active" : ""}`}
                onClick={() => applyPreset("fridge", 4, 60)}
              >
                <strong>🧊 Fridge (4°C)</strong>
                <span>Lasts the longest</span>
              </button>
              <button
                type="button"
                className={`preset-btn ${storageMode === "ac" ? "active" : ""}`}
                onClick={() => applyPreset("ac", 22, 55)}
              >
                <strong>❄️ AC Room (22°C)</strong>
                <span>Moderate life</span>
              </button>
              <button
                type="button"
                className={`preset-btn ${storageMode === "room" ? "active" : ""}`}
                onClick={() => applyPreset("room", 30, 75)}
              >
                <strong>☀️ Counter (30°C)</strong>
                <span>Spoils fastest</span>
              </button>
            </div>

            <div className="slider-item">
              <label>
                <span>
                  <Thermometer size={14} style={{ verticalAlign: "middle" }} /> Temperature
                </span>
                <strong>{tempC}°C</strong>
              </label>
              <input
                type="range"
                min="0"
                max="40"
                value={tempC}
                onChange={(e) => {
                  setStorageMode("custom");
                  setTempC(Number(e.target.value));
                }}
              />
            </div>

            <div className="slider-item">
              <label>
                <span>
                  <Droplets size={14} style={{ verticalAlign: "middle" }} /> Humidity
                </span>
                <strong>{humidity}%</strong>
              </label>
              <input
                type="range"
                min="30"
                max="95"
                value={humidity}
                onChange={(e) => {
                  setStorageMode("custom");
                  setHumidity(Number(e.target.value));
                }}
              />
            </div>
          </div>
        </section>

        {/* Right Column: Results, Health Alerts & Collapsible Nutrition */}
        <section className={`card ${isSpoiled ? "card-spoiled" : ""}`}>
          <div className="section-head">
            <div>
              <h2>3. Freshness &amp; Health Report</h2>
              <p>Shelf-life countdown, food safety guidance &amp; nutrient breakdown</p>
            </div>
            {shelfLife && !analyzing && (
              <span className={`pill ${statusMeta[shelfLife.status].pill}`}>
                {isMulti ? `#${activeItem.index} • ` : ""}
                {isSpoiled ? "Spoiled" : shelfLife.status === "smoothie" ? "Ripening" : "Fresh"}
              </span>
            )}
          </div>

          {!result || !shelfLife ? (
            <div className="empty-state">
              <div className="fc-loader-wrap" style={{ marginBottom: 12 }}>
                <FreshnessClockLoader size={62} spinning={analyzing} />
              </div>
              <h3>{analyzing ? "Analyzing your photo..." : "Waiting for a fruit photo"}</h3>
              <p>
                {analyzing
                  ? "Detecting fruits, checking freshness score, shelf-life & nutrition..."
                  : "Upload an Apple, Banana, or Orange photo on the left to check its freshness, remaining shelf-life, safety alerts, and nutritional benefits."}
              </p>
            </div>
          ) : (
            <div className="animate-in">
              {/* Multi-Fruit Interactive Selector + Overall Summary (when 2+ fruits are detected) */}
              {isMulti && (() => {
                const freshCount = result.items.filter((i) => i.freshnessScore >= 75).length;
                const soonCount = result.items.filter(
                  (i) => i.freshnessScore >= 40 && i.freshnessScore < 75
                ).length;
                const spoiledCount = result.items.filter((i) => i.freshnessScore < 40).length;
                return (
                  <div className="multi-strip">
                    <div
                      className="multi-strip-title"
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                      }}
                    >
                      <span>
                        Detected {result.items.length} Fruits — Click any item to inspect:
                      </span>
                      <span style={{ display: "inline-flex", gap: 6, flexWrap: "wrap" }}>
                        {freshCount > 0 && (
                          <span className="pill pill-green" style={{ padding: "2px 8px" }}>
                            {freshCount} Fresh
                          </span>
                        )}
                        {soonCount > 0 && (
                          <span className="pill pill-amber" style={{ padding: "2px 8px" }}>
                            {soonCount} Use Soon
                          </span>
                        )}
                        {spoiledCount > 0 && (
                          <span className="pill pill-red" style={{ padding: "2px 8px" }}>
                            {spoiledCount} Spoiled
                          </span>
                        )}
                      </span>
                    </div>
                    <div className="multi-grid">
                    {result.items.map((item, idx) => {
                      const itemStatus =
                        item.freshnessScore >= 75
                          ? "pill-green"
                          : item.freshnessScore >= 40
                          ? "pill-amber"
                          : "pill-red";
                      const itemVerdict =
                        item.freshnessScore >= 75
                          ? "Safe to Eat"
                          : item.freshnessScore >= 40
                          ? "Use Soon"
                          : "Do Not Eat";
                      return (
                        <button
                          key={item.index}
                          type="button"
                          className={`multi-card ${selectedIdx === idx ? "selected" : ""}`}
                          onClick={() => setSelectedIdx(idx)}
                        >
                          <div className="multi-card-head">
                            <span>
                              #{item.index} {item.fruit}
                            </span>
                            <span className={`pill ${itemStatus}`} style={{ padding: "2px 8px" }}>
                              {item.freshnessScore}%
                            </span>
                          </div>
                          <div className="multi-card-sub">{itemVerdict}</div>
                        </button>
                      );
                    })}
                    </div>
                  </div>
                );
              })()}

              {/* Top 3 Key Metric Tiles */}
              <div className="summary-row">
                <div className={`metric-tile ${isSpoiled ? "spoiled-tile" : ""}`}>
                  <div className="m-label">
                    {isMulti ? `Selected Fruit (#${activeItem.index})` : "Identified Fruit"}
                  </div>
                  <div className="m-value">
                    {nutrition.emoji} {activeItem.fruit}
                  </div>
                </div>

                <div className={`metric-tile ${isSpoiled ? "spoiled-tile" : ""}`}>
                  <div className="m-label">Freshness Score</div>
                  <div
                    className="m-value"
                    style={{ color: isSpoiled ? "#dc2626" : "inherit" }}
                  >
                    {activeItem.freshnessScore}%
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${activeItem.freshnessScore}%`,
                        background:
                          activeItem.freshnessScore >= 75
                            ? "#16a34a"
                            : activeItem.freshnessScore >= 40
                            ? "#d97706"
                            : "#dc2626",
                      }}
                    />
                  </div>
                </div>

                <div className={`metric-tile ${isSpoiled ? "spoiled-tile" : ""}`}>
                  <div className="m-label">Time Left ({tempC}°C)</div>
                  <div
                    className="m-value"
                    style={{ color: isSpoiled ? "#dc2626" : "#0284c7" }}
                  >
                    {shelfLife.label}
                  </div>
                </div>
              </div>

              {/* Primary Safety Decision Banner */}
              <div
                className="advice-banner"
                style={{
                  background: statusMeta[shelfLife.status].bg,
                  border: `1px solid ${statusMeta[shelfLife.status].border}`,
                }}
              >
                <div style={{ flexShrink: 0, marginTop: 2 }}>
                  {statusMeta[shelfLife.status].icon}
                </div>
                <div>
                  <strong style={{ display: "block", marginBottom: 3 }}>
                    {statusMeta[shelfLife.status].title}
                  </strong>
                  <p style={{ color: "#374151" }}>{statusMeta[shelfLife.status].desc}</p>
                </div>
              </div>

              {/* Detailed Health Risk Alert (Spoiled), Consume-Soon Note (Ripening), OR Storage Tip (Fresh) */}
              {isSpoiled ? (
                <div
                  className="advice-banner"
                  style={{
                    background: "#fff1f2",
                    border: "1px solid #fecdd3",
                    color: "#9f1239",
                  }}
                >
                  <ShieldAlert size={20} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong style={{ display: "block", marginBottom: 3 }}>
                      Health Risk &amp; Disease Warning
                    </strong>
                    <p>{nutrition.spoilageRisk}</p>
                  </div>
                </div>
              ) : shelfLife.status === "smoothie" ? (
                <div
                  className="advice-banner"
                  style={{
                    background: "#fff7ed",
                    border: "1px solid #fed7aa",
                    color: "#9a3412",
                  }}
                >
                  <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong style={{ display: "block", marginBottom: 2 }}>
                      Preparation &amp; Safety Advice
                    </strong>
                    <p>
                      Aging signs detected — inspect closely, trim away any bruised spots, and use
                      soon in cooked or blended recipes rather than storing long-term.
                    </p>
                  </div>
                </div>
              ) : (
                <div
                  className="advice-banner"
                  style={{
                    background: "#f0f9ff",
                    border: "1px solid #bae6fd",
                    color: "#0c4a6e",
                  }}
                >
                  <Sparkles size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong style={{ display: "block", marginBottom: 2 }}>
                      Best Storage Tip
                    </strong>
                    <p>{nutrition.storageTip}</p>
                  </div>
                </div>
              )}

              {/* Nutrition & Benefits Breakdown — Always Visible */}
              <div className={`nutri-box animate-in ${isSpoiled ? "reference-mode" : ""}`}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
                    <HeartPulse size={17} color={isSpoiled ? "#6b7280" : "#16a34a"} />
                    <h3 style={{ fontSize: "0.95rem" }}>
                      {isSpoiled
                        ? `Reference Nutrition (If this ${activeItem.fruit} were fresh)`
                        : `Nutrition & Health Benefits (per 100g)`}
                    </h3>
                  </div>

                  {isSpoiled ? (
                    <p style={{ fontSize: "0.8rem", color: "#b91c1c", marginBottom: 8 }}>
                      ⚠️ This {activeItem.fruit.toLowerCase()} is spoiled and unsafe to eat. These
                      values only show what nutrients a{" "}
                      <strong>fresh {activeItem.fruit.toLowerCase()}</strong> would normally give
                      you.
                    </p>
                  ) : (
                    <p style={{ fontSize: "0.78rem", color: "#5c6b60" }}>
                      Vitamin C and sugar adjust based on ripeness, along with how each nutrient
                      helps your body.
                    </p>
                  )}

                  <div className="nutri-grid">
                    <div className="nutri-card">
                      <div className="nutri-card-top">
                        <span>
                          <Flame size={14} color="#d97706" /> Calories
                        </span>
                        <strong>{nutrition.calories} kcal</strong>
                      </div>
                      <div className="nutri-role">Natural daily energy source</div>
                    </div>

                    <div className="nutri-card">
                      <div className="nutri-card-top">
                        <span>Carbs / Fiber</span>
                        <strong>
                          {nutrition.carbs} / {nutrition.fiber}
                        </strong>
                      </div>
                      <div className="nutri-role">Supports healthy digestion</div>
                    </div>

                    <div className="nutri-card">
                      <div className="nutri-card-top">
                        <span>Vitamin C</span>
                        <strong style={{ color: isSpoiled ? "#6b7280" : "#15803d" }}>
                          {nutrition.dynamicVitaminC}
                        </strong>
                      </div>
                      <div className="nutri-role">Boosts immunity &amp; skin health</div>
                    </div>

                    <div className="nutri-card">
                      <div className="nutri-card-top">
                        <span>Natural Sugar</span>
                        <strong style={{ color: isSpoiled ? "#6b7280" : "#d97706" }}>
                          {nutrition.dynamicSugar}
                        </strong>
                      </div>
                      <div className="nutri-role">Quick fruit energy (fructose)</div>
                    </div>

                    {nutrition.minerals.map((m) => (
                      <div className="nutri-card" key={m.name}>
                        <div className="nutri-card-top">
                          <span>{m.name}</span>
                          <strong>{m.value}</strong>
                        </div>
                        <div className="nutri-role">{m.role}</div>
                      </div>
                    ))}

                    <div className="nutri-card">
                      <div className="nutri-card-top">
                        <span>Key Vitamins</span>
                        <strong>{nutrition.vitamins.slice(0, 2).join(", ")}</strong>
                      </div>
                      <div className="nutri-role">Essential daily micronutrients</div>
                    </div>
                  </div>

                  {nutrition.sugarAlert && (
                    <div
                      className="advice-banner"
                      style={{
                        marginTop: 12,
                        marginBottom: 0,
                        background: "#fffbeb",
                        border: "1px solid #fde68a",
                        color: "#92400e",
                      }}
                    >
                      <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                      <span>{nutrition.sugarAlert}</span>
                    </div>
                  )}
                </div>
            </div>
          )}
        </section>
      </main>

      {/* Compact Recent Scan History Strip */}
      {history.length > 0 && (
        <section className="card history-card animate-in">
          <div className="section-head" style={{ marginBottom: 10 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <History size={18} color="#16a34a" />
              <h2>Recent Scans</h2>
            </div>
            <button
              type="button"
              className="btn btn-outline"
              onClick={() => setHistory([])}
            >
              <Trash2 size={14} /> Clear
            </button>
          </div>

          <div className="history-list">
            {history.map((item) => (
              <div className="history-item" key={item.id}>
                <img src={item.thumb} alt={item.fruit} className="history-thumb" />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontWeight: 600, fontSize: "0.88rem" }}>
                    {item.fruit} • {item.freshnessScore}%
                  </div>
                  <div style={{ fontSize: "0.75rem", color: "#5c6b60" }}>
                    {item.label} • {item.time}
                  </div>
                </div>
                <span className={`pill ${statusMeta[item.status].pill}`}>
                  {item.status === "discard"
                    ? "Spoiled"
                    : item.status === "smoothie"
                    ? "Soon"
                    : "Fresh"}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
      {/* Fullscreen Image Lightbox Modal */}
      {lightboxView && imageUrl && (
        <div
          className="lightbox-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={() => setLightboxView(null)}
        >
          <div className="lightbox-modal" onClick={(e) => e.stopPropagation()}>
            <div className="lightbox-header">
              <div className="lightbox-tabs">
                <button
                  type="button"
                  className={`lightbox-tab ${lightboxView === "original" ? "active" : ""}`}
                  onClick={() => setLightboxView("original")}
                >
                  Original Photo
                </button>
                {heatmapUrl && (
                  <button
                    type="button"
                    className={`lightbox-tab ${lightboxView === "detected" ? "active" : ""}`}
                    onClick={() => setLightboxView("detected")}
                  >
                    {isMulti ? `AI Detection (${result.items.length} Fruits)` : "AI Spot Check"}
                  </button>
                )}
              </div>

              <button
                type="button"
                className="btn btn-outline"
                onClick={() => setLightboxView(null)}
                aria-label="Close preview"
              >
                <X size={16} /> Close
              </button>
            </div>

            <div className="lightbox-body">
              <div className="preview-media-wrap">
                <img
                  src={lightboxView === "detected" && heatmapUrl ? heatmapUrl : imageUrl}
                  alt={lightboxView === "detected" ? "AI Detection View" : "Original Fruit Photo"}
                />
                {lightboxView === "detected" &&
                  isMulti &&
                  result.items.map((item, idx) =>
                    item.boxPct ? (
                      <button
                        key={item.index}
                        type="button"
                        className={`fruit-hotspot ${selectedIdx === idx ? "active" : ""}`}
                        title={`#${item.index} ${item.fruit} — ${item.freshnessScore}%`}
                        onClick={() => setSelectedIdx(idx)}
                        style={{
                          left: `${item.boxPct.x}%`,
                          top: `${item.boxPct.y}%`,
                          width: `${item.boxPct.w}%`,
                          height: `${item.boxPct.h}%`,
                        }}
                      />
                    ) : null
                  )}
              </div>
            </div>

            {activeItem && shelfLife && (
              <div className="lightbox-footer">
                <div>
                  <strong>
                    {isMulti ? `#${activeItem.index} ` : ""}
                    {nutrition?.emoji} {activeItem.fruit}
                  </strong>{" "}
                  — Freshness: <strong>{activeItem.freshnessScore}%</strong> • Time Left (
                  {tempC}°C): <strong>{shelfLife.label}</strong>
                </div>
                <span className={`pill ${statusMeta[shelfLife.status].pill}`}>
                  {statusMeta[shelfLife.status].title}
                </span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

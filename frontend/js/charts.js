/* Chart.js chart factory and configuration for the dashboard. */

// ── Global Chart.js Defaults ──────────────────────────────────
Chart.defaults.color = "#90a4ae";
Chart.defaults.borderColor = "rgba(255,255,255,0.06)";
Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.font.size = 12;
Chart.defaults.plugins.legend.labels.usePointStyle = true;
Chart.defaults.plugins.legend.labels.pointStyleWidth = 12;
Chart.defaults.animation.duration = 700;

const COLORS = {
    gold: "#ffd700",
    goldDim: "rgba(255,215,0,0.15)",
    silver: "#c0c0c0",
    silverDim: "rgba(192,192,192,0.15)",
    arima: "#ff6b6b",
    arimaDim: "rgba(255,107,107,0.10)",
    xgboost: "#448aff",
    xgboostDim: "rgba(68,138,255,0.10)",
    prophet: "#1de9b6",
    prophetDim: "rgba(29,233,182,0.10)",
    sma50: "#b388ff",
    sma200: "#ff80ab",
    bbFill: "rgba(255,215,0,0.06)",
    ci80: 0.15,
    ci95: 0.07,
    ratio: "#ffc107",
    ratioDim: "rgba(255,193,7,0.10)",
    green: "#00e676",
    red: "#ff1744",
};

// Chart instances (so we can destroy and rebuild)
const charts = {};

function _destroyChart(id) {
    if (charts[id]) { charts[id].destroy(); delete charts[id]; }
}

// ── Utility: thin out labels for readability ──────────────────
function _thinLabels(labels, maxLabels = 12) {
    const step = Math.max(1, Math.floor(labels.length / maxLabels));
    return labels.map((l, i) => i % step === 0 ? l : "");
}

// ═══════════════════════════════════════════════════════════════
// Price History Chart
// ═══════════════════════════════════════════════════════════════
function renderPriceChart(data, metal = "gold") {
    _destroyChart("priceChart");
    const ctx = document.getElementById("priceChart").getContext("2d");
    const accent = metal === "gold" ? COLORS.gold : COLORS.silver;
    const accentDim = metal === "gold" ? COLORS.goldDim : COLORS.silverDim;
    const labels = data.dates;

    const datasets = [
        {
            label: `${metal.charAt(0).toUpperCase() + metal.slice(1)} Close`,
            data: data.close, borderColor: accent, backgroundColor: accentDim,
            borderWidth: 2, pointRadius: 0, fill: false, tension: 0.1, order: 1,
        },
    ];

    if (data.sma_50) {
        datasets.push({
            label: "SMA 50", data: data.sma_50, borderColor: COLORS.sma50,
            borderWidth: 1.2, pointRadius: 0, borderDash: [5, 3], fill: false, order: 2,
        });
    }
    if (data.sma_200) {
        datasets.push({
            label: "SMA 200", data: data.sma_200, borderColor: COLORS.sma200,
            borderWidth: 1.2, pointRadius: 0, borderDash: [8, 4], fill: false, order: 3,
        });
    }
    if (data.bb_upper && data.bb_lower) {
        datasets.push({
            label: "Bollinger Upper", data: data.bb_upper, borderColor: "rgba(255,215,0,0.2)",
            borderWidth: 1, pointRadius: 0, fill: false, order: 4,
        });
        datasets.push({
            label: "Bollinger Lower", data: data.bb_lower, borderColor: "rgba(255,215,0,0.2)",
            borderWidth: 1, pointRadius: 0,
            fill: { target: datasets.length - 1, above: COLORS.bbFill, below: COLORS.bbFill },
            order: 5,
        });
    }

    charts["priceChart"] = new Chart(ctx, {
        type: "line",
        data: { labels: _thinLabels(labels, 15), datasets },
        options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { position: "top", align: "end" },
                tooltip: {
                    backgroundColor: "rgba(12,18,33,0.95)", titleColor: accent,
                    bodyFont: { family: "'JetBrains Mono'" },
                    callbacks: {
                        label: ctx => `${ctx.dataset.label}: $${ctx.parsed.y?.toFixed(2) ?? "—"}`,
                    },
                },
            },
            scales: {
                x: { grid: { display: false }, ticks: { maxRotation: 0 } },
                y: {
                    grid: { color: "rgba(255,255,255,0.04)" },
                    ticks: { callback: v => "$" + v.toLocaleString() },
                },
            },
        },
    });
}

// ═══════════════════════════════════════════════════════════════
// Forecast Chart (7-day or 30-day)
// ═══════════════════════════════════════════════════════════════
function renderForecastChart(canvasId, forecastData, metal = "gold") {
    _destroyChart(canvasId);
    const ctx = document.getElementById(canvasId).getContext("2d");
    const datasets = [];

    const modelColors = { arima: COLORS.arima, xgboost: COLORS.xgboost, prophet: COLORS.prophet };
    const modelDims = { arima: COLORS.arimaDim, xgboost: COLORS.xgboostDim, prophet: COLORS.prophetDim };

    let allDates = [];

    for (const [model, fc] of Object.entries(forecastData)) {
        const color = modelColors[model] || "#ffffff";
        const dim = modelDims[model] || "rgba(255,255,255,0.1)";
        if (fc.dates && fc.dates.length > allDates.length) allDates = fc.dates;

        // Main forecast line
        datasets.push({
            label: model.toUpperCase(),
            data: fc.forecast,
            borderColor: color, borderWidth: 2.5,
            pointRadius: 3, pointBackgroundColor: color,
            fill: false, tension: 0.2, order: 1,
        });

        // 95% CI band
        if (fc.ci_95_upper && fc.ci_95_lower) {
            datasets.push({
                label: `${model} 95% CI`,
                data: fc.ci_95_upper,
                borderColor: "transparent", pointRadius: 0, fill: false,
                hidden: false, order: 3,
            });
            datasets.push({
                label: `_${model}_95_lower`,
                data: fc.ci_95_lower,
                borderColor: "transparent", pointRadius: 0,
                backgroundColor: color.replace(")", ",0.07)").replace("rgb", "rgba"),
                fill: { target: datasets.length - 1, above: `${color}11`, below: `${color}11` },
                order: 4,
            });
        }

        // 80% CI band
        if (fc.ci_80_upper && fc.ci_80_lower) {
            datasets.push({
                label: `_${model}_80_upper`,
                data: fc.ci_80_upper,
                borderColor: "transparent", pointRadius: 0, fill: false, order: 3,
            });
            datasets.push({
                label: `_${model}_80_lower`,
                data: fc.ci_80_lower,
                borderColor: "transparent", pointRadius: 0,
                backgroundColor: `${color}22`,
                fill: { target: datasets.length - 1 },
                order: 4,
            });
        }
    }

    charts[canvasId] = new Chart(ctx, {
        type: "line",
        data: { labels: allDates, datasets },
        options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: {
                    position: "top",
                    labels: {
                        filter: item => !item.text.startsWith("_"),
                    },
                },
                tooltip: {
                    backgroundColor: "rgba(12,18,33,0.95)",
                    bodyFont: { family: "'JetBrains Mono'" },
                    filter: item => !item.dataset.label.startsWith("_"),
                    callbacks: {
                        label: ctx => `${ctx.dataset.label}: $${ctx.parsed.y?.toFixed(2) ?? "—"}`,
                    },
                },
            },
            scales: {
                x: { grid: { display: false }, ticks: { maxRotation: 0 } },
                y: {
                    grid: { color: "rgba(255,255,255,0.04)" },
                    ticks: { callback: v => "$" + v.toLocaleString() },
                },
            },
        },
    });
}

// ═══════════════════════════════════════════════════════════════
// Model Comparison Bar Chart
// ═══════════════════════════════════════════════════════════════
function renderModelCompareChart(metrics) {
    _destroyChart("modelCompareChart");
    const ctx = document.getElementById("modelCompareChart").getContext("2d");
    const models = Object.keys(metrics);
    const modelColors = { ARIMA: COLORS.arima, XGBoost: COLORS.xgboost, Prophet: COLORS.prophet };

    charts["modelCompareChart"] = new Chart(ctx, {
        type: "bar",
        data: {
            labels: models,
            datasets: [
                {
                    label: "MAE ($)",
                    data: models.map(m => metrics[m].mae),
                    backgroundColor: models.map(m => modelColors[m] || "#888"),
                    borderRadius: 6, barPercentage: 0.5,
                },
                {
                    label: "RMSE ($)",
                    data: models.map(m => metrics[m].rmse),
                    backgroundColor: models.map(m => (modelColors[m] || "#888") + "88"),
                    borderRadius: 6, barPercentage: 0.5,
                },
            ],
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { position: "top", align: "end" },
                tooltip: { bodyFont: { family: "'JetBrains Mono'" } },
            },
            scales: {
                x: { grid: { display: false } },
                y: { grid: { color: "rgba(255,255,255,0.04)" }, beginAtZero: true },
            },
        },
    });
}

// ═══════════════════════════════════════════════════════════════
// Gold/Silver Ratio Chart
// ═══════════════════════════════════════════════════════════════
function renderRatioChart(data) {
    _destroyChart("ratioChart");
    const ctx = document.getElementById("ratioChart").getContext("2d");

    charts["ratioChart"] = new Chart(ctx, {
        type: "line",
        data: {
            labels: _thinLabels(data.dates, 12),
            datasets: [{
                label: "Gold/Silver Ratio",
                data: data.ratio,
                borderColor: COLORS.ratio, backgroundColor: COLORS.ratioDim,
                borderWidth: 2, pointRadius: 0, fill: true, tension: 0.2,
            }],
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { grid: { display: false }, ticks: { maxRotation: 0 } },
                y: { grid: { color: "rgba(255,255,255,0.04)" } },
            },
        },
    });
}

// ═══════════════════════════════════════════════════════════════
// Feature Importance Horizontal Bar
// ═══════════════════════════════════════════════════════════════
function renderImportanceChart(importanceDict) {
    _destroyChart("importanceChart");
    const ctx = document.getElementById("importanceChart").getContext("2d");
    const sorted = Object.entries(importanceDict).sort((a, b) => b[1] - a[1]).slice(0, 12);
    const labels = sorted.map(([k]) => k.replace("gold_close_", "").replace("silver_close_", ""));
    const values = sorted.map(([, v]) => v);

    charts["importanceChart"] = new Chart(ctx, {
        type: "bar",
        data: {
            labels,
            datasets: [{
                data: values,
                backgroundColor: COLORS.xgboost + "66",
                borderColor: COLORS.xgboost,
                borderWidth: 1, borderRadius: 4,
            }],
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            indexAxis: "y",
            plugins: { legend: { display: false } },
            scales: {
                x: { grid: { color: "rgba(255,255,255,0.04)" }, beginAtZero: true },
                y: {
                    grid: { display: false },
                    ticks: { font: { family: "'JetBrains Mono'", size: 10 } },
                },
            },
        },
    });
}

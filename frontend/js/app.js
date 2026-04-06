/* Main application controller for the dashboard. */

(function () {
    "use strict";

    let currentMetal = "gold";
    let currentPeriod = "5y";

    // ── DOM refs ──────────────────────────────────────────────
    const $overlay = document.getElementById("loadingOverlay");
    const $status = document.getElementById("loadingStatus");
    const $dashboard = document.getElementById("dashboard");
    const $priceHero = document.getElementById("priceHero");
    const $priceLabel = document.getElementById("priceLabel");
    const $priceValue = document.getElementById("priceValue");
    const $priceChange = document.getElementById("priceChange");
    const $metaOpen = document.getElementById("metaOpen");
    const $metaHigh = document.getElementById("metaHigh");
    const $metaLow = document.getElementById("metaLow");
    const $metaVolume = document.getElementById("metaVolume");
    const $lastUpdated = document.getElementById("lastUpdated");
    const $refreshBtn = document.getElementById("refreshBtn");
    const $modelBody = document.getElementById("modelTableBody");
    const $indicatorGrid = document.getElementById("indicatorGrid");
    const $currentRatio = document.getElementById("currentRatio");
    const $bestModel7 = document.getElementById("bestModel7");
    const $bestModel30 = document.getElementById("bestModel30");

    // ── Helpers ───────────────────────────────────────────────
    const fmt = (v) => v != null ? "$" + Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : "—";
    const fmtVol = (v) => v != null ? Number(v).toLocaleString() : "—";
    const fmtPct = (v) => v != null ? (v >= 0 ? "+" : "") + v.toFixed(2) + "%" : "—";

    function showLoading(msg) {
        $overlay.classList.remove("hidden");
        $status.textContent = msg || "Loading...";
    }
    function hideLoading() {
        $overlay.classList.add("hidden");
        $dashboard.style.display = "";
    }

    // ── Data loaders ─────────────────────────────────────────
    async function loadPrices() {
        $status.textContent = "Fetching price data...";
        const data = await api.fetchPrices(currentMetal, currentPeriod);

        // Update hero card
        const label = currentMetal === "gold" ? "Gold" : "Silver";
        $priceLabel.textContent = `${label} Price (USD)`;
        $priceValue.textContent = fmt(data.current_price);
        $priceHero.className = `card price-hero ${currentMetal === "silver" ? "silver-mode" : ""}`;

        const changeStr = `${data.price_change >= 0 ? "▲" : "▼"} ${fmt(Math.abs(data.price_change))} (${fmtPct(data.price_change_pct)})`;
        $priceChange.textContent = changeStr;
        $priceChange.className = `price-change ${data.price_change >= 0 ? "positive" : "negative"}`;

        // Meta
        const last = data.close.length - 1;
        $metaOpen.textContent = fmt(data.open[last]);
        $metaHigh.textContent = fmt(data.high[last]);
        $metaLow.textContent = fmt(data.low[last]);
        $metaVolume.textContent = fmtVol(data.volume[last]);

        // Chart
        renderPriceChart(data, currentMetal);
    }

    async function loadForecasts() {
        $status.textContent = "Training models & generating forecasts...";
        const fc = await api.fetchForecast(currentMetal);

        // 7-day chart
        if (fc.forecasts_7d && Object.keys(fc.forecasts_7d).length) {
            renderForecastChart("forecast7Chart", fc.forecasts_7d, currentMetal);
            const models = Object.keys(fc.forecasts_7d);
            $bestModel7.textContent = models.includes("xgboost") ? "XGBoost" : models[0];
        }

        // 30-day chart
        if (fc.forecasts_30d && Object.keys(fc.forecasts_30d).length) {
            renderForecastChart("forecast30Chart", fc.forecasts_30d, currentMetal);
            const models = Object.keys(fc.forecasts_30d);
            $bestModel30.textContent = models.includes("xgboost") ? "XGBoost" : models[0];
        }
    }

    async function loadModelComparison() {
        $status.textContent = "Evaluating models...";
        const data = await api.fetchModelComparison(currentMetal);

        // Table
        if (data.comparison) {
            const comp = data.comparison;
            const ranked = data.ranking || [];
            let html = "";
            ranked.forEach(([name, metrics], i) => {
                const rank = i + 1;
                const isBest = rank === 1;
                html += `<tr class="${isBest ? 'best-model' : ''}">
                    <td>${name}</td>
                    <td>${metrics.mae.toFixed(2)}</td>
                    <td>${metrics.rmse.toFixed(2)}</td>
                    <td>${metrics.mape.toFixed(4)}</td>
                    <td><span class="rank-badge rank-${rank}">${rank}</span></td>
                </tr>`;
            });
            $modelBody.innerHTML = html || '<tr><td colspan="5" class="muted">No data</td></tr>';

            // Chart
            renderModelCompareChart(comp);
        }
    }

    async function loadMacro() {
        const data = await api.fetchMacro();
        let html = "";
        const order = ["dxy", "wti", "brent", "cpi", "fed_rate", "treasury", "sentiment"];
        for (const key of order) {
            const ind = data[key];
            if (!ind) continue;
            const trend = ind.trend || "flat";
            const arrow = trend === "up" ? "▲" : trend === "down" ? "▼" : "→";
            const changeClass = trend === "bullish" ? "bullish" : trend === "bearish" ? "bearish" : trend;
            const displayChange = key === "sentiment"
                ? `${arrow} ${trend.charAt(0).toUpperCase() + trend.slice(1)}`
                : `${arrow} ${ind.change >= 0 ? "+" : ""}${ind.change}`;

            html += `<div class="indicator">
                <div class="indicator-label">${ind.label}</div>
                <div class="indicator-value">${key === "cpi" ? ind.value.toFixed(1) : ind.value}</div>
                <div class="indicator-change ${changeClass}">${displayChange}</div>
            </div>`;
        }
        $indicatorGrid.innerHTML = html;
    }

    async function loadRatio() {
        const data = await api.fetchRatio(currentPeriod);
        renderRatioChart(data);
        if (data.ratio && data.ratio.length) {
            $currentRatio.textContent = data.ratio[data.ratio.length - 1].toFixed(1) + ":1";
        }
    }

    async function loadFeatures() {
        const data = await api.fetchFeatures(currentMetal);
        if (data && Object.keys(data).length) {
            renderImportanceChart(data);
        }
    }

    // ── Master load ──────────────────────────────────────────
    async function loadAll() {
        showLoading("Initializing data pipeline...");
        try {
            await loadPrices();
            await loadForecasts();
            await Promise.all([loadModelComparison(), loadMacro(), loadRatio(), loadFeatures()]);
            $lastUpdated.textContent = new Date().toLocaleString();
        } catch (err) {
            console.error("Load error:", err);
            $status.textContent = "Error: " + err.message;
            setTimeout(hideLoading, 3000);
            return;
        }
        hideLoading();
    }

    // ── Event listeners ──────────────────────────────────────
    // Metal toggle
    document.querySelectorAll(".toggle-btn").forEach(btn => {
        btn.addEventListener("click", async () => {
            if (btn.dataset.metal === currentMetal) return;
            currentMetal = btn.dataset.metal;
            document.querySelectorAll(".toggle-btn").forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            showLoading(`Switching to ${currentMetal}...`);
            try { await loadAll(); } catch (e) { console.error(e); }
        });
    });

    // Timeframe buttons
    document.querySelectorAll(".timeframe-btns button").forEach(btn => {
        btn.addEventListener("click", async () => {
            currentPeriod = btn.dataset.period;
            document.querySelectorAll(".timeframe-btns button").forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            await loadPrices();
            await loadRatio();
        });
    });

    // Refresh button
    $refreshBtn.addEventListener("click", async () => {
        $refreshBtn.classList.add("spinning");
        try {
            await api.refresh();
            await loadAll();
        } catch (e) { console.error(e); }
        $refreshBtn.classList.remove("spinning");
    });

    // ── Init ─────────────────────────────────────────────────
    loadAll();
})();

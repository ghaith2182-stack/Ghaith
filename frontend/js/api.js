/* API client for the Precious Metals Forecast backend. */
const API_BASE = window.location.origin;

const api = {
    async fetchPrices(metal = "gold", period = "5y") {
        const res = await fetch(`${API_BASE}/api/prices?metal=${metal}&period=${period}`);
        if (!res.ok) throw new Error(`Prices API error: ${res.status}`);
        return res.json();
    },

    async fetchForecast(metal = "gold") {
        const res = await fetch(`${API_BASE}/api/forecast/${metal}`);
        if (!res.ok) throw new Error(`Forecast API error: ${res.status}`);
        return res.json();
    },

    async fetchModelComparison(metal = "gold") {
        const res = await fetch(`${API_BASE}/api/models/compare?metal=${metal}`);
        if (!res.ok) throw new Error(`Models API error: ${res.status}`);
        return res.json();
    },

    async fetchMacro() {
        const res = await fetch(`${API_BASE}/api/macro`);
        if (!res.ok) throw new Error(`Macro API error: ${res.status}`);
        return res.json();
    },

    async fetchFeatures(metal = "gold") {
        const res = await fetch(`${API_BASE}/api/features?metal=${metal}`);
        if (!res.ok) throw new Error(`Features API error: ${res.status}`);
        return res.json();
    },

    async fetchRatio(period = "5y") {
        const res = await fetch(`${API_BASE}/api/ratio?period=${period}`);
        if (!res.ok) throw new Error(`Ratio API error: ${res.status}`);
        return res.json();
    },

    async refresh() {
        const res = await fetch(`${API_BASE}/api/refresh`);
        if (!res.ok) throw new Error(`Refresh API error: ${res.status}`);
        return res.json();
    },
};

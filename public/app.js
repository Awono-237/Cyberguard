const REAL_METRICS = {
  cicids: [
    { model: "CNN-LSTM seul", acc: 99.65, prec: 99.64, rec: 99.65, f1: 99.64, far: 0.19, fnr: 1.28, auc: 0.9954 },
    { model: "Règles expertes seules", acc: 50.40, prec: 85.85, rec: 50.40, f1: 60.45, far: 53.51, fnr: 18.92, auc: 0.6173 },
    { model: "Fusion fixe (α = 0,5)", acc: 99.36, prec: 99.50, rec: 99.36, f1: 99.41, far: 0.46, fnr: 1.41, auc: 0.9643 },
    { model: "Hybride (CNN-LSTM + Règles)", acc: 99.65, prec: 99.64, rec: 99.65, f1: 99.64, far: 0.19, fnr: 1.27, auc: 0.9798 },
    { model: "Baseline Random Forest", acc: 99.82, prec: 99.84, rec: 99.82, f1: 99.83, far: 0.09, fnr: 0.60, auc: 0.9981 }
  ],
  unsw: [
    { model: "CNN-LSTM seul", acc: 82.54, prec: 82.30, rec: 82.54, f1: 82.08, far: 3.70, fnr: 1.97, auc: 0.9577 },
    { model: "Règles expertes seules", acc: 47.58, prec: 37.18, rec: 47.58, f1: 41.24, far: 27.87, fnr: 52.75, auc: 0.5610 },
    { model: "Fusion fixe (α = 0,5)", acc: 66.72, prec: 65.29, rec: 66.72, f1: 59.96, far: 3.39, fnr: 43.88, auc: 0.9274 },
    { model: "Hybride (CNN-LSTM + Règles)", acc: 82.25, prec: 81.61, rec: 82.25, f1: 81.61, far: 3.58, fnr: 3.61, auc: 0.9481 },
    { model: "Baseline Random Forest", acc: 80.97, prec: 82.16, rec: 80.97, f1: 81.24, far: 7.86, fnr: 10.45, auc: 0.9670 }
  ]
};

const STORAGE_URL_KEY = "cyberguard_supabase_url";
const STORAGE_ANON_KEY = "cyberguard_supabase_key";

let mode = "unconfigured"; // "proxy" | "browser" | "unconfigured"
let currentAlerts = [];
let currentRuns = [];

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function getBrowserCreds() {
  const url = (localStorage.getItem(STORAGE_URL_KEY) || "").trim().replace(/\/+$/, "");
  const key = (localStorage.getItem(STORAGE_ANON_KEY) || "").trim();
  if (url.startsWith("https://") && url.includes(".supabase.co") && key.length > 10) {
    return { url, key };
  }
  return null;
}

function setStatusPill(type, text) {
  const pill = document.getElementById("supabase-pill");
  if (!pill) return;
  pill.className = `pill ${type}`;
  pill.textContent = text;
}

async function fetchTable(table, limit = 100) {
  if (mode === "proxy") {
    const resp = await fetch(`/api/supabase?table=${encodeURIComponent(table)}&limit=${limit}`);
    const data = await resp.json();
    if (!resp.ok || data.error) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data.rows || [];
  }

  const creds = getBrowserCreds();
  if (!creds) return [];
  const orderCol = table === "alerts" ? "last_seen.desc" : "id.desc";
  const resp = await fetch(
    `${creds.url}/rest/v1/${table}?select=*&order=${encodeURIComponent(orderCol)}&limit=${limit}`,
    {
      headers: {
        apikey: creds.key,
        Authorization: `Bearer ${creds.key}`,
        Accept: "application/json"
      }
    }
  );
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`Supabase HTTP ${resp.status}: ${txt.slice(0, 160)}`);
  }
  return await resp.json();
}

async function updateAlertStatus(alertId, status) {
  if (mode === "proxy") {
    const resp = await fetch("/api/supabase", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ alert_id: alertId, status })
    });
    if (!resp.ok) throw new Error("Échec mise à jour statut");
    return;
  }

  const creds = getBrowserCreds();
  if (!creds) return;
  const resp = await fetch(
    `${creds.url}/rest/v1/alerts?alert_id=eq.${encodeURIComponent(alertId)}`,
    {
      method: "PATCH",
      headers: {
        apikey: creds.key,
        Authorization: `Bearer ${creds.key}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ status })
    }
  );
  if (!resp.ok) throw new Error(`Échec PATCH HTTP ${resp.status}`);
}

function renderKpis(alerts, runs) {
  const openCount = alerts.filter((a) => a.status === "OPEN").length;
  const criticalHigh = alerts.filter(
    (a) => a.severity === "CRITICAL" || a.severity === "HIGH"
  ).length;

  document.getElementById("kpi-total-alerts").textContent = String(alerts.length);
  document.getElementById("kpi-open-alerts").textContent = String(openCount);
  document.getElementById("kpi-critical-alerts").textContent = String(criticalHigh);
  document.getElementById("kpi-runs").textContent = String(runs.length);
}

function populateOriginFilter(alerts) {
  const select = document.getElementById("filter-origin");
  if (!select) return;
  const previous = select.value || "ALL";
  const origins = Array.from(
    new Set(alerts.map((a) => String(a.origin || "").trim()).filter(Boolean))
  ).sort();
  select.innerHTML = `<option value="ALL">Toutes origines</option>` +
    origins.map((o) => `<option value="${escapeHtml(o)}">${escapeHtml(o)}</option>`).join("");
  if (origins.includes(previous)) {
    select.value = previous;
  }
}

function formatDeviceEndpoint(alertRow) {
  const src = alertRow.src_ip ? String(alertRow.src_ip) : "";
  const dst = alertRow.dst_ip ? String(alertRow.dst_ip) : "";
  const port = alertRow.dst_port !== null && alertRow.dst_port !== undefined ? `:${alertRow.dst_port}` : "";
  const ep = alertRow.endpoint ? ` (${alertRow.endpoint})` : "";
  if (src && dst) return `${src} -> ${dst}${port}${ep}`;
  if (src) return `${src}${ep}`;
  if (dst) return `${dst}${port}${ep}`;
  return alertRow.endpoint ? String(alertRow.endpoint) : "Capteur réseau";
}

function renderAlertsTable() {
  const tbody = document.getElementById("alerts-tbody");
  const filterOrigin = document.getElementById("filter-origin").value;
  const filterSev = document.getElementById("filter-severity").value;
  const filterStatus = document.getElementById("filter-status").value;

  const filtered = currentAlerts.filter((a) => {
    if (filterOrigin !== "ALL" && String(a.origin || "") !== filterOrigin) return false;
    if (filterSev !== "ALL" && a.severity !== filterSev) return false;
    if (filterStatus !== "ALL" && a.status !== filterStatus) return false;
    return true;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" class="muted">Aucune alerte trouvée pour les filtres actuels.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .slice(0, 60)
    .map((a) => {
      const conf = Number(a.confidence || 0).toFixed(2);
      const rule = a.rule_id ? ` · ${escapeHtml(a.rule_id)}` : "";
      const sev = escapeHtml(a.severity || "MEDIUM");
      const mitre = escapeHtml(a.mitre_technique_id || "—");
      const st = escapeHtml(a.status || "OPEN");
      const id = escapeHtml(a.alert_id || "");
      const origin = escapeHtml(a.origin || "NETWORK");
      const device = escapeHtml(formatDeviceEndpoint(a));
      const occ = Number(a.occurrence_count || 1);
      const seen = escapeHtml(String(a.last_seen || a.timestamp || "").slice(0, 19).replace("T", " "));
      return `
        <tr>
          <td class="mono">${id}</td>
          <td><span class="pill info" style="padding:0.15rem 0.5rem; font-size:0.75rem;">${origin}</span></td>
          <td class="mono">${device}</td>
          <td>${escapeHtml(a.attack_type || "")}</td>
          <td><span class="badge sev-${sev}">${sev}</span></td>
          <td class="mono">${conf}${rule}</td>
          <td class="mono">${mitre}</td>
          <td class="mono">${seen} (x${occ})</td>
          <td>
            <select class="status-select" data-alert-id="${id}" aria-label="Statut ${id}">
              ${["OPEN", "ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE"]
                .map((opt) => `<option value="${opt}" ${st === opt ? "selected" : ""}>${opt}</option>`)
                .join("")}
            </select>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".status-select").forEach((sel) => {
    sel.addEventListener("change", async (e) => {
      const alertId = e.target.getAttribute("data-alert-id");
      const newStatus = e.target.value;
      try {
        await updateAlertStatus(alertId, newStatus);
        const found = currentAlerts.find((x) => x.alert_id === alertId);
        if (found) found.status = newStatus;
        renderKpis(currentAlerts, currentRuns);
      } catch (err) {
        alert(String(err.message || err));
      }
    });
  });
}

function renderRunsTable(runs) {
  const tbody = document.getElementById("runs-tbody");
  if (!runs.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">Aucune exécution enregistrée dans Supabase.</td></tr>`;
    return;
  }
  tbody.innerHTML = runs
    .slice(0, 20)
    .map(
      (r) => `
      <tr>
        <td class="mono">${escapeHtml(String(r.timestamp || "").slice(0, 19).replace("T", " "))}</td>
        <td>${escapeHtml(r.origin || "")}</td>
        <td>${escapeHtml(r.source_name || "")}</td>
        <td class="mono">${escapeHtml(r.events_count)} / ${escapeHtml(r.detections_count)}</td>
        <td class="mono">${escapeHtml(r.engine_used || "")}</td>
      </tr>
    `
    )
    .join("");
}

function renderMetricsTable(datasetKey, targetId) {
  const rows = REAL_METRICS[datasetKey] || [];
  const tbody = document.getElementById(targetId);
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><strong>${escapeHtml(r.model)}</strong></td>
        <td class="mono">${r.acc.toFixed(2)}%</td>
        <td class="mono">${r.f1.toFixed(2)}%</td>
        <td class="mono">${r.far.toFixed(2)}%</td>
        <td class="mono">${r.fnr.toFixed(2)}%</td>
        <td class="mono">${r.auc.toFixed(4)}</td>
      </tr>
    `
    )
    .join("");
}

function renderBarComparisonSvg(containerId, title, rows, metricKey, suffix = "%") {
  const el = document.getElementById(containerId);
  if (!el) return;
  const maxVal = Math.max(...rows.map((r) => r[metricKey]), 1);
  const barHeight = 26;
  const gap = 14;
  const topPad = 34;
  const labelWidth = 205;
  const chartWidth = 310;
  const height = topPad + rows.length * (barHeight + gap) + 12;
  const colors = ["#38bdf8", "#f59e0b", "#a78bfa", "#10b981", "#64748b"];

  const bars = rows
    .map((r, i) => {
      const y = topPad + i * (barHeight + gap);
      const w = Math.max(4, (r[metricKey] / maxVal) * chartWidth);
      const color = colors[i % colors.length];
      return `
        <text x="4" y="${y + 17}" fill="#cbd5e1" font-size="12" font-family="Inter, sans-serif">${escapeHtml(r.model)}</text>
        <rect x="${labelWidth}" y="${y}" width="${chartWidth}" height="${barHeight}" rx="6" fill="#0b1222" stroke="#1e2d4a" />
        <rect x="${labelWidth}" y="${y}" width="${w.toFixed(1)}" height="${barHeight}" rx="6" fill="${color}" />
        <text x="${labelWidth + chartWidth + 10}" y="${y + 17}" fill="#f8fafc" font-size="12" font-weight="700" font-family="monospace">${r[metricKey].toFixed(2)}${suffix}</text>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg class="svg-chart" viewBox="0 0 600 ${height}" role="img" aria-label="${escapeHtml(title)}">
      <text x="4" y="20" fill="#f8fafc" font-size="14" font-weight="700" font-family="Inter, sans-serif">${escapeHtml(title)}</text>
      ${bars}
    </svg>
  `;
}

async function refreshLiveSupabase() {
  const errBox = document.getElementById("supabase-error");
  errBox.style.display = "none";
  try {
    const [alerts, runs] = await Promise.all([
      fetchTable("alerts", 120),
      fetchTable("analysis_runs", 30)
    ]);
    currentAlerts = Array.isArray(alerts) ? alerts : [];
    currentRuns = Array.isArray(runs) ? runs : [];
    populateOriginFilter(currentAlerts);
    renderKpis(currentAlerts, currentRuns);
    renderAlertsTable();
    renderRunsTable(currentRuns);
  } catch (err) {
    errBox.textContent = `Impossible de lire Supabase : ${err.message}`;
    errBox.style.display = "block";
  }
}

async function initConnection() {
  const configCard = document.getElementById("browser-supabase-card");
  try {
    const resp = await fetch("/api/supabase?action=status");
    if (resp.ok) {
      const info = await resp.json();
      if (info.configured) {
        mode = "proxy";
        configCard.style.display = "none";
        setStatusPill("ok", "Supabase connecté (Vercel Proxy)");
        await refreshLiveSupabase();
        return;
      }
    }
  } catch {
    // Fallback vers mode navigateur si ouverture statique locale
  }

  const browserCreds = getBrowserCreds();
  if (browserCreds) {
    mode = "browser";
    document.getElementById("sb-url-input").value = browserCreds.url;
    document.getElementById("sb-key-input").value = browserCreds.key;
    setStatusPill("ok", "Supabase connecté (Navigateur)");
    await refreshLiveSupabase();
  } else {
    mode = "unconfigured";
    setStatusPill("warn", "Supabase : configuration requise");
  }
}

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      buttons.forEach((b) => b.classList.toggle("active", b === btn));
      panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  renderMetricsTable("cicids", "cicids-metrics-tbody");
  renderMetricsTable("unsw", "unsw-metrics-tbody");
  renderBarComparisonSvg("chart-cicids-acc", "CICIDS2017 Réel — Exactitude (%)", REAL_METRICS.cicids, "acc");
  renderBarComparisonSvg("chart-unsw-far", "UNSW-NB15 Réel — Taux de faux positifs FAR (%)", REAL_METRICS.unsw, "far");

  document.getElementById("filter-origin").addEventListener("change", renderAlertsTable);
  document.getElementById("filter-severity").addEventListener("change", renderAlertsTable);
  document.getElementById("filter-status").addEventListener("change", renderAlertsTable);
  document.getElementById("refresh-btn").addEventListener("click", refreshLiveSupabase);

  document.getElementById("sb-save-btn").addEventListener("click", async () => {
    const url = document.getElementById("sb-url-input").value.trim().replace(/\/+$/, "");
    const key = document.getElementById("sb-key-input").value.trim();
    if (!url.startsWith("https://") || !url.includes(".supabase.co") || key.length < 10) {
      alert("Veuillez saisir une URL Supabase HTTPS valide (*.supabase.co) et votre clé sb_publishable_...");
      return;
    }
    localStorage.setItem(STORAGE_URL_KEY, url);
    localStorage.setItem(STORAGE_ANON_KEY, key);
    mode = "browser";
    setStatusPill("ok", "Supabase connecté (Navigateur)");
    await refreshLiveSupabase();
  });

  document.getElementById("sb-clear-btn").addEventListener("click", () => {
    localStorage.removeItem(STORAGE_URL_KEY);
    localStorage.removeItem(STORAGE_ANON_KEY);
    document.getElementById("sb-url-input").value = "";
    document.getElementById("sb-key-input").value = "";
    currentAlerts = [];
    currentRuns = [];
    renderKpis([], []);
    renderAlertsTable();
    renderRunsTable([]);
    mode = "unconfigured";
    setStatusPill("warn", "Supabase déconnecté");
  });

  initConnection();
});

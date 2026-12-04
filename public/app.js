const REAL_METRICS = {
  cicids: [
    { model: "CNN-LSTM seul", acc: 99.65, f1: 99.64, far: 0.19, fnr: 1.28, auc: 0.9954 },
    { model: "Règles expertes seules", acc: 50.40, f1: 60.45, far: 53.51, fnr: 18.92, auc: 0.6173 },
    { model: "Fusion fixe (α = 0,5)", acc: 99.36, f1: 99.41, far: 0.46, fnr: 1.41, auc: 0.9643 },
    { model: "Hybride (CNN-LSTM + Règles)", acc: 99.65, f1: 99.64, far: 0.19, fnr: 1.27, auc: 0.9798 },
    { model: "Baseline Random Forest", acc: 99.82, f1: 99.83, far: 0.09, fnr: 0.60, auc: 0.9981 }
  ],
  unsw: [
    { model: "CNN-LSTM seul", acc: 82.54, f1: 82.08, far: 3.70, fnr: 1.97, auc: 0.9577 },
    { model: "Règles expertes seules", acc: 47.58, f1: 41.24, far: 27.87, fnr: 52.75, auc: 0.5610 },
    { model: "Fusion fixe (α = 0,5)", acc: 66.72, f1: 59.96, far: 3.39, fnr: 43.88, auc: 0.9274 },
    { model: "Hybride (CNN-LSTM + Règles)", acc: 82.25, f1: 81.61, far: 3.58, fnr: 3.61, auc: 0.9481 },
    { model: "Baseline Random Forest", acc: 80.97, f1: 81.24, far: 7.86, fnr: 10.45, auc: 0.9670 }
  ]
};

const MITRE_CATALOG = [
  { id: "T1046", name: "Network Service Discovery", tactic: "Discovery (TA0007)", desc: "Énumération des ports ou services réseau ouverts sur des hôtes cibles." },
  { id: "T1110", name: "Brute Force", tactic: "Credential Access (TA0006)", desc: "Tentatives répétées d'authentification pour deviner des identifiants valides." },
  { id: "T1110.001", name: "Brute Force: Password Guessing", tactic: "Credential Access (TA0006)", desc: "Essais systématiques de mots de passe sur SSH, FTP ou HTTP." },
  { id: "T1498", name: "Network Denial of Service", tactic: "Impact (TA0040)", desc: "Saturation de la bande passante par un volume excessif de flux ou paquets." },
  { id: "T1499", name: "Endpoint Denial of Service", tactic: "Impact (TA0040)", desc: "Épuisement des ressources applicatives ou des connexions (DoS lent)." },
  { id: "T1071", name: "Application Layer Protocol", tactic: "Command and Control (TA0011)", desc: "Communication C2 dissimulée dans un protocole applicatif standard." },
  { id: "T1190", name: "Exploit Public-Facing Application", tactic: "Initial Access (TA0001)", desc: "Exploitation d'une application exposée (injection SQL, faille web)." },
  { id: "T1059.007", name: "JavaScript Execution", tactic: "Execution (TA0002)", desc: "Injection et exécution de code JavaScript malveillant côté client (XSS)." },
  { id: "T1083", name: "File and Directory Discovery", tactic: "Discovery (TA0007)", desc: "Exploration ou traversée d'arborescence de fichiers (Path Traversal)." }
];

const STORAGE_URL_KEY = "cyberguard_supabase_url";
const STORAGE_ANON_KEY = "cyberguard_supabase_key";

let mode = "unconfigured";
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

function buildSupabaseHeaders(key, extra = {}) {
  const headers = {
    apikey: key,
    Accept: "application/json",
    ...extra
  };
  if (!String(key).startsWith("sb_publishable_")) {
    headers.Authorization = `Bearer ${key}`;
  }
  return headers;
}

async function fetchTable(table, limit = 500) {
  if (mode === "proxy") {
    const resp = await fetch(`/api/supabase?table=${encodeURIComponent(table)}&limit=${limit}`);
    const data = await resp.json();
    if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
    return data.rows || [];
  }
  const creds = getBrowserCreds();
  if (!creds) return [];
  const orderCol = table === "alerts" ? "last_seen.desc" : "id.desc";
  const resp = await fetch(
    `${creds.url}/rest/v1/${table}?select=*&order=${encodeURIComponent(orderCol)}&limit=${limit}`,
    {
      headers: buildSupabaseHeaders(creds.key)
    }
  );
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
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
      headers: buildSupabaseHeaders(creds.key, {
        "Content-Type": "application/json"
      }),
      body: JSON.stringify({ status })
    }
  );
  if (!resp.ok) throw new Error(`Échec mise à jour HTTP ${resp.status}`);
}

function formatDeviceEndpoint(row) {
  const src = row.src_ip ? String(row.src_ip) : "";
  const dst = row.dst_ip ? String(row.dst_ip) : "";
  const port = row.dst_port !== null && row.dst_port !== undefined ? `:${row.dst_port}` : "";
  const ep = row.endpoint ? ` (${row.endpoint})` : "";
  if (src && dst) return `${src} -> ${dst}${port}${ep}`;
  if (src) return `${src}${ep}`;
  if (dst) return `${dst}${port}${ep}`;
  return row.endpoint ? String(row.endpoint) : "Capteur réseau";
}

function renderVerticalBarChart(containerId, title, yLabel, items, colorFn, rotatedLabels = false) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!items.length) {
    el.innerHTML = `<div style="padding:1.5rem; text-align:center; color:#4b5563;"><strong>${escapeHtml(title)}</strong><br/>Aucune donnée disponible.</div>`;
    return;
  }

  const maxVal = Math.max(...items.map((x) => x.value), 1);
  const w = 520;
  const h = rotatedLabels ? 300 : 270;
  const padL = 56;
  const padR = 20;
  const padT = 36;
  const padB = rotatedLabels ? 74 : 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const step = plotW / items.length;
  const barW = Math.min(62, step * 0.58);

  const gridLines = [0, 0.25, 0.5, 0.75, 1]
    .map((frac) => {
      const y = padT + plotH * (1 - frac);
      const val = (maxVal * frac).toFixed(maxVal < 10 ? 1 : 0);
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="#e5e7eb" stroke-dasharray="3 3" />
        <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#4b5563" font-size="11">${val}</text>
      `;
    })
    .join("");

  const bars = items
    .map((it, idx) => {
      const bh = (it.value / maxVal) * plotH;
      const x = padL + idx * step + (step - barW) / 2;
      const y = padT + plotH - bh;
      const cx = x + barW / 2;
      const labelAttr = rotatedLabels
        ? `transform="rotate(-18 ${cx.toFixed(1)} ${(h - padB + 16).toFixed(1)})"`
        : "";
      return `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, bh).toFixed(1)}" fill="${colorFn(it.label)}" />
        <text x="${cx.toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" fill="#111827" font-size="11" font-weight="700">${it.value}</text>
        <text x="${cx.toFixed(1)}" y="${(h - padB + 16).toFixed(1)}" text-anchor="middle" fill="#111827" font-size="11" ${labelAttr}>${escapeHtml(it.label)}</text>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${escapeHtml(title)}">
      <text x="${w / 2}" y="20" text-anchor="middle" fill="#111827" font-size="14" font-weight="700">${escapeHtml(title)}</text>
      <text x="16" y="${padT + plotH / 2}" text-anchor="middle" fill="#374151" font-size="11" transform="rotate(-90 16 ${padT + plotH / 2})">${escapeHtml(yLabel)}</text>
      ${gridLines}
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#374151" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#374151" />
      ${bars}
    </svg>
  `;
}

function renderHorizontalBarChart(containerId, title, items) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!items.length) {
    el.innerHTML = `<div style="padding:1.5rem; text-align:center; color:#4b5563;"><strong>${escapeHtml(title)}</strong><br/>Aucune donnée disponible.</div>`;
    return;
  }

  const maxVal = Math.max(...items.map((x) => x.value), 1);
  const w = 520;
  const barH = 24;
  const gap = 12;
  const padL = 155;
  const padR = 42;
  const padT = 36;
  const plotW = w - padL - padR;
  const h = padT + items.length * (barH + gap) + 16;

  const rows = items
    .map((it, idx) => {
      const y = padT + idx * (barH + gap);
      const bw = Math.max(3, (it.value / maxVal) * plotW);
      return `
        <text x="${padL - 8}" y="${y + 16}" text-anchor="end" fill="#111827" font-size="11">${escapeHtml(it.label)}</text>
        <rect x="${padL}" y="${y}" width="${bw.toFixed(1)}" height="${barH}" rx="3" fill="#2563eb" />
        <text x="${(padL + bw + 6).toFixed(1)}" y="${y + 16}" fill="#111827" font-size="11" font-weight="700">${it.value}</text>
      `;
    })
    .join("");

  el.innerHTML = `
    <svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${escapeHtml(title)}">
      <text x="${w / 2}" y="20" text-anchor="middle" fill="#111827" font-size="14" font-weight="700">${escapeHtml(title)}</text>
      ${rows}
    </svg>
  `;
}

function renderTimelineChart(containerId, alerts) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!alerts.length) {
    el.innerHTML = `<div style="padding:1.5rem; text-align:center; color:#4b5563;"><strong>Évolution temporelle des incidents</strong><br/>Aucun incident enregistré.</div>`;
    return;
  }

  const buckets = new Map();
  alerts.forEach((a) => {
    const key = String(a.timestamp || a.last_seen || "").slice(0, 16).replace("T", " ");
    if (!key) return;
    buckets.set(key, (buckets.get(key) || 0) + Number(a.occurrence_count || 1));
  });
  const pts = Array.from(buckets.entries())
    .sort((a, b) => a[0].localeCompare(b[0]))
    .slice(-16);

  if (!pts.length) {
    el.innerHTML = `<div style="padding:1.5rem; text-align:center; color:#4b5563;"><strong>Évolution temporelle des incidents</strong><br/>Horodatages indisponibles.</div>`;
    return;
  }

  const w = 520;
  const h = 260;
  const padL = 48;
  const padR = 20;
  const padT = 36;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxVal = Math.max(...pts.map((p) => p[1]), 1);

  const coords = pts.map((p, idx) => {
    const x = pts.length === 1 ? padL + plotW / 2 : padL + (idx / (pts.length - 1)) * plotW;
    const y = padT + plotH - (p[1] / maxVal) * plotH;
    return [x, y, p[0], p[1]];
  });

  const polyline = coords.map((c) => `${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" ");
  const dots = coords
    .map(
      (c) => `<circle cx="${c[0].toFixed(1)}" cy="${c[1].toFixed(1)}" r="4" fill="#dc2626"><title>${escapeHtml(c[2])}: ${c[3]}</title></circle>`
    )
    .join("");

  el.innerHTML = `
    <svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Évolution temporelle des incidents">
      <text x="${w / 2}" y="20" text-anchor="middle" fill="#111827" font-size="14" font-weight="700">Évolution temporelle des incidents</text>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#374151" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#374151" />
      <polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="${polyline}" />
      ${dots}
      <text x="${padL}" y="${h - 14}" fill="#4b5563" font-size="10">${escapeHtml(pts[0][0].slice(5))}</text>
      <text x="${w - padR}" y="${h - 14}" text-anchor="end" fill="#4b5563" font-size="10">${escapeHtml(pts[pts.length - 1][0].slice(5))}</text>
    </svg>
  `;
}

function renderDashboard(alerts, runs) {
  const bySev = { CRITICAL: 0, HIGH: 0, MEDIUM: 0, LOW: 0 };
  const byOrigin = new Map();
  const byAttack = new Map();

  alerts.forEach((a) => {
    const s = String(a.severity || "MEDIUM").toUpperCase();
    bySev[s] = (bySev[s] || 0) + 1;
    const orig = String(a.origin || "surveillance_reseau");
    byOrigin.set(orig, (byOrigin.get(orig) || 0) + 1);
    const atk = String(a.attack_type || "Inconnu");
    byAttack.set(atk, (byAttack.get(atk) || 0) + 1);
  });

  const totalEvents = runs.reduce((acc, r) => acc + Number(r.events_count || 0), 0);
  const critHigh = bySev.CRITICAL + bySev.HIGH;
  const nNet = byOrigin.get("surveillance_reseau") || 0;
  const nWeb = byOrigin.get("surveillance_web") || 0;
  const nSim = byOrigin.get("simulation") || 0;
  const nDs = byOrigin.get("dataset") || 0;

  document.getElementById("kpi-events").textContent = totalEvents.toLocaleString("en-US");
  document.getElementById("kpi-alerts").textContent = alerts.length.toLocaleString("en-US");
  document.getElementById("kpi-crithigh").textContent = `${bySev.CRITICAL} / ${bySev.HIGH}`;
  document.getElementById("kpi-netweb").textContent = `${nNet} / ${nWeb}`;
  document.getElementById("kpi-simds").textContent = `${nSim} / ${nDs}`;

  document.getElementById("sb-alerts-count").textContent = String(alerts.length);
  document.getElementById("sb-crit-high").textContent = String(critHigh);
  document.getElementById("recent-count").textContent = String(Math.min(alerts.length, 15));
  document.getElementById("runs-count").textContent = String(runs.length);

  const sevItems = ["CRITICAL", "HIGH", "MEDIUM", "LOW"].map((k) => ({ label: k, value: bySev[k] || 0 }));
  const sevColors = { CRITICAL: "#dc2626", HIGH: "#ea580c", MEDIUM: "#eab308", LOW: "#2563eb" };
  renderVerticalBarChart("chart-severity", "Alertes par niveau de gravité", "Nombre d'alertes", sevItems, (lbl) => sevColors[lbl] || "#2563eb");

  const origItems = Array.from(byOrigin.entries()).map(([label, value]) => ({ label, value }));
  renderVerticalBarChart("chart-origin", "Répartition des détections par origine", "Nombre de détections", origItems, () => "#1d4ed8", true);

  const atkItems = Array.from(byAttack.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8)
    .map(([label, value]) => ({ label, value }));
  renderHorizontalBarChart("chart-attacks", "Statistiques par catégorie d'attaque", atkItems);
  renderTimelineChart("chart-timeline", alerts);

  // Dernières alertes (15)
  const recentTbody = document.getElementById("recent-tbody");
  recentTbody.innerHTML = alerts.length
    ? alerts.slice(0, 15).map((a) => `
        <tr>
          <td class="mono">${escapeHtml(String(a.timestamp || "").slice(0, 19).replace("T", " "))}</td>
          <td>${escapeHtml(a.origin || "")}</td>
          <td><span class="badge sev-${escapeHtml(a.severity || "MEDIUM")}">${escapeHtml(a.severity || "")}</span></td>
          <td>${escapeHtml(a.attack_type || "")}</td>
          <td class="mono">${Number(a.confidence || 0).toFixed(2)}</td>
          <td class="mono">${escapeHtml(a.src_ip || "-")}</td>
          <td class="mono">${escapeHtml(a.mitre_technique_id || "-")}</td>
          <td class="mono">${Number(a.occurrence_count || 1)}</td>
          <td>${escapeHtml(a.status || "OPEN")}</td>
        </tr>`).join("")
    : `<tr><td colspan="9" class="muted">Aucune alerte récente.</td></tr>`;

  // Journal des analyses
  const runsTbody = document.getElementById("runs-tbody");
  runsTbody.innerHTML = runs.length
    ? runs.slice(0, 30).map((r) => `
        <tr>
          <td class="mono">${escapeHtml(String(r.timestamp || "").slice(0, 19).replace("T", " "))}</td>
          <td>${escapeHtml(r.origin || "")}</td>
          <td>${escapeHtml(r.source_name || "")}</td>
          <td class="mono">${Number(r.events_count || 0)}</td>
          <td class="mono">${Number(r.detections_count || 0)}</td>
          <td class="mono">${escapeHtml(r.engine_used || "")}</td>
        </tr>`).join("")
    : `<tr><td colspan="6" class="muted">Aucune analyse enregistrée.</td></tr>`;

  // Alertes réseau & web dédiées
  renderSubPageAlerts("surveillance_reseau", "net-alerts-tbody");
  renderSubPageAlerts("surveillance_web", "web-alerts-tbody");
  renderMitreCatalog(alerts);
}

function renderSubPageAlerts(originFilter, tbodyId) {
  const tbody = document.getElementById(tbodyId);
  const rows = currentAlerts.filter((a) => String(a.origin || "") === originFilter);
  tbody.innerHTML = rows.length
    ? rows.slice(0, 40).map((a) => `
        <tr>
          <td class="mono">${escapeHtml(String(a.last_seen || a.timestamp || "").slice(0, 19).replace("T", " "))}</td>
          <td class="mono">${escapeHtml(formatDeviceEndpoint(a))}</td>
          <td>${escapeHtml(a.attack_type || "")}</td>
          <td><span class="badge sev-${escapeHtml(a.severity || "MEDIUM")}">${escapeHtml(a.severity || "")}</span></td>
          <td class="mono">${Number(a.confidence || 0).toFixed(2)}</td>
          <td class="mono">${escapeHtml(a.mitre_technique_id || "-")}</td>
          <td>${escapeHtml(a.status || "OPEN")}</td>
        </tr>`).join("")
    : `<tr><td colspan="7" class="muted">Aucune alerte enregistrée dans cette catégorie.</td></tr>`;
}

function renderMitreCatalog(alerts) {
  const counts = new Map();
  alerts.forEach((a) => {
    if (a.mitre_technique_id) {
      counts.set(a.mitre_technique_id, (counts.get(a.mitre_technique_id) || 0) + 1);
    }
  });
  document.getElementById("mitre-tbody").innerHTML = MITRE_CATALOG.map((m) => `
    <tr>
      <td class="mono"><strong>${escapeHtml(m.id)}</strong></td>
      <td>${escapeHtml(m.name)}</td>
      <td>${escapeHtml(m.tactic)}</td>
      <td>${escapeHtml(m.desc)}</td>
      <td class="mono">${counts.get(m.id) || 0}</td>
    </tr>
  `).join("");
}

function populateOriginFilter(alerts) {
  const select = document.getElementById("filter-origin");
  if (!select) return;
  const previous = select.value || "ALL";
  const origins = Array.from(new Set(alerts.map((a) => String(a.origin || "").trim()).filter(Boolean))).sort();
  select.innerHTML = `<option value="ALL">Toutes origines</option>` +
    origins.map((o) => `<option value="${escapeHtml(o)}">${escapeHtml(o)}</option>`).join("");
  if (origins.includes(previous)) select.value = previous;
}

function renderAlertsTable() {
  const tbody = document.getElementById("alerts-tbody");
  const fOrig = document.getElementById("filter-origin").value;
  const fSev = document.getElementById("filter-severity").value;
  const fStat = document.getElementById("filter-status").value;

  const filtered = currentAlerts.filter((a) => {
    if (fOrig !== "ALL" && String(a.origin || "") !== fOrig) return false;
    if (fSev !== "ALL" && a.severity !== fSev) return false;
    if (fStat !== "ALL" && a.status !== fStat) return false;
    return true;
  });

  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="muted">Aucune alerte trouvée pour ces filtres.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered.slice(0, 80).map((a) => {
    const id = escapeHtml(a.alert_id || "");
    const sev = escapeHtml(a.severity || "MEDIUM");
    const st = escapeHtml(a.status || "OPEN");
    return `
      <tr>
        <td class="mono">${id}</td>
        <td>${escapeHtml(a.origin || "")}</td>
        <td class="mono">${escapeHtml(formatDeviceEndpoint(a))}</td>
        <td>${escapeHtml(a.attack_type || "")}</td>
        <td><span class="badge sev-${sev}">${sev}</span></td>
        <td class="mono">${Number(a.confidence || 0).toFixed(2)}</td>
        <td class="mono">${escapeHtml(a.mitre_technique_id || "-")}</td>
        <td class="mono">${escapeHtml(String(a.last_seen || a.timestamp || "").slice(0, 19).replace("T", " "))}</td>
        <td>
          <select class="status-select" data-alert-id="${id}" aria-label="Statut ${id}">
            ${["OPEN", "ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE"]
              .map((opt) => `<option value="${opt}" ${st === opt ? "selected" : ""}>${opt}</option>`)
              .join("")}
          </select>
        </td>
      </tr>
    `;
  }).join("");

  tbody.querySelectorAll(".status-select").forEach((sel) => {
    sel.addEventListener("change", async (e) => {
      const alertId = e.target.getAttribute("data-alert-id");
      const newStatus = e.target.value;
      try {
        await updateAlertStatus(alertId, newStatus);
        const found = currentAlerts.find((x) => x.alert_id === alertId);
        if (found) found.status = newStatus;
        renderDashboard(currentAlerts, currentRuns);
      } catch (err) {
        alert(String(err.message || err));
      }
    });
  });
}

function renderEvalTables() {
  const fill = (id, rows) => {
    document.getElementById(id).innerHTML = rows.map((r) => `
      <tr>
        <td><strong>${escapeHtml(r.model)}</strong></td>
        <td class="mono">${r.acc.toFixed(2)}%</td>
        <td class="mono">${r.f1.toFixed(2)}%</td>
        <td class="mono">${r.far.toFixed(2)}%</td>
        <td class="mono">${r.fnr.toFixed(2)}%</td>
        <td class="mono">${r.auc.toFixed(4)}</td>
      </tr>
    `).join("");
  };
  fill("cicids-metrics-tbody", REAL_METRICS.cicids);
  fill("unsw-metrics-tbody", REAL_METRICS.unsw);
}

async function refreshAllData() {
  try {
    const [alerts, runs] = await Promise.all([
      fetchTable("alerts", 500),
      fetchTable("analysis_runs", 100)
    ]);
    currentAlerts = Array.isArray(alerts) ? alerts : [];
    currentRuns = Array.isArray(runs) ? runs : [];
    document.getElementById("sb-sync-state").textContent = "Connecté";
    document.getElementById("connect-prompt").style.display = "none";
    populateOriginFilter(currentAlerts);
    renderDashboard(currentAlerts, currentRuns);
    renderAlertsTable();
  } catch (err) {
    document.getElementById("sb-sync-state").textContent = "Erreur";
  }
}

async function initConnection() {
  try {
    const resp = await fetch("/api/supabase?action=status");
    if (resp.ok) {
      const info = await resp.json();
      if (info.configured) {
        mode = "proxy";
        document.getElementById("settings-conn-desc").textContent = "Connexion serveur active.";
        const controls = document.getElementById("settings-conn-controls");
        if (controls) controls.style.display = "none";
        await refreshAllData();
        return;
      }
    }
  } catch {
    // fallback navigateur
  }

  const creds = getBrowserCreds();
  if (creds) {
    mode = "browser";
    document.getElementById("sb-url-input").value = creds.url;
    document.getElementById("sb-key-input").value = creds.key;
    await refreshAllData();
  } else {
    mode = "unconfigured";
    document.getElementById("sb-sync-state").textContent = "À configurer";
    document.getElementById("connect-prompt").style.display = "flex";
    renderDashboard([], []);
  }
}

function navigateTo(pageName) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-page") === pageName);
  });
  document.querySelectorAll(".page").forEach((pg) => {
    pg.classList.toggle("active", pg.id === `page-${pageName}`);
  });
  document.getElementById("sidebar").classList.remove("open");
}

function setupQuickScanners() {
  document.getElementById("web-test-btn").addEventListener("click", () => {
    const sample = `${document.getElementById("web-url-input").value} ${document.getElementById("web-ua-input").value}`;
    const out = document.getElementById("web-test-result");
    if (!sample.trim()) {
      out.textContent = "Saisissez une URL ou une charge utile à analyser.";
      return;
    }
    const rules = [
      { label: "SQL Injection (T1190)", re: /(\bunion\b.*\bselect\b|\bor\s+1\s*=\s*1\b|sleep\(|benchmark\(|'--|;--)/i },
      { label: "Cross-Site Scripting XSS (T1059.007)", re: /(<script|onerror\s*=|onload\s*=|javascript:)/i },
      { label: "Path Traversal (T1083)", re: /(\.\.\/|\.\.\\|\/etc\/passwd|win\.ini)/i }
    ];
    const hits = rules.filter((r) => r.re.test(sample)).map((r) => r.label);
    out.innerHTML = hits.length
      ? `<strong style="color:#fca5a5;">Menace détectée :</strong> ${escapeHtml(hits.join(", "))}`
      : `<strong style="color:#6ee7b7;">Aucune signature malveillante détectée.</strong>`;
  });

  document.getElementById("net-scan-btn").addEventListener("click", async () => {
    const fileInput = document.getElementById("net-csv-input");
    const out = document.getElementById("net-scan-result");
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      out.textContent = "Sélectionnez un fichier CSV à inspecter.";
      return;
    }
    const text = await file.text();
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    const total = Math.max(0, lines.length - 1);
    const matches = lines.filter((l) => /DDoS|DoS|PortScan|Bot|Patator|Exploits|Fuzzers|Generic|Reconnaissance/i.test(l)).length;
    out.textContent = `${total} ligne(s) inspectée(s) dans ${file.name} · ${matches} signature(s) suspecte(s) détectée(s).`;
  });
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("mobile-menu-btn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.getAttribute("data-page")));
  });

  document.querySelectorAll(".st-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-subtab");
      document.querySelectorAll(".st-tab").forEach((t) => t.classList.toggle("active", t === tab));
      document.querySelectorAll(".subtab-panel").forEach((p) => p.classList.toggle("active", p.id === `subtab-${target}`));
    });
  });

  document.getElementById("goto-settings-btn").addEventListener("click", () => navigateTo("settings"));
  document.getElementById("sidebar-refresh-btn").addEventListener("click", refreshAllData);
  document.getElementById("alerts-refresh-btn").addEventListener("click", refreshAllData);
  document.getElementById("filter-origin").addEventListener("change", renderAlertsTable);
  document.getElementById("filter-severity").addEventListener("change", renderAlertsTable);
  document.getElementById("filter-status").addEventListener("change", renderAlertsTable);

  document.getElementById("sb-save-btn").addEventListener("click", async () => {
    const url = document.getElementById("sb-url-input").value.trim().replace(/\/+$/, "");
    const key = document.getElementById("sb-key-input").value.trim();
    if (!url.startsWith("https://") || !url.includes(".supabase.co") || key.length < 10) {
      alert("Adresse ou clé d'accès invalide.");
      return;
    }
    localStorage.setItem(STORAGE_URL_KEY, url);
    localStorage.setItem(STORAGE_ANON_KEY, key);
    mode = "browser";
    await refreshAllData();
    navigateTo("overview");
  });

  document.getElementById("sb-clear-btn").addEventListener("click", () => {
    localStorage.removeItem(STORAGE_URL_KEY);
    localStorage.removeItem(STORAGE_ANON_KEY);
    document.getElementById("sb-url-input").value = "";
    document.getElementById("sb-key-input").value = "";
    currentAlerts = [];
    currentRuns = [];
    mode = "unconfigured";
    document.getElementById("sb-sync-state").textContent = "Déconnecté";
    document.getElementById("connect-prompt").style.display = "flex";
    renderDashboard([], []);
    renderAlertsTable();
  });

  setupQuickScanners();
  renderEvalTables();
  initConnection();
});

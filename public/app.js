const BENCHMARK_3DS = [
  { ds: "CIC-IDS2017", model: "Littérature — REP Tree [4] / MLP [5]", acc: "96,67 % / 85,24 %", dr: "94,47 % / 77,83 %", far: "1,15 % / 7,35 %", highlight: false },
  { ds: "CIC-IDS2017", model: "Halbouni et al. (2022) — CNN-LSTM (K=8)", acc: "99,64 %", dr: "99,70 %", far: "0,10 %", highlight: false },
  { ds: "CIC-IDS2017", model: "Notre CNN-LSTM seul (K=8, 5 ép.)", acc: "99,20 %", dr: "98,52 %", far: "0,39 %", highlight: false },
  { ds: "CIC-IDS2017", model: "Innovation CyberGuard — CNN-LSTM + Règles (K=10 / Opt.)", acc: "99,74 %", dr: "99,60 %", far: "0,15 %", highlight: true },
  { ds: "WSN-DS", model: "Littérature — Decision Tree [4] / LR [4]", acc: "99,10 % / 97,00 %", dr: "95,10 % / 77,70 %", far: "-", highlight: false },
  { ds: "WSN-DS", model: "Halbouni et al. (2022) — CNN-LSTM (K=8)", acc: "99,58 %", dr: "97,77 %", far: "0,24 %", highlight: false },
  { ds: "WSN-DS", model: "Notre CNN-LSTM seul (K=8, 5 ép.)", acc: "99,64 %", dr: "97,66 %", far: "0,16 %", highlight: false },
  { ds: "WSN-DS", model: "Innovation CyberGuard — CNN-LSTM + Règles (Optimal)", acc: "99,74 %", dr: "98,55 %", far: "0,14 %", highlight: true },
  { ds: "UNSW-NB15", model: "Littérature — ICVAE-DNN [2] / DBN [2]", acc: "89,08 % / 85,77 %", dr: "95,68 % / 98,90 %", far: "19,01 % / 30,32 %", highlight: false },
  { ds: "UNSW-NB15", model: "Halbouni et al. (2022) — CNN-LSTM (avec doublons)", acc: "93,78 %", dr: "94,53 %", far: "6,00 %", highlight: false },
  { ds: "UNSW-NB15", model: "Notre CNN-LSTM seul (dédoublonné 162 745, K=6)", acc: "90,72 %", dr: "88,07 %", far: "6,90 %", highlight: false },
  { ds: "UNSW-NB15", model: "Innovation CyberGuard — CNN-LSTM + Règles (dédoublonné)", acc: "91,36 %", dr: "89,52 %", far: "6,13 %", highlight: true }
];

const KFOLD_K8_3DS = [
  { task: "CIC-IDS2017 — Binaire (K=8)", dlAcc: 99.20, hyAcc: 99.60, dlDr: 98.52, hyDr: 99.23, dlFar: 0.39, hyFar: 0.17 },
  { task: "CIC-IDS2017 — Multiclasse 6 cl. (K=8)", dlAcc: 98.84, hyAcc: 99.63, dlDr: 98.84, hyDr: 99.63, dlFar: 0.35, hyFar: 0.14 },
  { task: "WSN-DS — Binaire (K=8)", dlAcc: 99.64, hyAcc: 99.68, dlDr: 97.66, hyDr: 98.01, dlFar: 0.16, hyFar: 0.15 },
  { task: "WSN-DS — Multiclasse 5 cl. (K=8)", dlAcc: 97.97, hyAcc: 99.56, dlDr: 97.97, hyDr: 99.56, dlFar: 0.76, hyFar: 0.41 },
  { task: "UNSW-NB15 — Binaire (K=8)", dlAcc: 90.18, hyAcc: 91.10, dlDr: 86.41, hyDr: 89.06, dlFar: 6.42, hyFar: 7.07 },
  { task: "UNSW-NB15 — Multiclasse 10 cl. (K=8)", dlAcc: 78.99, hyAcc: 80.00, dlDr: 78.99, hyDr: 80.00, dlFar: 3.03, hyFar: 2.88 }
];

const INNOVATION_GAINS_3DS = [
  { ds: "WSN-DS", cls: "Blackhole (confusion avec Grayhole)", dl: "DR 38,3 % (1 240 erreurs)", hy: "DR 99,4 % (+61,1 pts · 12 erreurs)", mech: "Règle physique LEACH R_WSN_1 (Is_CH=1 & DATA_R>0 & Data_Sent_To_BS=0)" },
  { ds: "CIC-IDS2017", cls: "Faux positifs Normal → Web Attack", dl: "149 faux positifs", hy: "0 faux positif (Normal 99,8 %)", mech: "Règle protocole R_CIC_WEB + arbitrage α(x) appris sur Validation" },
  { ds: "CIC-IDS2017", cls: "SSH-Patator & Web Attack", dl: "DR 90,4 % / 93,2 %", hy: "DR 98,3 % / 94,9 %", mech: "Clauses symboliques haute précision (Pr ≥ 85 %) + fusion entropique" },
  { ds: "UNSW-NB15", cls: "Attaques rares : Worms / Analysis / Backdoor / Shellcode", dl: "0,0 % / 1,0 % / 6,9 % / 49,0 %", hy: "20,6 % / 9,6 % / 14,1 % / 58,4 %", mech: "Règles TTL/ct_state_ttl + clauses équilibrées minoritaires" }
];

const SCIENTIFIC_FIGURES = [
  { file: "fig19_benchmark_global_innovation.png", label: "Fig. 19 — Benchmark Global (Halbouni CNN-LSTM vs Innovation CyberGuard sur 3 Datasets)", desc: "Synthèse finale ACC / DR / FAR sur les 3 datasets : CyberGuard Hybride bat le CNN-LSTM seul sur tous les benchmarks et dépasse Halbouni (2022) sur CIC-IDS2017 (99,72 %–99,74 %) et WSN-DS (99,74 %, FAR 0,14 %)." },
  { file: "fig01_methodologie_hybride.png", label: "Fig. 1 — Organigramme Méthodologique Hybride (Nettoyage, K-Fold, CNN-LSTM & Règles Expertes)", desc: "Chaîne complète anti-fuite : nettoyage strict des 3 datasets, prétraitement sur Train, traitement parallèle CNN-LSTM 3 blocs + Règles Expertes bicouche et Fusion Adaptative Neuro-Symbolique α(x)." },
  { file: "fig02_architecture_cnn_lstm_regles.png", label: "Fig. 2 — Architecture Détaillée 3 Blocs CNN-LSTM (16→32→64) + Branche Règles Expertes", desc: "Empilement de 3 blocs Conv1D(ReLU) → MaxPool1D → BatchNorm(0,9) → LSTM → Dropout(0,2) couplé à la branche symbolique (règles LEACH/TCP/TTL + clauses SI...ET...ALORS) et la porte α(x)." },
  { file: "fig03_convolution_et_lstm.png", label: "Fig. 3 — Formules Mathématiques : Convolution 1D, BatchNorm, Portes LSTM & Fusion", desc: "Illustration complète des Équations 1 à 11 : extraction spatiale Conv1D, normalisation BatchNorm, cellule LSTM à 4 portes et pondération entropique u(P)." },
  { file: "fig04_nettoyage_et_selectkbest.png", label: "Fig. 4 — Sélection de Caractéristiques SelectKBest sur les 3 Datasets", desc: "Les courbes hybrides (traits pleins) surpassent systématiquement le CNN-LSTM seul (pointillés) en ACC et FAR. Optima retenus : 50 variables (CIC-IDS2017), 42 (UNSW-NB15) et 18 (WSN-DS)." },
  { file: "fig15_confusion_matrix_cicids2017.png", label: "Fig. 15 — Matrices de Confusion Comparatives : CIC-IDS2017 (K=8, 5 ép.)", desc: "Les 149 faux positifs Normal → Web Attack du CNN-LSTM seul tombent à 0 avec le système hybride, et le rappel progresse sur toutes les classes (SSH-Patator 90,4 % → 98,3 %, Web Attack 93,2 % → 94,9 %)." },
  { file: "fig16_confusion_matrix_unsw_nb15.png", label: "Fig. 16 — Matrices de Confusion Comparatives : UNSW-NB15 (K=8, 5 ép.)", desc: "Réactivation nette des diagonales sur les attaques ultra-rares : Worms (0 % → 20,6 %), Analysis (1 % → 9,3 %), Backdoor (6,9 % → 13,8 %), Shellcode (50,9 % → 59,1 %) et Fuzzers (42,8 % → 46,8 %)." },
  { file: "fig17_confusion_matrix_wsn_ds.png", label: "Fig. 17 — Matrices de Confusion Comparatives : WSN-DS (Blackhole 38,3% → 99,4%)", desc: "Les règles physiques LEACH éliminent quasi totalement la confusion Blackhole/Grayhole : Blackhole bondit de 38,3 % à 99,4 % (+61,1 pts) et l'Accuracy multiclasse atteint 99,56 %." },
  { file: "fig18_anti_overfitting_courbes.png", label: "Fig. 18 — Preuve Anti-Surapprentissage sur 60 Époques (Dropout 0.2 + BatchNorm)", desc: "Les 6 courbes Train vs Validation (Accuracy et Loss) confirment l'absence totale de surapprentissage sur 60 époques : écart |Train-Val| de 0,00 % (CIC-IDS2017), 0,26 % (WSN-DS) et 1,23 % (UNSW-NB15)." },
  { file: "fig05_kfold_dr_cicids2017.png", label: "Fig. 5 — Effet Stratified K-Fold sur DR par classe (CIC-IDS2017)", desc: "Le panneau hybride (droite) stabilise toutes les 6 classes entre 95 % et 100 % sur K=2..10, supprimant les creux de rappel de SSH-Patator et Web Attack." },
  { file: "fig06_kfold_far_cicids2017.png", label: "Fig. 6 — Effet Stratified K-Fold sur FAR par classe (CIC-IDS2017)", desc: "Suppression des pics de faux positifs sur Normal et Web Attack : le FAR multiclasse à K=8 chute de 0,35 % à 0,14 % (-60 % de fausses alertes)." },
  { file: "fig07_kfold_dr_unsw_nb15.png", label: "Fig. 7 — Effet Stratified K-Fold sur DR par classe (UNSW-NB15)", desc: "Les classes rares (Worms, Analysis, Backdoor, Shellcode) décollent durablement sur K=2..10 dans le panneau hybride tout en stabilisant les classes majeures." },
  { file: "fig08_kfold_far_unsw_nb15.png", label: "Fig. 8 — Effet Stratified K-Fold sur FAR par classe (UNSW-NB15)", desc: "Lissage des oscillations de faux positifs sur Normal, Exploits et DoS et réduction systématique du FAR multiclasse sur chaque pli K (jusqu'à 2,75 %)." },
  { file: "fig09_kfold_dr_wsn_ds.png", label: "Fig. 9 — Effet Stratified K-Fold sur DR par classe (WSN-DS)", desc: "La courbe Blackhole, bloquée entre 38 % et 72 % en CNN-LSTM seul, se plaque autour de 99 % sur l'ensemble des plis K grâce aux règles LEACH." },
  { file: "fig10_kfold_far_wsn_ds.png", label: "Fig. 10 — Effet Stratified K-Fold sur FAR par classe (WSN-DS)", desc: "Effondrement du FAR sur Grayhole (1,80 % → 0,10 %) et baisse du FAR multiclasse global de 0,76 % à 0,41 % à K=8." },
  { file: "fig11_epochs_dr_binary.png", label: "Fig. 11 — Effet des Époques (5→60) sur DR en Classification Binaire", desc: "L'hybride domine dès l'époque 5 et culmine à 99,60 % (CIC-IDS2017), 98,74 % (WSN-DS) et 89,52 % (UNSW-NB15)." },
  { file: "fig12_epochs_far_binary.png", label: "Fig. 12 — Effet des Époques (5→60) sur FAR en Classification Binaire", desc: "Verrouillage immédiat du FAR à 0,20 %–0,21 % sur CIC-IDS2017 (vs 1,83 % en DL à l'ép. 5) et 0,14 %–0,15 % sur WSN-DS." },
  { file: "fig13_epochs_dr_multiclass.png", label: "Fig. 13 — Effet des Époques (5→60) sur DR en Classification Multiclasse", desc: "Convergence accélérée : WSN-DS atteint 99,40 %–99,47 % dès l'époque 5 (+1,6 pt sur le DL seul) et CIC-IDS2017 culmine à 99,53 %." },
  { file: "fig14_epochs_far_multiclass.png", label: "Fig. 14 — Effet des Époques (5→60) sur FAR en Classification Multiclasse", desc: "Baisse continue du FAR multiclasse jusqu'à 0,17 %–0,18 % (CIC-IDS2017), 0,44 % (WSN-DS) et 2,79 % (UNSW-NB15)." }
];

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
  const bBody = document.getElementById("benchmark-3ds-tbody");
  if (bBody) {
    bBody.innerHTML = BENCHMARK_3DS.map((r) => `
      <tr style="${r.highlight ? "background:rgba(33,195,84,0.14);" : ""}">
        <td><strong>${escapeHtml(r.ds)}</strong></td>
        <td>${r.highlight ? `<strong style="color:#6ee7b7;">${escapeHtml(r.model)}</strong>` : escapeHtml(r.model)}</td>
        <td class="mono">${r.highlight ? `<strong style="color:#6ee7b7;">${escapeHtml(r.acc)}</strong>` : escapeHtml(r.acc)}</td>
        <td class="mono">${escapeHtml(r.dr)}</td>
        <td class="mono">${escapeHtml(r.far)}</td>
      </tr>
    `).join("");
  }

  const kBody = document.getElementById("kfold-3ds-tbody");
  if (kBody) {
    kBody.innerHTML = KFOLD_K8_3DS.map((r) => `
      <tr>
        <td><strong>${escapeHtml(r.task)}</strong></td>
        <td class="mono">${r.dlAcc.toFixed(2)} %</td>
        <td class="mono"><strong style="color:#6ee7b7;">${r.hyAcc.toFixed(2)} %</strong></td>
        <td class="mono">${r.dlDr.toFixed(2)} %</td>
        <td class="mono"><strong style="color:#6ee7b7;">${r.hyDr.toFixed(2)} %</strong></td>
        <td class="mono">${r.dlFar.toFixed(2)} %</td>
        <td class="mono"><strong style="color:#fde047;">${r.hyFar.toFixed(2)} %</strong></td>
      </tr>
    `).join("");
  }

  const gBody = document.getElementById("gains-3ds-tbody");
  if (gBody) {
    gBody.innerHTML = INNOVATION_GAINS_3DS.map((r) => `
      <tr>
        <td><strong>${escapeHtml(r.ds)}</strong></td>
        <td>${escapeHtml(r.cls)}</td>
        <td class="mono">${escapeHtml(r.dl)}</td>
        <td class="mono"><strong style="color:#6ee7b7;">${escapeHtml(r.hy)}</strong></td>
        <td>${escapeHtml(r.mech)}</td>
      </tr>
    `).join("");
  }

  const sel = document.getElementById("eval-figure-select");
  const img = document.getElementById("eval-figure-img");
  const cap = document.getElementById("eval-figure-caption");
  const openBtn = document.getElementById("eval-figure-open");
  if (sel && img && cap && openBtn) {
    sel.innerHTML = SCIENTIFIC_FIGURES.map(
      (f, idx) => `<option value="${idx}">${escapeHtml(f.label)}</option>`
    ).join("");
    const updateFig = (idx) => {
      const f = SCIENTIFIC_FIGURES[Number(idx) || 0];
      const url = `/figures/${f.file}`;
      img.src = url;
      img.alt = f.label;
      cap.innerHTML = `<strong>${escapeHtml(f.label)}</strong><br/><span>${escapeHtml(f.desc || "")}</span>`;
      openBtn.href = url;
    };
    const grid = document.getElementById("eval-figures-grid");
    if (grid) {
      grid.innerHTML = SCIENTIFIC_FIGURES.map((f, idx) => `
        <div style="background:#161b26; border:1px solid #2b3447; border-radius:8px; padding:0.65rem; display:flex; flex-direction:column; gap:0.45rem;">
          <div style="font-weight:600; font-size:0.86rem; color:#e2e8f0;">${escapeHtml(f.label)}</div>
          <a href="/figures/${f.file}" target="_blank" rel="noopener" style="background:#ffffff; border-radius:6px; padding:0.35rem; display:block;">
            <img src="/figures/${f.file}" alt="${escapeHtml(f.label)}" loading="lazy" style="width:100%; height:auto; display:block; border-radius:4px;" />
          </a>
          <div class="muted" style="font-size:0.79rem; line-height:1.38;">${escapeHtml(f.desc || "")}</div>
        </div>
      `).join("");
    }
    sel.addEventListener("change", (e) => updateFig(e.target.value));
    updateFig(0);
  }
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
    const matches = lines.filter((l) => /DDoS|DoS|PortScan|Bot|Patator|Web Attack|Exploits|Fuzzers|Generic|Reconnaissance|Backdoor|Shellcode|Worms|Blackhole|Grayhole|Flooding|TDMA/i.test(l)).length;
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

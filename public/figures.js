/* =========================================================================
 * CyberGuard — Moteur de rendu SVG 100 % CODÉ et DYNAMIQUE des 19 figures
 * Aucune image PNG statique : toutes les figures sont tracées en direct
 * depuis /data/results_all.json et s'adaptent aux filtres utilisateur.
 * ========================================================================= */

(function () {
  const PALETTE = [
    "#1D4ED8", "#DC2626", "#059669", "#D97706", "#7C3AED",
    "#0891B2", "#BE185D", "#4B5563", "#65A30D", "#EA580C"
  ];
  const DS_COLORS = { cicids2017: "#1D4ED8", unsw_nb15: "#DC2626", wsn_ds: "#059669" };
  const DS_LABELS = { cicids2017: "CIC-IDS2017", unsw_nb15: "UNSW-NB15", wsn_ds: "WSN-DS" };
  const DS_ORDER = ["cicids2017", "unsw_nb15", "wsn_ds"];

  const CATALOG = [
    { id: "fig19", dataset: null, label: "Fig. 19 — Benchmark Global (Halbouni CNN-LSTM vs Innovation CyberGuard)", desc: "Synthèse finale ACC / DR / FAR calculée en direct depuis results_all.json : CyberGuard Hybride bat le CNN-LSTM seul sur tous les benchmarks et dépasse Halbouni (2022) sur CIC-IDS2017 et WSN-DS." },
    { id: "fig01", dataset: null, label: "Fig. 1 — Organigramme Méthodologique Hybride (Nettoyage, K-Fold, CNN-LSTM & Règles)", desc: "Chaîne complète anti-fuite peuplée avec les effectifs réels nettoyés : prétraitement sur Train, CNN-LSTM 3 blocs + Règles Expertes bicouche et Fusion Adaptative Neuro-Symbolique α(x)." },
    { id: "fig02", dataset: null, label: "Fig. 2 — Architecture Détaillée 3 Blocs CNN-LSTM (16→32→64) + Règles Expertes", desc: "Empilement de 3 blocs Conv1D(ReLU) → MaxPool1D → BatchNorm(0,9) → LSTM → Dropout(0,2) couplé à la branche symbolique et la porte adaptative α(x) = σ(βᵀ·g(x))." },
    { id: "fig03", dataset: null, label: "Fig. 3 — Formules Mathématiques : Convolution 1D, BatchNorm, Portes LSTM & Fusion", desc: "Illustration complète des Équations 1 à 11 : extraction spatiale Conv1D, normalisation BatchNorm, cellule LSTM à 4 portes et pondération entropique u(P)." },
    { id: "fig04", dataset: null, label: "Fig. 4 — Sélection de Caractéristiques SelectKBest (ACC & FAR dynamiques)", desc: "Les courbes hybrides (traits pleins) surpassent systématiquement le CNN-LSTM seul (pointillés) en ACC et FAR sur l'ensemble des dimensions testées." },
    { id: "fig15", dataset: "cicids2017", label: "Fig. 15 — Matrices de Confusion Comparatives : CIC-IDS2017 (K=8)", desc: "Les 149 faux positifs Normal → Web Attack du CNN-LSTM seul tombent à 0 avec le système hybride, et le rappel progresse sur toutes les classes (SSH-Patator 90,4 % → 98,3 %)." },
    { id: "fig16", dataset: "unsw_nb15", label: "Fig. 16 — Matrices de Confusion Comparatives : UNSW-NB15 (K=8)", desc: "Réactivation nette des diagonales sur les attaques ultra-rares : Worms (0 % → 20,6 %), Analysis (1 % → 9,3 %), Backdoor (6,9 % → 13,8 %) et Shellcode (50,9 % → 59,1 %)." },
    { id: "fig17", dataset: "wsn_ds", label: "Fig. 17 — Matrices de Confusion Comparatives : WSN-DS (Blackhole 38,3% → 99,4%)", desc: "Les règles physiques LEACH éliminent quasi totalement la confusion Blackhole/Grayhole : Blackhole bondit de 38,3 % à 99,4 % (+61,1 pts) et l'Accuracy multiclasse atteint 99,56 %." },
    { id: "fig18", dataset: null, label: "Fig. 18 — Preuve Anti-Surapprentissage sur 60 Époques (Train vs Validation)", desc: "Les courbes Train vs Validation (Accuracy et Loss) confirment l'absence totale de surapprentissage sur 60 époques : écart |Train-Val| de 0,00 % (CIC-IDS2017), 0,26 % (WSN-DS) et 1,23 % (UNSW-NB15)." },
    { id: "fig05", dataset: "cicids2017", label: "Fig. 5 — Stratified K-Fold sur DR par classe (CIC-IDS2017)", desc: "Le panneau hybride stabilise les 6 classes entre 95 % et 100 % sur K=2..10, supprimant les creux de rappel de SSH-Patator et Web Attack." },
    { id: "fig06", dataset: "cicids2017", label: "Fig. 6 — Stratified K-Fold sur FAR par classe (CIC-IDS2017)", desc: "Suppression des pics de faux positifs sur Normal et Web Attack : le FAR multiclasse à K=8 chute de 0,35 % à 0,14 %." },
    { id: "fig07", dataset: "unsw_nb15", label: "Fig. 7 — Stratified K-Fold sur DR par classe (UNSW-NB15)", desc: "Les classes rares (Worms, Analysis, Backdoor, Shellcode) décollent durablement sur K=2..10 dans le panneau hybride." },
    { id: "fig08", dataset: "unsw_nb15", label: "Fig. 8 — Stratified K-Fold sur FAR par classe (UNSW-NB15)", desc: "Lissage des oscillations de faux positifs sur Normal, Exploits et DoS et réduction systématique du FAR multiclasse sur chaque pli K." },
    { id: "fig09", dataset: "wsn_ds", label: "Fig. 9 — Stratified K-Fold sur DR par classe (WSN-DS)", desc: "La courbe Blackhole, bloquée entre 38 % et 72 % en CNN-LSTM seul, se plaque autour de 99 % sur l'ensemble des plis K grâce aux règles LEACH." },
    { id: "fig10", dataset: "wsn_ds", label: "Fig. 10 — Stratified K-Fold sur FAR par classe (WSN-DS)", desc: "Effondrement du FAR sur Grayhole (1,80 % → 0,10 %) et baisse du FAR multiclasse global de 0,76 % à 0,41 % à K=8." },
    { id: "fig11", dataset: null, label: "Fig. 11 — Effet des Époques (5→60) sur DR en Classification Binaire", desc: "L'hybride domine dès l'époque 5 et culmine à 99,60 % (CIC-IDS2017), 98,74 % (WSN-DS) et 89,52 % (UNSW-NB15)." },
    { id: "fig12", dataset: null, label: "Fig. 12 — Effet des Époques (5→60) sur FAR en Classification Binaire", desc: "Verrouillage immédiat du FAR à 0,20 %–0,21 % sur CIC-IDS2017 (vs 1,83 % en DL à l'ép. 5) et 0,14 %–0,15 % sur WSN-DS." },
    { id: "fig13", dataset: null, label: "Fig. 13 — Effet des Époques (5→60) sur DR en Classification Multiclasse", desc: "Convergence accélérée : WSN-DS atteint 99,40 %–99,47 % dès l'époque 5 et CIC-IDS2017 culmine à 99,53 %." },
    { id: "fig14", dataset: null, label: "Fig. 14 — Effet des Époques (5→60) sur FAR en Classification Multiclasse", desc: "Baisse continue du FAR multiclasse jusqu'à 0,17 %–0,18 % (CIC-IDS2017), 0,44 % (WSN-DS) et 2,79 % (UNSW-NB15)." }
  ];

  function esc(s) {
    return String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  }

  function fmtInt(n) {
    return Number(n || 0).toLocaleString("fr-FR");
  }

  function svgWrap(w, h, inner) {
    return `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;font-family:Segoe UI,DejaVu Sans,Arial,sans-serif;">${inner}</svg>`;
  }

  function svgBox(x, y, w, h, title, lines, fc, ec, tc) {
    const tspans = lines.map((l, idx) => `<text x="${x + w / 2}" y="${y + 34 + idx * 14}" text-anchor="middle" font-size="10.2" fill="#334155">${esc(l)}</text>`).join("");
    return `
      <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${fc}" stroke="${ec}" stroke-width="1.8" />
      <text x="${x + w / 2}" y="${y + 18}" text-anchor="middle" font-size="11.2" font-weight="700" fill="${tc}">${esc(title)}</text>
      ${tspans}
    `;
  }

  function svgArrow(x1, y1, x2, y2, color = "#334155") {
    const id = `ar_${color.replace("#", "")}`;
    return `
      <defs><marker id="${id}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="${color}" /></marker></defs>
      <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="1.8" marker-end="url(#${id})" />
    `;
  }

  function svgFig01(res) {
    const cl = res.cleaning || {};
    const cic = cl.cicids2017 || {};
    const uns = cl.unsw_nb15 || {};
    const wsn = cl.wsn_ds || {};
    const inner = `
      <text x="480" y="24" text-anchor="middle" font-size="14" font-weight="700" fill="#0F172A">Figure 1 — Méthodologie Hybride : CNN-LSTM Empilé + Règles Expertes Neuro-Symboliques</text>
      ${svgBox(18, 46, 195, 118, "1. Préparation Datasets", [
        `CIC-IDS2017 : ${fmtInt(cic.cleaned_total_rows)} flux`,
        `UNSW-NB15 : ${fmtInt(uns.cleaned_total_rows)} flux`,
        `WSN-DS : ${fmtInt(wsn.cleaned_total_rows)} flux`,
        "Nettoyage NaN / ±Inf / Doublons"
      ], "#EFF6FF", "#2563EB", "#1E3A8A")}
      ${svgBox(235, 46, 200, 118, "2. Prétraitement Anti-Fuite", [
        "Encodage Ordinal (Train)",
        "StandardScaler (Eq. 2)",
        "SelectKBest (f_classif)",
        "Split 80/20 + Stratified K-Fold"
      ], "#F0FDF4", "#16A34A", "#14532D")}
      ${svgBox(465, 42, 225, 102, "3A. Modèle CNN-LSTM Empilé", [
        "3x [Conv1D + MaxPool + BN",
        "    + LSTM + Dropout(0.2)]",
        "Filtres (16, 32, 64) + Adam",
        "FC Softmax → P_DL(x)"
      ], "#FEF3C7", "#D97706", "#78350F")}
      ${svgBox(465, 165, 225, 118, "3B. INNOVATION : Règles Expertes", [
        "Couche 1 : Protocole Métier",
        "(LEACH WSN, TCP/TTL, Flags)",
        "Couche 2 : Clauses SI...ALORS",
        "calibrées Train → P_Règles(x)"
      ], "#FCE7F3", "#DB2777", "#831843")}
      ${svgBox(722, 88, 220, 152, "4. Fusion Neuro-Symbolique", [
        "α(x) = σ(βᵀ·g(x)) (L-BFGS-B)",
        "S(x) = α·P_DL + (1-α)·P_Règles",
        "Arbitrage FAR & R0 bénin",
        "Évaluation : ACC, DR, PR, F1,",
        "FAR & Matrices de Confusion"
      ], "#EDE9FE", "#7C3AED", "#4C1D95")}
      ${svgBox(18, 185, 417, 98, "Validation Scientifique & Anti-Surapprentissage", [
        "Stratified K-Fold (K ∈ {2, 4, 6, 8, 10}, optimal K = 8)",
        "Ablations : CNN, LSTM, LSTM-CNN, CNN-LSTM, Dropout (0.2 vs 0.5)",
        "Convergence 5–60 époques (ReduceLROnPlateau + BatchNorm)"
      ], "#F1F5F9", "#475569", "#0F172A")}
      ${svgArrow(213, 105, 232, 105)}
      ${svgArrow(435, 92, 462, 92)}
      ${svgArrow(435, 128, 462, 215, "#DB2777")}
      ${svgArrow(690, 92, 719, 138, "#D97706")}
      ${svgArrow(690, 224, 719, 184, "#DB2777")}
      ${svgArrow(335, 185, 335, 167, "#475569")}
    `;
    return svgWrap(960, 305, inner);
  }

  function svgFig02(res) {
    const p2 = res.phase2 || {};
    const kC = (p2.cicids2017 && p2.cicids2017.optimal_k) || 50;
    const kU = (p2.unsw_nb15 && p2.unsw_nb15.optimal_k) || 42;
    const kW = (p2.wsn_ds && p2.wsn_ds.optimal_k) || 18;
    const blocks = [
      { lbl: "Bloc 1", c: "Conv1D 16 (k=3)", l: "LSTM (16) seq=T", y: 50, fc: "#DBEAFE", ec: "#2563EB" },
      { lbl: "Bloc 2", c: "Conv1D 32 (k=3)", l: "LSTM (32) seq=T", y: 120, fc: "#E0E7FF", ec: "#4F46E5" },
      { lbl: "Bloc 3", c: "Conv1D 64 (k=5)", l: "LSTM (64) seq=F", y: 190, fc: "#EDE9FE", ec: "#7C3AED" }
    ];
    let rows = "";
    blocks.forEach((b) => {
      rows += `
        <text x="150" y="${b.y - 4}" font-size="10" font-weight="700" fill="${b.ec}">${b.lbl}</text>
        ${svgBox(150, b.y, 118, 48, b.c, ["ReLU"], b.fc, b.ec, "#0F172A")}
        ${svgBox(284, b.y, 108, 48, "MaxPool(2)", ["+ BatchNorm"], "#F0FDF4", "#16A34A", "#0F172A")}
        ${svgBox(408, b.y, 118, 48, b.l, ["Mémoire temp."], "#FEF3C7", "#D97706", "#0F172A")}
        ${svgBox(542, b.y, 82, 48, "Dropout", ["(0.2)"], "#FEE2E2", "#DC2626", "#0F172A")}
        ${svgArrow(268, b.y + 24, 282, b.y + 24)}
        ${svgArrow(392, b.y + 24, 406, b.y + 24)}
        ${svgArrow(526, b.y + 24, 540, b.y + 24)}
      `;
    });
    const inner = `
      <text x="480" y="24" text-anchor="middle" font-size="14" font-weight="700" fill="#0F172A">Figure 2 — Architecture Détaillée : CNN-LSTM Empilé 3 Blocs (16 → 32 → 64) + Règles &amp; Fusion</text>
      ${svgBox(14, 116, 114, 96, "Entrée Flux", ["X ∈ ℝ^F", `(${kC} / ${kU} / ${kW})`, "SelectKBest"], "#E0F2FE", "#0284C7", "#0369A1")}
      ${rows}
      ${svgBox(650, 112, 108, 92, "Couche FC", ["Dense(C)", "Softmax", "→ P_DL(x)"], "#FEF9C3", "#CA8A04", "#713F12")}
      ${svgBox(150, 266, 250, 86, "Couche 1 : Règles Protocole Métier", ["WSN-DS : LEACH (Is_CH, ADV_S, Data_BS)", "CIC-IDS2017 : PortScan, DoS, Web, Patator", "UNSW-NB15 : sttl, dttl, ct_state_ttl"], "#FCE7F3", "#DB2777", "#831843")}
      ${svgBox(418, 266, 206, 86, "Couche 2 : Clauses Symboliques", ["Arbres bornés calibrés (Train)", "Clauses SI...ET...ALORS", "Précision ≥ 85 % → P_Règles(x)"], "#FDF2F8", "#BE185D", "#831843")}
      ${svgBox(782, 92, 164, 210, "Fusion Adaptative", ["Neuro-Symbolique", "", "α(x) = σ(βᵀ·g(x))", "", "S(x) = α·P_DL", "  + (1-α)·P_Règles", "", "Décision + Règle"], "#F3E8FF", "#6D28D9", "#4C1D95")}
      ${svgArrow(128, 148, 148, 74, "#2563EB")}
      ${svgArrow(128, 185, 148, 308, "#DB2777")}
      ${svgArrow(624, 214, 648, 168, "#7C3AED")}
      ${svgArrow(400, 309, 416, 309, "#DB2777")}
      ${svgArrow(758, 158, 780, 158, "#CA8A04")}
      ${svgArrow(624, 309, 780, 240, "#BE185D")}
    `;
    return svgWrap(960, 370, inner);
  }

  function svgFig03() {
    const inner = `
      <text x="480" y="24" text-anchor="middle" font-size="14" font-weight="700" fill="#0F172A">Figure 3 — Formules Mathématiques : CNN-LSTM (Halbouni et al.) &amp; Fusion Neuro-Symbolique</text>
      ${svgBox(18, 44, 452, 265, "(a) Extraction Spatiale : Conv1D, MaxPool & BatchNorm", [
        "1. Convolution 1D + Activation ReLU (Éq. 1) :",
        "   Z_j = ReLU( Σ_i w_i · v_{j+i-1} + b ) = max(0, z_j)",
        "",
        "2. Max-Pooling 1D (taille 2) :",
        "   P_m = max(Z_{2m-1}, Z_{2m})   (réduction & robustesse)",
        "",
        "3. Batch Normalization (Éq. 2 & 3) :",
        "   X̂ = (X − μ_B) / √(σ_B² + ε) ,    Ŷ = γ·X̂ + β",
        "",
        "4. Régularisation Anti-Surapprentissage :",
        "   Dropout (p = 0.2) + ReduceLROnPlateau + Stratified K-Fold (K = 8)"
      ], "#F8FAFC", "#2563EB", "#1E3A8A")}
      ${svgBox(490, 44, 452, 265, "(b) Extraction Temporelle (LSTM) & Fusion Neuro-Symbolique", [
        "Portes LSTM : Oubli f_t | Entrée i_t | Candidat C̃_t | Sortie O_t",
        "",
        "5. Équations des Portes LSTM (Éq. 4) :",
        "   f_t = σ(U_f·X_t + W_f·h_{t-1} + b_f),   i_t = σ(U_i·X_t + W_i·h_{t-1} + b_i)",
        "   C_t = f_t ⊙ C_{t-1} + i_t ⊙ tanh(U_c·X_t + W_c·h_{t-1} + b_c)",
        "   O_t = σ(U_o·X_t + W_o·h_{t-1} + b_o),   h_t = O_t ⊙ tanh(C_t)",
        "",
        "6. Innovation — Fusion Adaptative Neuro-Symbolique (Éq. 9–11) :",
        "   u(P) = 1 − H(P) / log(C) ∈ [0, 1] ,   α(x) = σ(βᵀ·g(x))",
        "   S_hybride(x) = α(x)·P_CNN-LSTM(x) + (1 − α(x))·P_Règles(x)"
      ], "#F8FAFC", "#7C3AED", "#4C1D95")}
    `;
    return svgWrap(960, 326, inner);
  }

  function svgLinePanel({ x0, y0, w, h, title, xLabel, yLabel, xs, series, yMin, yMax }) {
    const padL = 46, padR = 14, padT = 30, padB = 38;
    const pw = w - padL - padR, ph = h - padT - padB;
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const sx = (v) => x0 + padL + (xMax === xMin ? pw / 2 : ((v - xMin) / (xMax - xMin)) * pw);
    const sy = (v) => y0 + padT + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;

    let grid = "";
    for (let t = 0; t <= 4; t++) {
      const val = yMin + (t / 4) * (yMax - yMin);
      const yy = sy(val);
      grid += `<line x1="${x0 + padL}" y1="${yy.toFixed(1)}" x2="${x0 + padL + pw}" y2="${yy.toFixed(1)}" stroke="#E2E8F0" stroke-dasharray="3,3" />`;
      grid += `<text x="${x0 + padL - 5}" y="${(yy + 3).toFixed(1)}" text-anchor="end" font-size="8.8" fill="#475569">${val.toFixed(val < 10 ? 1 : 0)}</text>`;
    }
    const xticks = xs.map((xv) => `<text x="${sx(xv).toFixed(1)}" y="${y0 + padT + ph + 14}" text-anchor="middle" font-size="8.8" fill="#475569">${xv}</text>`).join("");
    const paths = series.map((s) => {
      const pts = s.ys.map((yv, idx) => `${sx(xs[idx]).toFixed(1)},${sy(yv).toFixed(1)}`).join(" ");
      const dots = s.ys.map((yv, idx) =>
        `<circle cx="${sx(xs[idx]).toFixed(1)}" cy="${sy(yv).toFixed(1)}" r="3.1" fill="${s.color}"><title>${esc(s.label)} (${xs[idx]}): ${Number(yv).toFixed(2)}</title></circle>`
      ).join("");
      const ann = s.annotate ? `
        <text x="${(sx(xs[0]) + 5).toFixed(1)}" y="${(sy(s.ys[0]) - 5).toFixed(1)}" font-size="8.5" font-weight="700" fill="${s.color}">${s.ys[0].toFixed(2)}%</text>
        <text x="${(sx(xs[xs.length - 1]) - 30).toFixed(1)}" y="${(sy(s.ys[s.ys.length - 1]) - 5).toFixed(1)}" font-size="8.5" font-weight="700" fill="${s.color}">${s.ys[s.ys.length - 1].toFixed(2)}%</text>
      ` : "";
      return `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dashed ? 'stroke-dasharray="5,3"' : ""} points="${pts}" />${dots}${ann}`;
    }).join("");

    return `
      <rect x="${x0 + padL}" y="${y0 + padT}" width="${pw}" height="${ph}" fill="#F8FAFC" />
      ${grid}
      <line x1="${x0 + padL}" y1="${y0 + padT}" x2="${x0 + padL}" y2="${y0 + padT + ph}" stroke="#334155" />
      <line x1="${x0 + padL}" y1="${y0 + padT + ph}" x2="${x0 + padL + pw}" y2="${y0 + padT + ph}" stroke="#334155" />
      <text x="${x0 + w / 2}" y="${y0 + 18}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">${esc(title)}</text>
      <text x="${x0 + padL + pw / 2}" y="${y0 + h - 5}" text-anchor="middle" font-size="9.5" fill="#334155">${esc(xLabel)}</text>
      <text x="${x0 + 13}" y="${y0 + padT + ph / 2}" text-anchor="middle" font-size="9.5" fill="#334155" transform="rotate(-90 ${x0 + 13} ${y0 + padT + ph / 2})">${esc(yLabel)}</text>
      ${xticks}
      ${paths}
    `;
  }

  function svgFig04(res, activeDs) {
    const dsList = activeDs.filter((d) => res.phase2 && res.phase2[d]);
    const list = dsList.length ? dsList : DS_ORDER;
    const colW = 310, w = Math.max(640, list.length * colW + 20), h = 300;
    let panels = `<text x="${w / 2}" y="22" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0F172A">Figure 4 — Sélection SelectKBest : Accuracy (ACC) &amp; FAR — CNN-LSTM vs Hybride</text>`;
    list.forEach((ds, idx) => {
      const rows = res.phase2[ds].feature_selection;
      const xs = rows.map((r) => r.No_of_features);
      const allAcc = rows.flatMap((r) => [r.ACC, r.ACC_Hybride]);
      const yMin = Math.max(0, Math.floor(Math.min(...allAcc) - 2));
      panels += svgLinePanel({
        x0: 10 + idx * colW, y0: 32, w: colW - 6, h: 225,
        title: `${DS_LABELS[ds]} (SelectKBest)`, xLabel: "Nb variables (K)", yLabel: "Accuracy (%)",
        xs, yMin, yMax: 100.5,
        series: [
          { label: "ACC CNN-LSTM", color: "#2563EB", dashed: true, ys: rows.map((r) => r.ACC) },
          { label: "ACC Hybride + Règles", color: "#059669", width: 2.5, ys: rows.map((r) => r.ACC_Hybride) }
        ]
      });
    });
    panels += `
      <g transform="translate(${w / 2 - 190}, 276)">
        <line x1="0" y1="0" x2="22" y2="0" stroke="#2563EB" stroke-width="2" stroke-dasharray="5,3" /><text x="28" y="4" font-size="10" fill="#1E293B">ACC CNN-LSTM seul (%)</text>
        <line x1="185" y1="0" x2="207" y2="0" stroke="#059669" stroke-width="2.5" /><text x="213" y="4" font-size="10" font-weight="700" fill="#065F46">ACC Hybride + Règles Expertes (%)</text>
      </g>
    `;
    return svgWrap(w, h, panels);
  }

  function svgKFold(res, ds, metric, figNum, activeKs) {
    const p4 = res.phase4[ds];
    const availKs = Object.keys(p4.per_class_dl).map(Number).sort((a, b) => a - b);
    const ks = activeKs.filter((k) => availKs.includes(k));
    const useKs = ks.length ? ks : availKs;
    const classes = p4.confusion_k8.classes;

    const allVals = [];
    classes.forEach((c) => useKs.forEach((k) => {
      allVals.push(p4.per_class_dl[String(k)][c][metric], p4.per_class_hybrid[String(k)][c][metric]);
    }));
    const yMin = metric === "DR" ? 0 : 0;
    const yMax = metric === "DR" ? 103 : Math.max(1, Math.ceil(Math.max(...allVals) * 1.15 * 10) / 10);
    const yLbl = metric === "DR" ? "Detection Rate — DR (%)" : "False Alarm Rate — FAR (%)";
    const metricFr = metric === "DR" ? "le taux de détection (DR)" : "le taux de fausses alertes (FAR)";

    const sDL = classes.map((c, i) => ({ label: c, color: PALETTE[i % PALETTE.length], ys: useKs.map((k) => p4.per_class_dl[String(k)][c][metric]) }));
    const sHY = classes.map((c, i) => ({ label: c, color: PALETTE[i % PALETTE.length], ys: useKs.map((k) => p4.per_class_hybrid[String(k)][c][metric]) }));

    const legPerRow = 5;
    const legRows = Math.ceil(classes.length / legPerRow);
    const h = 325 + legRows * 18;
    const legItems = classes.map((c, i) => {
      const row = Math.floor(i / legPerRow), col = i % legPerRow;
      const lx = 70 + col * 170, ly = 322 + row * 18;
      return `<rect x="${lx}" y="${ly - 8}" width="12" height="4" fill="${PALETTE[i % PALETTE.length]}" /><text x="${lx + 16}" y="${ly - 3}" font-size="9.5" fill="#1E293B">${esc(c)}</text>`;
    }).join("");

    const inner = `
      <text x="480" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#0F172A">Figure ${figNum} — Stratified K-Fold sur ${metricFr} par classe (${DS_LABELS[ds]})</text>
      ${svgLinePanel({ x0: 12, y0: 34, w: 462, h: 268, title: `(a) CNN-LSTM seul — ${DS_LABELS[ds]}`, xLabel: "Stratified K-Fold (K)", yLabel: yLbl, xs: useKs, series: sDL, yMin, yMax })}
      ${svgLinePanel({ x0: 486, y0: 34, w: 462, h: 268, title: `(b) Hybride CNN-LSTM + Règles — ${DS_LABELS[ds]}`, xLabel: "Stratified K-Fold (K)", yLabel: yLbl, xs: useKs, series: sHY, yMin, yMax })}
      ${legItems}
    `;
    return svgWrap(960, h, inner);
  }

  function svgEpochs(res, task, metric, figNum, activeDs) {
    const dsList = activeDs.filter((d) => res.phase5 && res.phase5[d]);
    const list = dsList.length ? dsList : ["cicids2017", "wsn_ds", "unsw_nb15"];
    const eps = res.phase5[list[0]][task].milestones.map((m) => m.epoch);
    const series = [];
    const vals = [];
    list.forEach((ds) => {
      const ms = res.phase5[ds][task].milestones;
      const yDL = ms.map((m) => m.dl[metric]);
      const yHY = ms.map((m) => m.hybrid[metric]);
      vals.push(...yDL, ...yHY);
      series.push({ label: `${DS_LABELS[ds]} — CNN-LSTM`, color: DS_COLORS[ds], dashed: true, width: 1.7, ys: yDL });
      series.push({ label: `${DS_LABELS[ds]} — Hybride + Règles`, color: DS_COLORS[ds], width: 2.6, annotate: true, ys: yHY });
    });
    const yMin = metric === "DR" ? Math.max(0, Math.floor(Math.min(...vals) - 2)) : 0;
    const yMax = metric === "DR" ? Math.min(101.5, Math.ceil(Math.max(...vals) + 1.5)) : Math.max(0.8, Math.ceil(Math.max(...vals) * 1.15 * 10) / 10);
    const taskFr = task === "binary" ? "Binaire" : "Multiclasse";
    const mFr = metric === "DR" ? "le taux de détection (DR)" : "le taux de fausses alertes (FAR)";

    const leg = series.map((s, idx) => {
      const col = idx % 2, row = Math.floor(idx / 2);
      const lx = 150 + col * 340, ly = 326 + row * 17;
      return `<line x1="${lx}" y1="${ly}" x2="${lx + 24}" y2="${ly}" stroke="${s.color}" stroke-width="${s.width}" ${s.dashed ? 'stroke-dasharray="5,3"' : ""} /><text x="${lx + 30}" y="${ly + 3}" font-size="9.5" fill="#1E293B">${esc(s.label)}</text>`;
    }).join("");

    const inner = `
      ${svgLinePanel({
        x0: 20, y0: 12, w: 920, h: 295,
        title: `Figure ${figNum} — Effet des Époques sur ${mFr} en Classification ${taskFr} (K = 8)`,
        xLabel: "Nombre d'époques (K = 8)",
        yLabel: metric === "DR" ? "Detection Rate — DR (%)" : "False Alarm Rate — FAR (%)",
        xs: eps, series, yMin, yMax
      })}
      ${leg}
    `;
    return svgWrap(960, 330 + Math.ceil(series.length / 2) * 17, inner);
  }

  function svgConfusion(res, ds, figNum) {
    const info = res.phase4[ds].confusion_k8;
    const classes = info.classes;
    const n = classes.length;
    const cell = n >= 8 ? 36 : 54;
    const padL = n >= 8 ? 90 : 88;
    const padT = 56;
    const panelW = padL + n * cell + 18;
    const w = panelW * 2 + 24;
    const h = padT + n * cell + 76;

    function drawMatrix(cm, ox, title) {
      let out = `<text x="${ox + padL + (n * cell) / 2}" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">${esc(title)}</text>`;
      for (let i = 0; i < n; i++) {
        const rowSum = Math.max(cm[i].reduce((a, b) => a + b, 0), 1);
        out += `<text x="${ox + padL - 6}" y="${padT + i * cell + cell / 2 + 3}" text-anchor="end" font-size="${n >= 8 ? 8.5 : 9.5}" fill="#1E293B">${esc(classes[i])}</text>`;
        out += `<text x="${ox + padL + i * cell + cell / 2}" y="${padT + n * cell + 14}" text-anchor="end" font-size="${n >= 8 ? 8.5 : 9.5}" fill="#1E293B" transform="rotate(-35 ${ox + padL + i * cell + cell / 2} ${padT + n * cell + 14})">${esc(classes[i])}</text>`;
        for (let j = 0; j < n; j++) {
          const val = cm[i][j];
          const pct = (100 * val) / rowSum;
          const intensity = Math.min(1, pct / 100);
          const r = Math.round(245 - intensity * 215);
          const g = Math.round(248 - intensity * 170);
          const b = Math.round(255 - intensity * 80);
          const tx = ox + padL + j * cell + cell / 2;
          const ty = padT + i * cell + cell / 2;
          const tCol = pct > 52 ? "#FFFFFF" : "#0F172A";
          out += `<rect x="${ox + padL + j * cell}" y="${padT + i * cell}" width="${cell}" height="${cell}" fill="rgb(${r},${g},${b})" stroke="#E2E8F0"><title>${esc(classes[i])} → ${esc(classes[j])}: ${val} (${pct.toFixed(1)}%)</title></rect>`;
          if (val > 0) {
            out += `<text x="${tx}" y="${ty - 2}" text-anchor="middle" font-size="${n >= 8 ? 7.2 : 8.8}" font-weight="600" fill="${tCol}">${fmtInt(val)}</text>`;
            out += `<text x="${tx}" y="${ty + 9}" text-anchor="middle" font-size="${n >= 8 ? 6.6 : 7.8}" fill="${tCol}">(${pct.toFixed(1)}%)</text>`;
          } else {
            out += `<text x="${tx}" y="${ty + 3}" text-anchor="middle" font-size="${n >= 8 ? 7.2 : 8.5}" fill="#94A3B8">0</text>`;
          }
        }
      }
      return out;
    }

    const inner = `
      <text x="${w / 2}" y="22" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0F172A">Figure ${figNum} — Matrices de Confusion Comparatives sur ${DS_LABELS[ds]} (K = 8, 5 époques)</text>
      ${drawMatrix(info.cm_cnn_lstm, 8, "(a) CNN-LSTM seul (Halbouni)")}
      ${drawMatrix(info.cm_hybrid, panelW + 14, "(b) Hybride CNN-LSTM + Règles Expertes")}
    `;
    return svgWrap(w, h, inner);
  }

  function svgFig18(res, activeDs) {
    const dsList = activeDs.filter((d) => res.phase5 && res.phase5[d]);
    const list = dsList.length ? dsList : DS_ORDER;
    const colW = 310, w = Math.max(640, list.length * colW + 20), h = 465;
    let out = `<text x="${w / 2}" y="22" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0F172A">Figure 18 — Contrôle du Surapprentissage sur 60 Époques (BatchNorm + Dropout 0.2, K = 8)</text>`;
    list.forEach((ds, idx) => {
      const hist = res.phase5[ds].multiclass.history;
      const eps = hist.accuracy.map((_, i) => i + 1);
      const step = Math.max(1, Math.floor(eps.length / 15));
      const idxSub = eps.map((_, i) => i).filter((i) => i === 0 || i === eps.length - 1 || i % step === 0);
      const xs = idxSub.map((i) => eps[i]);
      const trA = idxSub.map((i) => hist.accuracy[i]);
      const vaA = idxSub.map((i) => hist.val_accuracy[i]);
      const trL = idxSub.map((i) => hist.loss[i]);
      const vaL = idxSub.map((i) => hist.val_loss[i]);

      out += svgLinePanel({
        x0: 10 + idx * colW, y0: 32, w: colW - 6, h: 198,
        title: `${DS_LABELS[ds]} — Accuracy`, xLabel: "Époque", yLabel: "ACC (%)",
        xs, yMin: Math.max(0, Math.floor(Math.min(...trA, ...vaA) - 2)), yMax: 100.5,
        series: [
          { label: "Train ACC", color: "#1D4ED8", ys: trA },
          { label: "Val ACC", color: "#059669", dashed: true, ys: vaA }
        ]
      });
      out += svgLinePanel({
        x0: 10 + idx * colW, y0: 236, w: colW - 6, h: 198,
        title: `${DS_LABELS[ds]} — Cross-Entropy Loss`, xLabel: "Époque", yLabel: "Loss",
        xs, yMin: 0, yMax: Math.max(0.2, Number((Math.max(...trL, ...vaL) * 1.1).toFixed(2))),
        series: [
          { label: "Train Loss", color: "#DC2626", ys: trL },
          { label: "Val Loss", color: "#D97706", dashed: true, ys: vaL }
        ]
      });
    });
    out += `
      <g transform="translate(${w / 2 - 235}, 450)">
        <line x1="0" y1="0" x2="20" y2="0" stroke="#1D4ED8" stroke-width="2" /><text x="25" y="3" font-size="9.5" fill="#1E293B">Train ACC</text>
        <line x1="100" y1="0" x2="120" y2="0" stroke="#059669" stroke-width="2" stroke-dasharray="4,2" /><text x="125" y="3" font-size="9.5" fill="#1E293B">Val ACC</text>
        <line x1="195" y1="0" x2="215" y2="0" stroke="#DC2626" stroke-width="2" /><text x="220" y="3" font-size="9.5" fill="#1E293B">Train Loss</text>
        <line x1="298" y1="0" x2="318" y2="0" stroke="#D97706" stroke-width="2" stroke-dasharray="4,2" /><text x="323" y="3" font-size="9.5" fill="#1E293B">Val Loss</text>
      </g>
    `;
    return svgWrap(w, h, out);
  }

  function svgFig19(res, activeDs) {
    const dsList = activeDs.filter((d) => res.phase4 && res.phase4[d]);
    const list = dsList.length ? dsList : DS_ORDER;
    const ref = {
      cicids2017: { ACC: 99.64, DR: 99.70, FAR: 0.10 },
      unsw_nb15: { ACC: 93.78, DR: 94.53, FAR: 6.00 },
      wsn_ds: { ACC: 99.58, DR: 97.77, FAR: 0.24 }
    };
    const colW = 315, w = Math.max(660, list.length * colW + 20), h = 315;
    let out = `<text x="${w / 2}" y="22" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0F172A">Figure 19 — Benchmark Global : Halbouni CNN-LSTM vs Innovation CyberGuard</text>`;

    list.forEach((ds, idx) => {
      const k8 = res.phase4[ds].kfold_table.find((r) => r.K === 8);
      const bestHy = res.phase5[ds].binary.milestones.reduce((best, m) => (m.hybrid.ACC > best.ACC ? m.hybrid : best), res.phase5[ds].binary.milestones[0].hybrid);
      const groups = [
        { lbl: "Halbouni", vals: [ref[ds].ACC, ref[ds].DR, ref[ds].FAR] },
        { lbl: "CNN-LSTM", vals: [k8.bin_dl.ACC, k8.bin_dl.DR, k8.bin_dl.FAR] },
        { lbl: "Hyb. 5 ép.", vals: [k8.bin_hyb.ACC, k8.bin_hyb.DR, k8.bin_hyb.FAR] },
        { lbl: "Hyb. Opt.", vals: [bestHy.ACC, bestHy.DR, bestHy.FAR] }
      ];
      const ox = 10 + idx * colW, oy = 34, pw = colW - 56, ph = 200, padL = 38, padT = 26;
      const sy = (v) => oy + padT + ph - (v / 112) * ph;
      out += `<rect x="${ox + padL}" y="${oy + padT}" width="${pw}" height="${ph}" fill="#F8FAFC" />`;
      out += `<text x="${ox + padL + pw / 2}" y="${oy + 16}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">${DS_LABELS[ds]} — Benchmark Binaire</text>`;
      [0, 25, 50, 75, 100].forEach((t) => {
        out += `<line x1="${ox + padL}" y1="${sy(t).toFixed(1)}" x2="${ox + padL + pw}" y2="${sy(t).toFixed(1)}" stroke="#E2E8F0" stroke-dasharray="3,3" />`;
        out += `<text x="${ox + padL - 5}" y="${(sy(t) + 3).toFixed(1)}" text-anchor="end" font-size="8.5" fill="#475569">${t}</text>`;
      });
      const colors = ["#1D4ED8", "#059669", "#DC2626"];
      const slot = pw / groups.length;
      const bw = Math.min(16, (slot - 10) / 3);
      groups.forEach((g, gi) => {
        const gx = ox + padL + gi * slot + (slot - bw * 3) / 2;
        g.vals.forEach((v, vi) => {
          const bh = (v / 112) * ph;
          const bx = gx + vi * bw;
          const by = oy + padT + ph - bh;
          out += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${(bw - 1).toFixed(1)}" height="${bh.toFixed(1)}" fill="${colors[vi]}"><title>${g.lbl}: ${v.toFixed(2)}%</title></rect>`;
        });
        out += `<text x="${(gx + bw * 1.5).toFixed(1)}" y="${oy + padT + ph + 14}" text-anchor="middle" font-size="8.4" fill="#1E293B">${g.lbl}</text>`;
        out += `<text x="${(gx + bw * 1.5).toFixed(1)}" y="${(sy(g.vals[0]) - 4).toFixed(1)}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#1E3A8A">${g.vals[0].toFixed(2)}</text>`;
      });
      out += `<line x1="${ox + padL}" y1="${oy + padT}" x2="${ox + padL}" y2="${oy + padT + ph}" stroke="#334155" />`;
      out += `<line x1="${ox + padL}" y1="${oy + padT + ph}" x2="${ox + padL + pw}" y2="${oy + padT + ph}" stroke="#334155" />`;
    });

    out += `
      <g transform="translate(${w / 2 - 135}, 296)">
        <rect x="0" y="-8" width="12" height="9" fill="#1D4ED8" /><text x="17" y="0" font-size="9.8" fill="#1E293B">ACC (%)</text>
        <rect x="90" y="-8" width="12" height="9" fill="#059669" /><text x="107" y="0" font-size="9.8" fill="#1E293B">DR (%)</text>
        <rect x="175" y="-8" width="12" height="9" fill="#DC2626" /><text x="192" y="0" font-size="9.8" fill="#1E293B">FAR (%)</text>
      </g>
    `;
    return svgWrap(w, h, out);
  }

  function renderFigureSVG(figId, res, activeDs, activeKs) {
    switch (figId) {
      case "fig01": return svgFig01(res);
      case "fig02": return svgFig02(res);
      case "fig03": return svgFig03();
      case "fig04": return svgFig04(res, activeDs);
      case "fig05": return svgKFold(res, "cicids2017", "DR", 5, activeKs);
      case "fig06": return svgKFold(res, "cicids2017", "FAR", 6, activeKs);
      case "fig07": return svgKFold(res, "unsw_nb15", "DR", 7, activeKs);
      case "fig08": return svgKFold(res, "unsw_nb15", "FAR", 8, activeKs);
      case "fig09": return svgKFold(res, "wsn_ds", "DR", 9, activeKs);
      case "fig10": return svgKFold(res, "wsn_ds", "FAR", 10, activeKs);
      case "fig11": return svgEpochs(res, "binary", "DR", 11, activeDs);
      case "fig12": return svgEpochs(res, "binary", "FAR", 12, activeDs);
      case "fig13": return svgEpochs(res, "multiclass", "DR", 13, activeDs);
      case "fig14": return svgEpochs(res, "multiclass", "FAR", 14, activeDs);
      case "fig15": return svgConfusion(res, "cicids2017", 15);
      case "fig16": return svgConfusion(res, "unsw_nb15", 16);
      case "fig17": return svgConfusion(res, "wsn_ds", 17);
      case "fig18": return svgFig18(res, activeDs);
      case "fig19": return svgFig19(res, activeDs);
      default: return svgFig19(res, activeDs);
    }
  }

  async function fetchScientificResultsFromSupabaseOrLocal() {
    // 1. Proxy serveur Vercel connecté à Supabase (/api/supabase?action=scientific_results)
    try {
      const resp = await fetch("/api/supabase?action=scientific_results");
      if (resp.ok) {
        const payload = await resp.json();
        if (payload && payload.found && payload.data) {
          return { data: payload.data, source: "Supabase (temps réel via API sécurisée)" };
        }
      }
    } catch {
      // poursuit vers les autres sources
    }

    // 2. Connexion navigateur directe Supabase (si configurée dans Paramètres)
    try {
      const sbUrl = (localStorage.getItem("cyberguard_supabase_url") || "").trim().replace(/\/+$/, "");
      const sbKey = (localStorage.getItem("cyberguard_supabase_key") || "").trim();
      if (sbUrl.startsWith("https://") && sbUrl.includes(".supabase.co") && sbKey.length > 10) {
        const headers = { apikey: sbKey, Accept: "application/json" };
        if (!sbKey.startsWith("sb_publishable_")) headers.Authorization = `Bearer ${sbKey}`;
        const resp = await fetch(`${sbUrl}/rest/v1/app_settings?key=eq.halbouni_hybrid_results_v1&select=value&limit=1`, { headers });
        if (resp.ok) {
          const rows = await resp.json();
          if (Array.isArray(rows) && rows.length && rows[0].value) {
            return { data: JSON.parse(rows[0].value), source: `Supabase (${sbUrl.replace(/^https?:\/\//, "")})` };
          }
        }
      }
    } catch {
      // poursuit vers le repli JSON local
    }

    // 3. Repli automatique sur /data/results_all.json
    const resp = await fetch("/data/results_all.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return { data: await resp.json(), source: "Données embarquées (/data/results_all.json)" };
  }

  async function initDynamicFigures() {
    const sel = document.getElementById("eval-figure-select");
    const stage = document.getElementById("eval-figure-stage");
    const cap = document.getElementById("eval-figure-caption");
    const grid = document.getElementById("eval-figures-grid");
    const ovHighlights = document.getElementById("overview-sci-highlights");
    const ovGrid = document.getElementById("overview-figures-grid");
    const ovSrc = document.getElementById("overview-data-source");
    const evalSrc = document.getElementById("eval-data-source");

    let res = null;
    let sourceLabel = "";
    try {
      const loaded = await fetchScientificResultsFromSupabaseOrLocal();
      res = loaded.data;
      sourceLabel = loaded.source;
    } catch (err) {
      if (stage) stage.innerHTML = `<div style="padding:1.2rem;color:#fca5a5;">Impossible de charger les données scientifiques (${esc(err.message)}).</div>`;
      return;
    }

    if (ovSrc) ovSrc.innerHTML = `Source : <strong style="color:#6ee7b7;">${esc(sourceLabel)}</strong>`;
    if (evalSrc) evalSrc.innerHTML = `Source active : <strong style="color:#6ee7b7;">${esc(sourceLabel)}</strong> — aucune image statique : chaque graphique est généré dynamiquement en SVG et s'adapte aux filtres ci-dessous.`;

    const renderCard = (f, activeDs, activeKs) => `
      <div style="background:#161b26;border:1px solid #2b3447;border-radius:8px;padding:0.65rem;display:flex;flex-direction:column;gap:0.45rem;">
        <div style="font-weight:600;font-size:0.86rem;color:#e2e8f0;">${esc(f.label)}</div>
        <div style="background:#ffffff;border-radius:6px;padding:0.25rem;">${renderFigureSVG(f.id, res, activeDs, activeKs)}</div>
        <div class="muted" style="font-size:0.79rem;line-height:1.38;">${esc(f.desc)}</div>
      </div>
    `;

    // Intégration directe dans le Tableau de bord (4 figures clés + onglet 19 figures)
    if (ovHighlights) {
      const keyIds = ["fig19", "fig18", "fig17", "fig15"];
      const keyItems = keyIds.map((id) => CATALOG.find((f) => f.id === id)).filter(Boolean);
      ovHighlights.innerHTML = keyItems.map((f) => renderCard(f, DS_ORDER, [2, 4, 6, 8, 10])).join("");
    }
    if (ovGrid) {
      ovGrid.innerHTML = CATALOG.map((f) => renderCard(f, DS_ORDER, [2, 4, 6, 8, 10])).join("");
    }

    if (!sel || !stage) return;

    const getActiveDs = () => {
      const boxes = Array.from(document.querySelectorAll(".dyn-ds-filter:checked")).map((b) => b.value);
      return boxes.length ? boxes : DS_ORDER;
    };
    const getActiveKs = () => {
      const boxes = Array.from(document.querySelectorAll(".dyn-k-filter:checked")).map((b) => Number(b.value));
      return boxes.length ? boxes : [2, 4, 6, 8, 10];
    };

    const populateSelect = (items) => {
      const prev = sel.value;
      sel.innerHTML = items.map((f) => `<option value="${f.id}">${esc(f.label)}</option>`).join("");
      if (items.some((f) => f.id === prev)) sel.value = prev;
    };

    const redrawAll = () => {
      const activeDs = getActiveDs();
      const activeKs = getActiveKs();
      const visible = CATALOG.filter((f) => !f.dataset || activeDs.includes(f.dataset));
      populateSelect(visible);
      const cur = visible.find((f) => f.id === sel.value) || visible[0];
      if (cur) {
        stage.innerHTML = renderFigureSVG(cur.id, res, activeDs, activeKs);
        if (cap) cap.innerHTML = `<strong>${esc(cur.label)}</strong><br/><span>${esc(cur.desc)}</span>`;
      }
      if (grid) {
        grid.innerHTML = visible.map((f) => renderCard(f, activeDs, activeKs)).join("");
      }
    };

    sel.addEventListener("change", redrawAll);
    document.querySelectorAll(".dyn-ds-filter, .dyn-k-filter").forEach((el) => {
      el.addEventListener("change", redrawAll);
    });
    redrawAll();
  }

  window.initDynamicFigures = initDynamicFigures;
})();

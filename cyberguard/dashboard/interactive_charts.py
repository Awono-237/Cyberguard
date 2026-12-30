"""Graphiques web 100 % interactifs (Altair / Vega-Lite natif Streamlit + schémas HTML/LaTeX).

Remplace les images raster blanches par des graphiques vectoriels interactifs (infobulles au survol,
adaptation native au thème Clair/Sombre, zoom et sélection dynamique) sans aucune image statique.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd

DS_LABELS = {"cicids2017": "CIC-IDS2017", "unsw_nb15": "UNSW-NB15", "wsn_ds": "WSN-DS"}
DS_ORDER = ["cicids2017", "unsw_nb15", "wsn_ds"]
DS_COLORS = {"CIC-IDS2017": "#3B82F6", "UNSW-NB15": "#EF4444", "WSN-DS": "#10B981"}

PALETTE = [
    "#3B82F6", "#EF4444", "#10B981", "#F59E0B", "#8B5CF6",
    "#06B6D4", "#EC4899", "#94A3B8", "#84CC16", "#F97316",
]


# =============================================================================
# 1. GRAPHES OPÉRATIONNELS TEMPS RÉEL (TABLEAU DE BORD SOC)
# =============================================================================

def alt_severity_bar(by_sev: dict[str, int]) -> alt.Chart | None:
    sev_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
    color_map = {
        "CRITICAL": "#EF4444",
        "HIGH": "#F97316",
        "MEDIUM": "#EAB308",
        "LOW": "#3B82F6",
        "INFO": "#64748B",
    }
    rows = [{"Gravité": s, "Alertes": int(by_sev[s])} for s in sev_order if s in by_sev]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=44)
        .encode(
            x=alt.X("Gravité:N", sort=sev_order, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Alertes:Q", title="Nombre d'alertes"),
            color=alt.Color(
                "Gravité:N",
                scale=alt.Scale(domain=list(color_map.keys()), range=list(color_map.values())),
                legend=None,
            ),
            tooltip=["Gravité", "Alertes"],
        )
        .properties(title="Alertes par niveau de gravité", height=270)
    )


def alt_origin_bar(by_orig: dict[str, int]) -> alt.Chart | None:
    if not by_orig:
        return None
    labels_fr = {
        "surveillance_reseau": "Surveillance réseau",
        "surveillance_web": "Surveillance web",
        "simulation": "Laboratoire isolé",
        "dataset": "Analyse fichier",
    }
    df = pd.DataFrame([
        {"Origine": labels_fr.get(k, k), "Détections": int(v)}
        for k, v in by_orig.items()
    ])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#3B82F6", size=44)
        .encode(
            x=alt.X("Origine:N", axis=alt.Axis(labelAngle=-15, title=None)),
            y=alt.Y("Détections:Q", title="Nombre de détections"),
            tooltip=["Origine", "Détections"],
        )
        .properties(title="Répartition des détections par canal", height=270)
    )


def alt_attack_categories(by_type: dict[str, int], top_n: int = 10) -> alt.Chart | None:
    if not by_type:
        return None
    items = sorted(by_type.items(), key=lambda kv: -kv[1])[:top_n]
    df = pd.DataFrame([{"Catégorie": k, "Alertes": int(v)} for k, v in items])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#14B8A6")
        .encode(
            y=alt.Y("Catégorie:N", sort="-x", title=None),
            x=alt.X("Alertes:Q", title="Nombre d'alertes"),
            tooltip=["Catégorie", "Alertes"],
        )
        .properties(title="Distribution par catégorie de menace", height=max(250, 28 * len(df) + 45))
    )


def alt_incidents_timeline(alerts: list[dict[str, Any]]) -> alt.Chart | None:
    if not alerts:
        return None
    df_al = pd.DataFrame(alerts)
    if "timestamp" not in df_al.columns:
        return None
    df_al["horodatage"] = pd.to_datetime(df_al["timestamp"], errors="coerce")
    df_al = df_al.dropna(subset=["horodatage"])
    if df_al.empty:
        return None
    occ_col = "occurrence_count" if "occurrence_count" in df_al.columns else None
    if occ_col:
        ts = df_al.assign(Tranche=df_al["horodatage"].dt.floor("min")).groupby("Tranche")[occ_col].sum().reset_index(name="Occurrences")
    else:
        ts = df_al.assign(Tranche=df_al["horodatage"].dt.floor("min")).groupby("Tranche").size().reset_index(name="Occurrences")
    return (
        alt.Chart(ts)
        .mark_area(
            line={"color": "#3B82F6", "strokeWidth": 2.2},
            point={"color": "#60A5FA", "size": 45},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(59,130,246,0.38)", offset=0),
                    alt.GradientStop(color="rgba(59,130,246,0.03)", offset=1),
                ],
                x1=1, x2=1, y1=1, y2=0,
            ),
        )
        .encode(
            x=alt.X("Tranche:T", title="Horodatage"),
            y=alt.Y("Occurrences:Q", title="Occurrences"),
            tooltip=[alt.Tooltip("Tranche:T", format="%d/%m %H:%M"), "Occurrences:Q"],
        )
        .properties(title="Évolution temporelle des incidents", height=270)
    )


def alt_mitre_techniques(alerts: list[dict[str, Any]], top_n: int = 8) -> alt.Chart | None:
    counts: dict[str, int] = {}
    for a in alerts:
        tid = str(a.get("mitre_technique_id") or "").strip()
        if not tid:
            continue
        tname = str(a.get("mitre_technique_name") or "").strip()
        lbl = f"{tid} — {tname[:26]}" if tname else tid
        counts[lbl] = counts.get(lbl, 0) + max(int(a.get("occurrence_count") or 1), 1)
    if not counts:
        return None
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top_n]
    df = pd.DataFrame([{"Technique MITRE": k, "Occurrences": v} for k, v in items])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#8B5CF6")
        .encode(
            y=alt.Y("Technique MITRE:N", sort="-x", title=None),
            x=alt.X("Occurrences:Q", title="Occurrences"),
            tooltip=["Technique MITRE", "Occurrences"],
        )
        .properties(title="Techniques MITRE ATT&CK observées", height=max(240, 30 * len(df) + 45))
    )


def alt_top_sources(alerts: list[dict[str, Any]], top_n: int = 8) -> alt.Chart | None:
    counts: dict[str, int] = {}
    for a in alerts:
        src = str(a.get("src_ip") or a.get("endpoint") or "").strip()
        if not src:
            continue
        counts[src] = counts.get(src, 0) + max(int(a.get("occurrence_count") or 1), 1)
    if not counts:
        return None
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top_n]
    df = pd.DataFrame([{"Source / IP": k, "Occurrences": v} for k, v in items])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#EC4899")
        .encode(
            y=alt.Y("Source / IP:N", sort="-x", title=None),
            x=alt.X("Occurrences:Q", title="Occurrences"),
            tooltip=["Source / IP", "Occurrences"],
        )
        .properties(title="Principales sources et adresses IP", height=max(240, 30 * len(df) + 45))
    )


def alt_confidence_dist(alerts: list[dict[str, Any]]) -> alt.Chart | None:
    vals: list[float] = []
    for a in alerts:
        try:
            c = float(a.get("confidence", 0.0))
            if 0.0 <= c <= 1.0:
                vals.append(round(c * 100.0, 1))
        except Exception:
            continue
    if not vals:
        return None
    df = pd.DataFrame({"Confiance (%)": vals})
    mean_c = float(np.mean(vals))
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#0EA5E9")
        .encode(
            x=alt.X("Confiance (%):Q", bin=alt.Bin(step=5, extent=[50, 100]), title="Indice de confiance (%)"),
            y=alt.Y("count():Q", title="Nombre d'alertes"),
            tooltip=[alt.Tooltip("Confiance (%):Q", bin=alt.Bin(step=5), title="Tranche (%)"), alt.Tooltip("count():Q", title="Alertes")],
        )
        .properties(title=f"Indice de confiance des détections (moy. {mean_c:.1f} %)", height=260)
    )


def alt_runs_activity(runs: list[dict[str, Any]], max_runs: int = 10) -> alt.Chart | None:
    if not runs:
        return None
    recent = list(reversed(runs[:max_runs]))
    df = pd.DataFrame([
        {
            "Session": f"#{r.get('id', i + 1)} · {str(r.get('source_name', ''))[:16]}",
            "Détections": int(r.get("detections_count") or 0),
            "Événements": int(r.get("events_count") or 0),
            "Moteur": str(r.get("engine_used") or ""),
        }
        for i, r in enumerate(recent)
    ])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#10B981")
        .encode(
            x=alt.X("Session:N", sort=None, axis=alt.Axis(labelAngle=-25, title=None)),
            y=alt.Y("Détections:Q", title="Détections"),
            tooltip=["Session", "Détections", "Événements", "Moteur"],
        )
        .properties(title="Activité des sessions d'analyse", height=260)
    )


# =============================================================================
# 2. FIGURES SCIENTIFIQUES INTERACTIVES (FIGURES 1 À 19 — ZÉRO IMAGE RASTER)
# =============================================================================

def render_fig01_methodology_ui(res: dict[str, Any]) -> None:
    import streamlit as st

    cl = res.get("cleaning", {})
    n_cic = int(cl.get("cicids2017", {}).get("cleaned_total_rows", 2230322))
    n_uns = int(cl.get("unsw_nb15", {}).get("cleaned_total_rows", 162745))
    n_wsn = int(cl.get("wsn_ds", {}).get("cleaned_total_rows", 365788))
    st.markdown(
        f"""
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0.75rem;margin:0.4rem 0 0.8rem 0;">
          <div style="background:rgba(59,130,246,0.12);border:1px solid rgba(59,130,246,0.45);border-radius:10px;padding:0.85rem;">
            <div style="font-weight:700;color:#60A5FA;margin-bottom:0.35rem;">1. Préparation &amp; Nettoyage</div>
            <div style="font-size:0.86rem;line-height:1.45;">
              • CIC-IDS2017 : <b>{n_cic:,}</b> flux uniques<br/>
              • UNSW-NB15 : <b>{n_uns:,}</b> flux uniques<br/>
              • WSN-DS : <b>{n_wsn:,}</b> flux uniques<br/>
              • Suppression stricte NaN / ±Inf / Doublons
            </div>
          </div>
          <div style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.45);border-radius:10px;padding:0.85rem;">
            <div style="font-weight:700;color:#34D399;margin-bottom:0.35rem;">2. Prétraitement Anti-Fuite</div>
            <div style="font-size:0.86rem;line-height:1.45;">
              • Encodage ordinal ajusté sur Train<br/>
              • Compression log + StandardScaler<br/>
              • Sélection SelectKBest (ANOVA F)<br/>
              • Split 80/20 + Stratified K-Fold (K=8)
            </div>
          </div>
          <div style="background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.45);border-radius:10px;padding:0.85rem;">
            <div style="font-weight:700;color:#FBBF24;margin-bottom:0.35rem;">3A. Branche CNN-LSTM (3 Blocs)</div>
            <div style="font-size:0.86rem;line-height:1.45;">
              • 3× [Conv1D + MaxPool + BatchNorm<br/>
              &nbsp;&nbsp;&nbsp;&nbsp;+ LSTM + Dropout(0.2)]<br/>
              • Filtres 16 → 32 → 64 · Optimiseur Adam<br/>
              • Sortie probabiliste Softmax P<sub>DL</sub>(x)
            </div>
          </div>
          <div style="background:rgba(236,72,153,0.12);border:1px solid rgba(236,72,153,0.45);border-radius:10px;padding:0.85rem;">
            <div style="font-weight:700;color:#F472B6;margin-bottom:0.35rem;">3B. Moteur de Règles Expertes</div>
            <div style="font-size:0.86rem;line-height:1.45;">
              • Couche 1 : Règles métier (LEACH, TTL, TCP)<br/>
              • Couche 2 : Clauses SI...ET...ALORS (Pr ≥ 85%)<br/>
              • Sortie symbolique P<sub>Règles</sub>(x) + couverture c(x)<br/>
              • Traçabilité complète par identifiant de règle
            </div>
          </div>
          <div style="background:rgba(139,92,246,0.15);border:1px solid rgba(139,92,246,0.5);border-radius:10px;padding:0.85rem;">
            <div style="font-weight:700;color:#A78BFA;margin-bottom:0.35rem;">4. Fusion Neuro-Symbolique</div>
            <div style="font-size:0.86rem;line-height:1.45;">
              • Porte adaptative α(x) = σ(βᵀ·g(x))<br/>
              • S(x) = α·P<sub>DL</sub>(x) + (1 − α)·P<sub>Règles</sub>(x)<br/>
              • Calibrage L-BFGS-B sur Validation<br/>
              • Décision optimale + justification SOC
            </div>
          </div>
        </div>
        """.replace(",", " "),
        unsafe_allow_html=True,
    )


def render_fig02_architecture_ui(res: dict[str, Any]) -> None:
    import streamlit as st

    p2 = res.get("phase2", {})
    k_c = p2.get("cicids2017", {}).get("optimal_k", 50)
    k_u = p2.get("unsw_nb15", {}).get("optimal_k", 42)
    k_w = p2.get("wsn_ds", {}).get("optimal_k", 18)
    st.markdown(
        f"""
        <div style="display:flex;flex-direction:column;gap:0.65rem;margin:0.4rem 0 0.8rem 0;">
          <div style="background:rgba(14,165,233,0.12);border:1px solid rgba(14,165,233,0.45);border-radius:8px;padding:0.65rem 0.9rem;">
            <strong style="color:#38BDF8;">Entrée Flux Réseau Normalisée :</strong> X ∈ ℝ<sup>F</sup> — Dimensions optimales retenues : <b>{k_c}</b> (CIC-IDS2017) · <b>{k_u}</b> (UNSW-NB15) · <b>{k_w}</b> (WSN-DS)
          </div>
          <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.65rem;">
            <div style="background:rgba(59,130,246,0.12);border:1px solid rgba(59,130,246,0.45);border-radius:8px;padding:0.75rem;">
              <div style="font-weight:700;color:#60A5FA;">Bloc 1 (Spatial + Temporel)</div>
              <div style="font-size:0.84rem;margin-top:0.3rem;">Conv1D <b>16</b> (k=3, ReLU) → MaxPool(2) → BatchNorm(0.9) → LSTM(<b>16</b>, seq=True) → Dropout(0.2)</div>
            </div>
            <div style="background:rgba(99,102,241,0.12);border:1px solid rgba(99,102,241,0.45);border-radius:8px;padding:0.75rem;">
              <div style="font-weight:700;color:#818CF8;">Bloc 2 (Hiérarchique)</div>
              <div style="font-size:0.84rem;margin-top:0.3rem;">Conv1D <b>32</b> (k=3, ReLU) → MaxPool(2) → BatchNorm(0.9) → LSTM(<b>32</b>, seq=True) → Dropout(0.2)</div>
            </div>
            <div style="background:rgba(139,92,246,0.12);border:1px solid rgba(139,92,246,0.45);border-radius:8px;padding:0.75rem;">
              <div style="font-weight:700;color:#A78BFA;">Bloc 3 (Synthèse + Tête FC)</div>
              <div style="font-size:0.84rem;margin-top:0.3rem;">Conv1D <b>64</b> (k=5, ReLU) → MaxPool(2) → BatchNorm(0.9) → LSTM(<b>64</b>, seq=False) → Dropout(0.2) → Dense Softmax</div>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:1.2fr 1fr;gap:0.65rem;">
            <div style="background:rgba(236,72,153,0.12);border:1px solid rgba(236,72,153,0.45);border-radius:8px;padding:0.75rem;">
              <div style="font-weight:700;color:#F472B6;">Branche Parallèle : Moteur de Règles Expertes</div>
              <div style="font-size:0.84rem;margin-top:0.3rem;">
                • <b>Couche 1 (Protocole Métier)</b> : signatures LEACH WSN, TTL/états TCP UNSW, rafales volumétriques CIC.<br/>
                • <b>Couche 2 (Clauses Symboliques)</b> : arbres bornés calibrés sur Train produisant P<sub>Règles</sub>(x).
              </div>
            </div>
            <div style="background:rgba(16,185,129,0.14);border:1px solid rgba(16,185,129,0.5);border-radius:8px;padding:0.75rem;">
              <div style="font-weight:700;color:#34D399;">Fusion Adaptative Neuro-Symbolique</div>
              <div style="font-size:0.84rem;margin-top:0.3rem;">
                α(x) = σ(βᵀ·g(x)) → <b>S(x) = α·P<sub>DL</sub>(x) + (1 − α)·P<sub>Règles</sub>(x)</b><br/>
                Décision optimale accompagnée de la règle déclenchée.
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_fig03_math_ui() -> None:
    import streamlit as st

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Extraction Spatiale (Conv1D, ReLU & BatchNorm)**")
        st.latex(r"Z_j = \mathrm{ReLU}\!\left(\sum_{i=1}^{k} w_i v_{j+i-1} + b\right) = \max(0,\, z_j)")
        st.latex(r"\hat{X} = \frac{X - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad \hat{Y} = \gamma \hat{X} + \beta")
    with c2:
        st.markdown("**Cellule LSTM (4 portes) & Fusion Neuro-Symbolique**")
        st.latex(r"C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t, \qquad h_t = O_t \odot \tanh(C_t)")
        st.latex(r"S_{\mathrm{hybride}}(x) = \alpha(x)\, P_{\mathrm{CNN\text{-}LSTM}}(x) + \big(1 - \alpha(x)\big)\, P_{\mathrm{R\grave{e}gles}}(x)")


def alt_fig04_selectkbest(res: dict[str, Any], datasets: list[str] | None = None) -> alt.Chart:
    ds_list = [d for d in (datasets or DS_ORDER) if d in res.get("phase2", {})] or DS_ORDER
    rows = []
    for ds in ds_list:
        for r in res["phase2"][ds]["feature_selection"]:
            rows.append({"Dataset": DS_LABELS[ds], "Variables (K)": int(r["No_of_features"]), "Modèle": "CNN-LSTM seul", "Accuracy (%)": float(r["ACC"]), "FAR (%)": float(r["FAR"])})
            rows.append({"Dataset": DS_LABELS[ds], "Variables (K)": int(r["No_of_features"]), "Modèle": "Hybride + Règles", "Accuracy (%)": float(r["ACC_Hybride"]), "FAR (%)": float(r["FAR_Hybride"])})
    df = pd.DataFrame(rows)
    base = (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("Variables (K):Q", title="Nombre de variables (K)"),
            y=alt.Y("Accuracy (%):Q", scale=alt.Scale(zero=False), title="Accuracy (%)"),
            color=alt.Color("Modèle:N", scale=alt.Scale(domain=["CNN-LSTM seul", "Hybride + Règles"], range=["#60A5FA", "#10B981"])),
            strokeDash=alt.StrokeDash("Modèle:N", scale=alt.Scale(domain=["CNN-LSTM seul", "Hybride + Règles"], range=[[5, 3], [1, 0]])),
            tooltip=["Dataset", "Variables (K)", "Modèle", alt.Tooltip("Accuracy (%):Q", format=".2f"), alt.Tooltip("FAR (%):Q", format=".2f")],
        )
        .properties(width=260, height=230)
    )
    return base.facet(column=alt.Column("Dataset:N", title=None)).resolve_scale(x="independent", y="independent")


def alt_kfold_per_class(
    res: dict[str, Any],
    dataset: str,
    metric: str,
    k_values: list[int] | None = None,
) -> alt.Chart:
    p4 = res["phase4"][dataset]
    avail_ks = sorted(int(k) for k in p4["per_class_dl"].keys())
    ks = [k for k in (k_values or avail_ks) if k in avail_ks] or avail_ks
    classes = p4["confusion_k8"]["classes"]
    rows = []
    for panel_lbl, src in [("CNN-LSTM seul", p4["per_class_dl"]), ("Hybride + Règles", p4["per_class_hybrid"])]:
        for k in ks:
            for cls in classes:
                rows.append({
                    "Approche": panel_lbl,
                    "K": int(k),
                    "Classe": cls,
                    "Score (%)": float(src[str(k)][cls][metric]),
                })
    df = pd.DataFrame(rows)
    y_title = "Detection Rate — DR (%)" if metric == "DR" else "False Alarm Rate — FAR (%)"
    y_scale = alt.Scale(domain=[0, 102]) if metric == "DR" else alt.Scale(zero=True)
    return (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("K:O", title="Plis Stratified K-Fold (K)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Score (%):Q", scale=y_scale, title=y_title),
            color=alt.Color("Classe:N", scale=alt.Scale(range=PALETTE)),
            tooltip=["Approche", "Classe", "K", alt.Tooltip("Score (%):Q", format=".2f")],
        )
        .properties(width=340, height=265)
        .facet(column=alt.Column("Approche:N", title=f"{DS_LABELS[dataset]} — Comparaison par classe"))
    )


def alt_epoch_curve(
    res: dict[str, Any],
    task: str,
    metric: str,
    datasets: list[str] | None = None,
) -> alt.Chart:
    ds_list = [d for d in (datasets or ["cicids2017", "wsn_ds", "unsw_nb15"]) if d in res.get("phase5", {})] or ["cicids2017", "wsn_ds", "unsw_nb15"]
    rows = []
    for ds in ds_list:
        for m in res["phase5"][ds][task]["milestones"]:
            rows.append({"Dataset": DS_LABELS[ds], "Époque": int(m["epoch"]), "Approche": "CNN-LSTM seul", "Valeur (%)": float(m["dl"][metric])})
            rows.append({"Dataset": DS_LABELS[ds], "Époque": int(m["epoch"]), "Approche": "Hybride + Règles", "Valeur (%)": float(m["hybrid"][metric])})
    df = pd.DataFrame(rows)
    y_title = "Detection Rate — DR (%)" if metric == "DR" else "False Alarm Rate — FAR (%)"
    return (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.4)
        .encode(
            x=alt.X("Époque:Q", title="Nombre d'époques (K = 8)"),
            y=alt.Y("Valeur (%):Q", scale=alt.Scale(zero=(metric == "FAR")), title=y_title),
            color=alt.Color("Dataset:N", scale=alt.Scale(domain=list(DS_COLORS.keys()), range=list(DS_COLORS.values()))),
            strokeDash=alt.StrokeDash("Approche:N", scale=alt.Scale(domain=["CNN-LSTM seul", "Hybride + Règles"], range=[[5, 3], [1, 0]])),
            tooltip=["Dataset", "Approche", "Époque", alt.Tooltip("Valeur (%):Q", format=".2f")],
        )
        .properties(height=300)
    )


def alt_confusion_matrix_pair(res: dict[str, Any], dataset: str) -> alt.Chart:
    cm_info = res["phase4"][dataset]["confusion_k8"]
    classes = cm_info["classes"]
    rows = []
    for panel_lbl, raw in [("CNN-LSTM seul", cm_info["cm_cnn_lstm"]), ("Hybride + Règles", cm_info["cm_hybrid"])]:
        cm = np.array(raw, dtype=int)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        pct = 100.0 * cm / row_sums
        for i, true_c in enumerate(classes):
            for j, pred_c in enumerate(classes):
                rows.append({
                    "Approche": panel_lbl,
                    "Classe réelle": true_c,
                    "Classe prédite": pred_c,
                    "Effectif": int(cm[i, j]),
                    "Taux (%)": round(float(pct[i, j]), 1),
                    "Label": f"{pct[i, j]:.1f}%" if cm[i, j] > 0 else "0",
                })
    df = pd.DataFrame(rows)
    sz = 330 if len(classes) >= 8 else 270
    base = alt.Chart(df).encode(
        x=alt.X("Classe prédite:N", sort=classes, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("Classe réelle:N", sort=classes),
    )
    heat = base.mark_rect(stroke="#1E293B", strokeWidth=0.6).encode(
        color=alt.Color("Taux (%):Q", scale=alt.Scale(scheme="blues", domain=[0, 100]), title="Rappel (%)"),
        tooltip=["Approche", "Classe réelle", "Classe prédite", "Effectif", alt.Tooltip("Taux (%):Q", format=".1f")],
    )
    text = base.mark_text(fontSize=9 if len(classes) >= 8 else 10.5, fontWeight="bold").encode(
        text="Label:N",
        color=alt.condition(alt.datum["Taux (%)"] > 50, alt.value("#FFFFFF"), alt.value("#0F172A")),
    )
    return (heat + text).properties(width=sz, height=sz).facet(column=alt.Column("Approche:N", title=f"Matrices de confusion — {DS_LABELS[dataset]}"))


def alt_fig18_anti_overfitting(res: dict[str, Any], datasets: list[str] | None = None) -> alt.Chart:
    ds_list = [d for d in (datasets or DS_ORDER) if d in res.get("phase5", {})] or DS_ORDER
    rows = []
    for ds in ds_list:
        hist = res["phase5"][ds]["multiclass"]["history"]
        for idx, (tr_a, va_a, tr_l, va_l) in enumerate(zip(hist["accuracy"], hist["val_accuracy"], hist["loss"], hist["val_loss"]), start=1):
            rows.append({"Dataset": DS_LABELS[ds], "Époque": idx, "Mesure": "Accuracy (%)", "Courbe": "Entraînement", "Valeur": float(tr_a)})
            rows.append({"Dataset": DS_LABELS[ds], "Époque": idx, "Mesure": "Accuracy (%)", "Courbe": "Validation", "Valeur": float(va_a)})
            rows.append({"Dataset": DS_LABELS[ds], "Époque": idx, "Mesure": "Perte (Loss)", "Courbe": "Entraînement", "Valeur": float(tr_l)})
            rows.append({"Dataset": DS_LABELS[ds], "Époque": idx, "Mesure": "Perte (Loss)", "Courbe": "Validation", "Valeur": float(va_l)})
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("Époque:Q", title="Époque (1–60)"),
            y=alt.Y("Valeur:Q", scale=alt.Scale(zero=False), title=None),
            color=alt.Color("Courbe:N", scale=alt.Scale(domain=["Entraînement", "Validation"], range=["#3B82F6", "#10B981"])),
            strokeDash=alt.StrokeDash("Courbe:N", scale=alt.Scale(domain=["Entraînement", "Validation"], range=[[1, 0], [5, 3]])),
            tooltip=["Dataset", "Mesure", "Courbe", "Époque", alt.Tooltip("Valeur:Q", format=".3f")],
        )
        .properties(width=240, height=165)
        .facet(row=alt.Row("Mesure:N", title=None), column=alt.Column("Dataset:N", title=None))
        .resolve_scale(y="independent")
    )


def alt_fig19_global_benchmark(res: dict[str, Any], datasets: list[str] | None = None) -> alt.Chart:
    ds_list = [d for d in (datasets or DS_ORDER) if d in res.get("phase4", {})] or DS_ORDER
    ref = {
        "cicids2017": {"ACC": 99.64, "DR": 99.70, "FAR": 0.10},
        "unsw_nb15": {"ACC": 93.78, "DR": 94.53, "FAR": 6.00},
        "wsn_ds": {"ACC": 99.58, "DR": 97.77, "FAR": 0.24},
    }
    order = ["Halbouni (2022)", "CNN-LSTM seul", "Hybride (5 ép.)", "Hybride (Opt.)"]
    rows = []
    for ds in ds_list:
        k8 = next(r for r in res["phase4"][ds]["kfold_table"] if r["K"] == 8)
        best_hy = max(res["phase5"][ds]["binary"]["milestones"], key=lambda m: m["hybrid"]["ACC"])["hybrid"]
        pairs = [
            ("Halbouni (2022)", ref[ds]),
            ("CNN-LSTM seul", k8["bin_dl"]),
            ("Hybride (5 ép.)", k8["bin_hyb"]),
            ("Hybride (Opt.)", best_hy),
        ]
        for model_lbl, metrics in pairs:
            for met in ("ACC", "DR", "FAR"):
                rows.append({
                    "Dataset": DS_LABELS[ds],
                    "Modèle": model_lbl,
                    "Métrique": f"{met} (%)",
                    "Score (%)": float(metrics[met]),
                })
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Modèle:N", sort=order, axis=alt.Axis(labelAngle=-20, title=None)),
            xOffset=alt.XOffset("Métrique:N", sort=["ACC (%)", "DR (%)", "FAR (%)"]),
            y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[0, 105]), title="Pourcentage (%)"),
            color=alt.Color(
                "Métrique:N",
                scale=alt.Scale(domain=["ACC (%)", "DR (%)", "FAR (%)"], range=["#3B82F6", "#10B981", "#EF4444"]),
            ),
            tooltip=["Dataset", "Modèle", "Métrique", alt.Tooltip("Score (%):Q", format=".2f")],
        )
        .properties(width=255, height=245)
        .facet(column=alt.Column("Dataset:N", title=None))
    )


def build_altair_scientific_figure(
    fig_id: str,
    res: dict[str, Any],
    *,
    datasets: list[str] | None = None,
    k_values: list[int] | None = None,
) -> alt.Chart | None:
    """Retourne un graphique web Altair interactif pour les figures de données (fig04..fig19)."""
    dispatch: dict[str, Any] = {
        "fig04": lambda: alt_fig04_selectkbest(res, datasets=datasets),
        "fig05": lambda: alt_kfold_per_class(res, "cicids2017", "DR", k_values=k_values),
        "fig06": lambda: alt_kfold_per_class(res, "cicids2017", "FAR", k_values=k_values),
        "fig07": lambda: alt_kfold_per_class(res, "unsw_nb15", "DR", k_values=k_values),
        "fig08": lambda: alt_kfold_per_class(res, "unsw_nb15", "FAR", k_values=k_values),
        "fig09": lambda: alt_kfold_per_class(res, "wsn_ds", "DR", k_values=k_values),
        "fig10": lambda: alt_kfold_per_class(res, "wsn_ds", "FAR", k_values=k_values),
        "fig11": lambda: alt_epoch_curve(res, "binary", "DR", datasets=datasets),
        "fig12": lambda: alt_epoch_curve(res, "binary", "FAR", datasets=datasets),
        "fig13": lambda: alt_epoch_curve(res, "multiclass", "DR", datasets=datasets),
        "fig14": lambda: alt_epoch_curve(res, "multiclass", "FAR", datasets=datasets),
        "fig15": lambda: alt_confusion_matrix_pair(res, "cicids2017"),
        "fig16": lambda: alt_confusion_matrix_pair(res, "unsw_nb15"),
        "fig17": lambda: alt_confusion_matrix_pair(res, "wsn_ds"),
        "fig18": lambda: alt_fig18_anti_overfitting(res, datasets=datasets),
        "fig19": lambda: alt_fig19_global_benchmark(res, datasets=datasets),
    }
    fn = dispatch.get(fig_id)
    return fn() if fn else None


def render_interactive_scientific_figure(
    fig_id: str,
    res: dict[str, Any],
    *,
    datasets: list[str] | None = None,
    k_values: list[int] | None = None,
) -> None:
    """Rend une figure scientifique en graphique web interactif natif (zéro image raster)."""
    import streamlit as st

    if fig_id == "fig01":
        render_fig01_methodology_ui(res)
        return
    if fig_id == "fig02":
        render_fig02_architecture_ui(res)
        return
    if fig_id == "fig03":
        render_fig03_math_ui()
        return
    chart = build_altair_scientific_figure(fig_id, res, datasets=datasets, k_values=k_values)
    if chart is not None:
        st.altair_chart(chart, width="stretch", theme="streamlit")

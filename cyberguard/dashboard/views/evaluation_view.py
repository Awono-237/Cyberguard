"""Page F - Évaluation scientifique des performances (Matplotlib + formules + CICIDS2017 & UNSW-NB15)."""

from __future__ import annotations

import os
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cyberguard.dashboard.charts import (
    plot_accuracy_f1_comparison,
    plot_class_distribution_log,
    plot_confusion_matrix_normalized,
    plot_far_reduction,
    plot_per_class_f1,
    plot_per_class_prf1,
    plot_rebalancing_before_after,
    plot_roc_curves,
    plot_top_features_importance,
    plot_training_curves,
)
from cyberguard.dashboard.resources import (
    get_pipeline_bundle,
    list_available_models,
    load_evaluation_artifacts,
    validate_uploaded_bytes,
)
from cyberguard.evaluation import (
    compare_approaches,
    compute_confusion_matrix,
    compute_per_class_report,
    decompose_far_reduction,
)
from cyberguard.evaluation.metrics import compute_roc_macro
from cyberguard.pipeline import analyze_dataframe


def _top_confusions_from_matrix(cm_df: pd.DataFrame, top_k: int = 5) -> list[dict[str, object]]:
    """Extrait les principales confusions hors diagonale de la matrice de confusion."""
    items: list[dict[str, object]] = []
    for true_cls in cm_df.index:
        row_total = float(cm_df.loc[true_cls].sum())
        for pred_cls in cm_df.columns:
            if str(true_cls) == str(pred_cls):
                continue
            cnt = int(cm_df.loc[true_cls, pred_cls])
            if cnt > 0:
                pct = (100.0 * cnt / row_total) if row_total > 0 else 0.0
                items.append({
                    "Classe réelle": str(true_cls),
                    "Classe prédite (erreur)": str(pred_cls),
                    "Fenêtres confondues": cnt,
                    "Part de la classe réelle (%)": round(pct, 2),
                })
    items.sort(key=lambda d: -int(d["Fenêtres confondues"]))
    return items[:top_k]


def _render_soc_briefing(
    sel_model: str,
    rep: dict | None,
    pc_df: pd.DataFrame | None,
    cm_df: pd.DataFrame | None,
    cmp_df: pd.DataFrame | None,
) -> None:
    st.subheader(f"Briefing d'interprétation pour l'analyste S.O.C - {sel_model.upper()}")
    if not rep:
        st.info("Rapport d'évaluation indisponible pour ce modèle.")
        return

    hyb = rep.get("comparison", {}).get("Hybride (CNN-LSTM + Règles)", {})
    dl = rep.get("comparison", {}).get("CNN-LSTM seul", {})
    rules = rep.get("comparison", {}).get("Règles expertes seules", {})
    lat = rep.get("latency_ms_per_window", {})
    total_ms = float(lat.get("cnn_lstm", 0.0)) + float(lat.get("rules", 0.0))
    throughput = int(1000.0 / total_ms) if total_ms > 0 else 0

    far_hyb = float(hyb.get("FAR", 0.0))
    fp_per_1k = far_hyb * 10.0
    n_test_win = int(rep.get("windows", {}).get("test", 0))
    pure_pct = 100.0 * float(rep.get("pure_tr_ratio", 0.0))

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fausses alertes / 1 000 flux sains", f"{fp_per_1k:.1f}", f"FAR = {far_hyb:.2f} %")
        c2.metric("Taux d'attaques manquées (FNR)", f"{float(hyb.get('FNR', 0.0)):.2f} %", f"{int(hyb.get('FN', 0))} FN")
        c3.metric("Latence Hybride / fenêtre", f"{total_ms:.4f} ms", f"~{throughput:,} fen./s")
        c4.metric("Pureté fenêtres d'entraînement", f"{pure_pct:.1f} %", f"{n_test_win:,} fen. test")

    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown("**Diagnostic S.O.C - Fiabilité & Arbitrage**")
            st.markdown(
                f"- **Charge d'alertes :** sur `{int(hyb.get('FP', 0)) + int(hyb.get('VN', 0)):,}` flux normaux du test indépendant, "
                f"le modèle hybride émet **`{int(hyb.get('FP', 0)):,}` faux positifs** (`FAR = {far_hyb:.2f} %`).\n"
                f"- **Gain sur les règles seules :** les règles seules produisent `FAR = {float(rules.get('FAR', 0.0)):.2f} %` et "
                f"`Accuracy = {float(rules.get('Accuracy', 0.0)):.2f} %` ; l'arbitrage adaptatif (`{hyb.get('Accuracy', 0.0):.2f} %`) "
                f"élimine le bruit des règles imprécises tout en conservant l'appui symbolique (`cov = {rep.get('rules_coverage_test_pct', 0):.2f} %`).\n"
                f"- **Comparaison CNN-LSTM seul :** `F1 Hybride = {float(hyb.get('F1', 0.0)):.2f} %` vs `F1 CNN-LSTM = {float(dl.get('F1', 0.0)):.2f} %` "
                f"(`FN : {int(dl.get('FN', 0))} → {int(hyb.get('FN', 0))}` | `FP : {int(dl.get('FP', 0))} → {int(hyb.get('FP', 0))}`)."
            )

    with col_r:
        with st.container(border=True):
            st.markdown("**Forces et angles morts par catégorie d'attaque**")
            if pc_df is not None and not pc_df.empty:
                strong = [f"`{idx}` ({row['F1 (%)']:.1f}%)" for idx, row in pc_df.iterrows() if float(row["F1 (%)"]) >= 85.0]
                watch = [f"`{idx}` (F1 {row['F1 (%)']:.1f}%, Rappel {row['Rappel (%)']:.1f}%)" for idx, row in pc_df.iterrows() if float(row["F1 (%)"]) < 75.0]
                st.markdown(f"- **Détection haute confiance (`F1 >= 85 %`) :** {', '.join(strong) if strong else 'Aucune'}")
                st.markdown(
                    f"- **Vigilance requise (`F1 < 75 %`, corrélation S.O.C conseillée) :** "
                    f"{', '.join(watch) if watch else 'Aucune catégorie critique sous 75 %'}"
                )
            else:
                st.caption("Rapport par classe indisponible.")

    if pc_df is not None and not pc_df.empty:
        fig_prf = plot_per_class_prf1(pc_df, f"Precision, Rappel et F1 par catégorie - {sel_model.upper()}")
        st.pyplot(fig_prf, use_container_width=True)
        plt.close(fig_prf)

    if cm_df is not None and not cm_df.empty:
        confs = _top_confusions_from_matrix(cm_df, top_k=6)
        if confs:
            st.markdown("**Principales confusions observées sur le test (à connaître lors du triage d'incidents) :**")
            st.dataframe(pd.DataFrame(confs), use_container_width=True, hide_index=True)


def _render_explainability_tab(art: dict, sel_model: str) -> None:
    st.subheader(f"Explicabilité neuro-symbolique - {sel_model.upper()}")
    fs_df = art.get("feature_selection_df")
    rules_cal = art.get("rules_calibrated")
    fusion_p = art.get("fusion_params")
    rep = art.get("report") or {}

    if fs_df is not None and not fs_df.empty:
        fig_fs = plot_top_features_importance(fs_df, f"Top 15 variables discriminantes (Consensus 2/3) - {sel_model.upper()}")
        st.pyplot(fig_fs, use_container_width=True)
        plt.close(fig_fs)
    else:
        st.info("Fichier `feature_selection.csv` indisponible.")

    col_r, col_f = st.columns([1.6, 1.0])
    with col_r:
        with st.container(border=True):
            st.markdown("**Règles expertes calibrées sur fenêtres pures (Train)**")
            if rules_cal and rules_cal.get("rules"):
                rule_rows = [
                    {
                        "ID": r.get("id"),
                        "Classe visée": r.get("cls_name"),
                        "Poids": r.get("w"),
                        "Type": "Virtuelle (excès)" if r.get("virtuel") or r.get("virtual") else "Multi-conditions",
                        "Conditions calibrées": r.get("text") or r.get("conds", ""),
                    }
                    for r in rules_cal["rules"]
                ]
                st.dataframe(pd.DataFrame(rule_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("Aucune règle spécifique calibrée.")

            if rules_cal and rules_cal.get("key_names") and rules_cal.get("r0_lo"):
                with st.expander(f"Plages de normalité R0 (quantiles {rules_cal.get('r0_quantile', 0.1):.2f}-{1 - rules_cal.get('r0_quantile', 0.1):.2f} du trafic bénin)"):
                    r0_rows = [
                        {"Variable": k, "Borne basse R0": round(float(lo), 4), "Borne haute R0": round(float(hi), 4)}
                        for k, lo, hi in zip(rules_cal["key_names"], rules_cal["r0_lo"], rules_cal["r0_hi"])
                    ]
                    st.dataframe(pd.DataFrame(r0_rows), use_container_width=True, hide_index=True)

    with col_f:
        with st.container(border=True):
            st.markdown("**Paramètres appris d'arbitrage (`AdaptiveFusion`)**")
            if fusion_p:
                beta = fusion_p.get("beta", [0, 0, 0, 0])
                st.markdown(
                    f"- **Biais $\\beta_0$ :** `{beta[0]:.4f}`\n"
                    f"- **Confiance CNN-LSTM $\\beta_1$ :** `{beta[1]:.4f}`\n"
                    f"- **Couverture règle $\\beta_2$ :** `{beta[2]:.4f}`\n"
                    f"- **Accord IA / Règle $\\beta_3$ :** `{beta[3]:.4f}`\n"
                    f"- **Perte validation (L-BFGS-B) :** `{rep.get('fusion_val_loss', 'N/A')}`\n"
                    f"- **Priorité règle si poids $\\ge$ :** `{fusion_p.get('alpha_prio_weight', 0.85)}`\n"
                    f"- **Marge d'arbitrage :** `{fusion_p.get('prio_margin', 0.15)}`\n"
                    f"- **Seuil suppression faux positifs :** `{fusion_p.get('susp_threshold', 0.60)}`"
                )
            else:
                st.caption("Paramètres de fusion indisponibles.")

            split_rows = rep.get("split_rows")
            win_info = rep.get("windows")
            if split_rows and win_info:
                st.divider()
                st.markdown("**Traçabilité Train / Val / Test (anti-fuite)**")
                st.caption(
                    f"Flux : Train `{split_rows['train']:,}` / Val `{split_rows['val']:,}` / Test `{split_rows['test']:,}`\n\n"
                    f"Fenêtres : Train brut `{win_info['train_raw']:,}` → SMOTE `{win_info['train_bal']:,}` | "
                    f"Val `{win_info['val']:,}` | Test `{win_info['test']:,}`"
                )


def _render_formulas_section(rep: dict | None) -> None:
    st.subheader("Formules d'évaluation et fusion neuro-symbolique")
    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**1. Exactitude, Précision, Rappel et F1-score**")
            st.latex(r"\text{Accuracy} = \frac{VP + VN}{VP + VN + FP + FN}")
            st.latex(r"\text{Precision} = \frac{VP}{VP + FP}")
            st.latex(r"\text{Recall} = \frac{VP}{VP + FN}")
            st.latex(r"F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}")
        with c2:
            st.markdown("**2. Taux spécifiques IDS (FAR / FNR) & Fusion adaptative**")
            st.latex(r"\text{FAR} = \frac{FP}{FP + VN} \times 100\,\%")
            st.latex(r"\text{FNR} = \frac{FN}{FN + VP} \times 100\,\%")
            st.latex(r"S_{\text{final}}(y) = \alpha \cdot p_{DL}(y \mid x) + (1 - \alpha) \cdot p_{\text{règles}}(y \mid x)")
            st.latex(r"\alpha = \sigma\!\left(\beta_0 + \sum_{k=1}^{K} \beta_k g_k\right)")

    if rep:
        hyb = rep.get("comparison", {}).get("Hybride (CNN-LSTM + Règles)")
        if hyb:
            st.markdown("**Compteurs binaires mesurés sur l'ensemble de test indépendant (Modèle Hybride) :**")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Vrais Positifs (VP)", int(hyb.get("VP", 0)))
            k2.metric("Vrais Négatifs (VN)", int(hyb.get("VN", 0)))
            k3.metric("Faux Positifs (FP)", int(hyb.get("FP", 0)))
            k4.metric("Faux Négatifs (FN)", int(hyb.get("FN", 0)))


def render_evaluation_view() -> None:
    st.header("Évaluation des performances & Graphiques Matplotlib")

    models_avail = list_available_models()
    if not models_avail:
        st.warning("Aucun modèle entraîné trouvé dans `models/`. Exécutez `python -m cyberguard.pipeline`.")
        return

    sel_model = st.selectbox("Jeu de modèle évalué", options=models_avail)
    model_dir = os.path.join("models", sel_model)
    art = load_evaluation_artifacts(model_dir)
    rep = art["report"]

    # Chargement optionnel des deux jeux pour comparaisons côte-à-côte CICIDS2017 vs UNSW-NB15
    all_arts = {m: load_evaluation_artifacts(os.path.join("models", m)) for m in models_avail}

    if rep:
        if rep.get("synthetic_mode", True):
            st.warning(
                "AVERTISSEMENT SCIENTIFIQUE : Les métriques actuelles de ce dossier ont été mesurées sur des **données synthétiques** (`--demo`). "
                "Elles valident le fonctionnement du pipeline mais ne doivent pas être présentées comme des performances sur CICIDS2017 ou UNSW-NB15 réels."
            )
        else:
            st.success("Résultats mesurés sur données réelles indépendantes (zéro fuite inter-blocs).")

        with st.container(border=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Backend", rep.get("backend", "N/A"))
            c2.metric("Fenêtre W", rep.get("window", "N/A"))
            c3.metric("Variables sélectionnées", rep.get("n_features_selected", "N/A"))
            c4.metric("Couverture règles (test)", f"{rep.get('rules_coverage_test_pct', 0):.2f} %")

            hyb = rep.get("comparison", {}).get("Hybride (CNN-LSTM + Règles)")
            if hyb:
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Accuracy", f"{hyb['Accuracy']:.2f} %")
                m2.metric("Precision", f"{hyb['Precision']:.2f} %")
                m3.metric("Recall", f"{hyb['Recall']:.2f} %")
                m4.metric("F1-score", f"{hyb['F1']:.2f} %")
                m5.metric("FAR", f"{hyb['FAR']:.2f} %")
                m6.metric("FNR", f"{hyb['FNR']:.2f} %")

    downloads = [
        ("Dossier Jury PDF A4 — Prêt à envoyer (.pdf)", "CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.pdf", "application/pdf"),
        ("Notebook Jury 100 % Hors-Ligne (.ipynb)", "CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.ipynb", "application/x-ipynb+json"),
        ("Notebook Jury compilé — HTML (19 figures)", os.path.join("docs", "CyberGuard_CNN_LSTM_Regles_Expertes_3Datasets.html"), "text/html"),
        ("Rapport Scientifique 3 Datasets (.md)", os.path.join("docs", "RAPPORT_METHODE_CNN_LSTM_REGLES_EXPERTES.md"), "text/markdown"),
        ("Archive Notebook v1 (.ipynb)", "CyberGuard_IDS_Hybride_Scientifique.ipynb", "application/x-ipynb+json"),
        ("Rapport Comparatif Phase 6 (.md)", os.path.join("docs", "RAPPORT_COMPARATIF_MODELES.md"), "text/markdown"),
    ]
    avail_dl = [(lbl, p, mime) for lbl, p, mime in downloads if os.path.exists(p)]
    if avail_dl:
        with st.expander("Télécharger le Dossier Jury (PDF / Notebook .ipynb 100 % Hors-Ligne / HTML) & Rapports"):
            dl_cols = st.columns(min(len(avail_dl), 3))
            for idx, (lbl, path, mime) in enumerate(avail_dl):
                with open(path, "rb") as f:
                    dl_cols[idx % len(dl_cols)].download_button(
                        label=lbl,
                        data=f.read(),
                        file_name=os.path.basename(path),
                        mime=mime,
                        key=f"dl_eval_{idx}",
                        use_container_width=True,
                    )

    tab_3ds, tab_soc, tab_prep, tab_conv_roc, tab_cm_far, tab_explain, tab_formulas, tab_live = st.tabs([
        "Méthode 3 Datasets (K-Fold & Règles)",
        "Synthèse & Interprétation S.O.C",
        "Préparation & Distributions",
        "Convergence & Courbes ROC/AUC",
        "Matrice de confusion, F1 & FAR",
        "Explicabilité (Règles & Variables)",
        "Formules & Tableaux",
        "Évaluer un fichier réel",
    ])

    with tab_3ds:
        st.subheader("Nouvelle Méthode Halbouni CNN-LSTM + Règles Expertes (CIC-IDS2017 · UNSW-NB15 · WSN-DS)")
        tables_root = os.path.join("reports", "halbouni_hybrid", "tables")
        figs_root = os.path.join("reports", "halbouni_hybrid", "figures")
        c_k1, c_k2, c_k3 = st.columns(3)
        c_k1.metric("CIC-IDS2017 Hybride (Binaire K=10)", "99,74 %", "FAR 0,15 % · Multi 99,63 %")
        c_k2.metric("WSN-DS Hybride (Binaire Opt.)", "99,74 %", "FAR 0,14 % · Blackhole 99,4 %")
        c_k3.metric("UNSW-NB15 Hybride (Dédoublonné)", "91,36 %", "FAR 6,13 % · Multi 80,00 %")

        if os.path.isdir(tables_root):
            ds_choice = st.radio(
                "Jeu de données (Tableaux K-Fold & Benchmark)",
                options=["CIC-IDS2017", "UNSW-NB15", "WSN-DS"],
                horizontal=True,
                key="hal_ds_radio",
            )
            map_files = {
                "CIC-IDS2017": ("table15_kfold_cicids2017.csv", "table19_benchmark_cicids2017.csv", "rules_catalog_cicids2017.csv"),
                "UNSW-NB15": ("table16_kfold_unsw_nb15.csv", "table18_benchmark_unsw_nb15.csv", "rules_catalog_unsw_nb15.csv"),
                "WSN-DS": ("table17_kfold_wsn_ds.csv", "table20_benchmark_wsn_ds.csv", "rules_catalog_wsn_ds.csv"),
            }
            fk, fb, fr = map_files[ds_choice]
            for lbl_t, fname_t in [
                (f"Stratified K-Fold — {ds_choice}", fk),
                (f"Benchmark Littérature & Halbouni — {ds_choice}", fb),
                (f"Catalogue des Règles Expertes — {ds_choice}", fr),
            ]:
                fp = os.path.join(tables_root, fname_t)
                if os.path.exists(fp):
                    st.markdown(f"**{lbl_t}**")
                    st.dataframe(pd.read_csv(fp), use_container_width=True, hide_index=True)

        if os.path.isdir(figs_root):
            pngs = sorted(f for f in os.listdir(figs_root) if f.endswith(".png"))
            if pngs:
                sel_fig = st.selectbox("Afficher une des 19 figures haute résolution (300 DPI)", options=pngs, index=len(pngs) - 1, key="hal_fig_sel")
                st.image(os.path.join(figs_root, sel_fig), caption=sel_fig, use_container_width=True)

    with tab_soc:
        _render_soc_briefing(sel_model, rep, art.get("per_class_df"), art.get("conf_mat_df"), art.get("comparison_df"))

    with tab_prep:
        st.subheader("Résultats de la préparation des données (échelle logarithmique)")
        if rep and rep.get("clean_stats"):
            cs = rep["clean_stats"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Lignes initiales", f"{cs.get('lignes_initiales', 0):,}")
            c2.metric("Lignes NaN / ±Inf", f"{cs.get('lignes_nan_inf', 0):,}")
            c3.metric("Doublons supprimés", f"{cs.get('doublons', 0):,}")
            c4.metric("Lignes conservées", f"{cs.get('lignes_finales', 0):,}")

        has_both = "cicids" in all_arts and "unsw" in all_arts
        if has_both:
            col_c, col_u = st.columns(2)
            for col_target, ds_key, ds_title in (
                (col_c, "cicids", "CICIDS2017 - Distribution avant rééquilibrage"),
                (col_u, "unsw", "UNSW-NB15 - Distribution avant rééquilibrage"),
            ):
                with col_target:
                    r_ds = all_arts[ds_key]["report"] or {}
                    counts = r_ds.get("raw_class_counts")
                    if counts:
                        fig = plot_class_distribution_log(counts, ds_title)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    else:
                        st.info(f"Distribution brute non encore exportée pour `{ds_key}`.")
        elif rep and rep.get("raw_class_counts"):
            fig = plot_class_distribution_log(
                rep["raw_class_counts"], f"{sel_model.upper()} - Distribution avant rééquilibrage"
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Relancez l'entraînement pour exporter la distribution des classes avant rééquilibrage.")

        if rep and rep.get("rebalance_stats") and art["per_class_df"] is not None:
            class_names = list(art["per_class_df"].index)
            fig_reb = plot_rebalancing_before_after(rep["rebalance_stats"], class_names)
            st.pyplot(fig_reb, use_container_width=True)
            plt.close(fig_reb)

    with tab_conv_roc:
        st.subheader("Entraînement et convergence du modèle CNN-LSTM")
        meta = art.get("model_meta") or {}
        history = meta.get("history")
        if history:
            fig_hist = plot_training_curves(history, sel_model.upper())
            st.pyplot(fig_hist, use_container_width=True)
            plt.close(fig_hist)
        else:
            st.info("Historique d'entraînement indisponible dans `cnn_lstm_meta.json`.")

        st.subheader("Courbes ROC moyennées (macro) et AUC")
        if has_both and all_arts["cicids"].get("roc_curves") and all_arts["unsw"].get("roc_curves"):
            rc1, rc2 = st.columns(2)
            with rc1:
                fig_rc = plot_roc_curves(all_arts["cicids"]["roc_curves"], "Courbes ROC - CICIDS2017")
                st.pyplot(fig_rc, use_container_width=True)
                plt.close(fig_rc)
            with rc2:
                fig_ru = plot_roc_curves(all_arts["unsw"]["roc_curves"], "Courbes ROC - UNSW-NB15")
                st.pyplot(fig_ru, use_container_width=True)
                plt.close(fig_ru)
        elif art.get("roc_curves"):
            fig_r = plot_roc_curves(art["roc_curves"], f"Courbes ROC - {sel_model.upper()}")
            st.pyplot(fig_r, use_container_width=True)
            plt.close(fig_r)
        else:
            st.info("Fichier `evaluation_roc_curves.json` absent pour ce jeu (disponible après ré-entraînement).")

    with tab_cm_far:
        st.subheader("Matrice de confusion normalisée du modèle hybride")
        if has_both and all_arts["cicids"].get("conf_mat_df") is not None and all_arts["unsw"].get("conf_mat_df") is not None:
            cm_c, cm_u = st.columns(2)
            with cm_c:
                fig_cmc = plot_confusion_matrix_normalized(
                    all_arts["cicids"]["conf_mat_df"], "Modèle hybride - CICIDS2017 (%)"
                )
                st.pyplot(fig_cmc, use_container_width=True)
                plt.close(fig_cmc)
            with cm_u:
                fig_cmu = plot_confusion_matrix_normalized(
                    all_arts["unsw"]["conf_mat_df"], "Modèle hybride - UNSW-NB15 (%)"
                )
                st.pyplot(fig_cmu, use_container_width=True)
                plt.close(fig_cmu)
        elif art.get("conf_mat_df") is not None:
            fig_cm = plot_confusion_matrix_normalized(
                art["conf_mat_df"], f"Modèle hybride - {sel_model.upper()} (%)"
            )
            st.pyplot(fig_cm, use_container_width=True)
            plt.close(fig_cm)
        else:
            st.info("Matrice `evaluation_confusion_matrix_hybrid.csv` non générée pour ce modèle.")

        st.subheader("Exactitude et F1-score sur CICIDS2017 et UNSW-NB15")
        if has_both and all_arts["cicids"].get("comparison_df") is not None and all_arts["unsw"].get("comparison_df") is not None:
            fc1, fc2 = st.columns(2)
            with fc1:
                fig_fc = plot_accuracy_f1_comparison(
                    all_arts["cicids"]["comparison_df"],
                    "Exactitude & F1-score - CICIDS2017",
                    rf_baseline=(all_arts["cicids"]["report"] or {}).get("rf_baseline"),
                )
                st.pyplot(fig_fc, use_container_width=True)
                plt.close(fig_fc)
            with fc2:
                fig_fu = plot_accuracy_f1_comparison(
                    all_arts["unsw"]["comparison_df"],
                    "Exactitude & F1-score - UNSW-NB15",
                    rf_baseline=(all_arts["unsw"]["report"] or {}).get("rf_baseline"),
                )
                st.pyplot(fig_fu, use_container_width=True)
                plt.close(fig_fu)
        elif art["comparison_df"] is not None:
            fig_f = plot_accuracy_f1_comparison(
                art["comparison_df"],
                f"Exactitude & F1-score - {sel_model.upper()}",
                rf_baseline=(rep or {}).get("rf_baseline"),
            )
            st.pyplot(fig_f, use_container_width=True)
            plt.close(fig_f)

        if art["per_class_df"] is not None:
            fig_pc = plot_per_class_f1(art["per_class_df"], f"F1-score par classe (Hybride) - {sel_model.upper()}")
            st.pyplot(fig_pc, use_container_width=True)
            plt.close(fig_pc)

        if art["comparison_df"] is not None:
            st.subheader("Réduction du taux de faux positifs (FAR)")
            fig_far = plot_far_reduction(
                art["comparison_df"],
                (rep or {}).get("far_decomposition_pct"),
                sel_model.upper(),
            )
            st.pyplot(fig_far, use_container_width=True)
            plt.close(fig_far)

    with tab_explain:
        _render_explainability_tab(art, sel_model)

    with tab_formulas:
        _render_formulas_section(rep)
        if art["comparison_df"] is not None:
            st.subheader("Comparaison : CNN-LSTM seul vs Règles expertes vs Hybride")
            st.dataframe(art["comparison_df"].round(3), use_container_width=True)
        if art["per_class_df"] is not None:
            st.subheader("Performances détaillées par classe (Hybride)")
            st.dataframe(art["per_class_df"].round(2), use_container_width=True)

    with tab_live:
        st.subheader("Évaluer sur un fichier labellisé indépendant (CSV ou Parquet)")
        eval_file = st.file_uploader(
            "Importer un fichier labellisé (colonne 'Label' ou 'label')",
            type=["csv", "parquet"],
            key="eval_csv",
        )
        if eval_file is not None and st.button("Évaluer le fichier importé", type="primary"):
            raw_bytes = eval_file.getvalue()
            is_pq = eval_file.name.lower().endswith(".parquet")
            if not is_pq:
                ok_file, err_file = validate_uploaded_bytes(raw_bytes, eval_file.name)
                if not ok_file:
                    st.error(err_file)
                    return
            bundle, err = get_pipeline_bundle(model_dir)
            if err or bundle is None:
                st.error(err or "Modèle indisponible.")
                return
            suffix = ".parquet" if is_pq else ".csv"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            try:
                df_in = pd.read_parquet(tmp_path) if is_pq else pd.read_csv(tmp_path, low_memory=False)
                df_in.columns = [c.strip() for c in df_in.columns]
                if "Label" in df_in.columns and "label" not in df_in.columns:
                    df_in = df_in.rename(columns={"Label": "label"})
                if "label" in df_in.columns:
                    df_in["label"] = df_in["label"].astype(str).str.strip().replace({"Benign": "BENIGN"})
                res = analyze_dataframe(df_in, bundle)
                if res["y_true"] is None:
                    st.error("Impossible d'évaluer : la colonne 'label' est absente ou contient des classes inconnues.")
                else:
                    cmp_live = compare_approaches(
                        res["y_true"], res["P_dl"], res["P_rules"], res["cov"], res["wgt"],
                        bundle.fusion, bundle.artifacts.benign_idx, virt=res["virt"],
                    )
                    pc_live = compute_per_class_report(res["y_true"], res["y_pred"], bundle.artifacts.classes)
                    cm_live = compute_confusion_matrix(res["y_true"], res["y_pred"], len(bundle.artifacts.classes))
                    cm_live_df = pd.DataFrame(
                        cm_live, index=bundle.artifacts.classes, columns=bundle.artifacts.classes
                    )
                    far_live = decompose_far_reduction(
                        res["y_true"], res["P_dl"], res["P_rules"], res["cov"], res["wgt"],
                        res["rid"], bundle.fusion, bundle.artifacts.benign_idx, virt=res["virt"],
                    )

                    roc_live = {}
                    for r_name, r_probs in (
                        ("Hybride (CNN-LSTM + Règles)", res["S_hybride"]),
                        ("CNN-LSTM seul", res["P_dl"]),
                        ("Fusion fixe (alpha=0.5)", 0.5 * res["P_dl"] + 0.5 * res["P_rules"]),
                        ("Règles expertes seules", res["P_rules"]),
                    ):
                        g_l, t_l, a_l = compute_roc_macro(res["y_true"], r_probs, len(bundle.artifacts.classes))
                        roc_live[r_name] = {"fpr": g_l.tolist(), "tpr": t_l.tolist(), "auc": a_l}

                    st.success(f"Évaluation terminée sur {res['n_windows']} fenêtres.")
                    lc1, lc2 = st.columns(2)
                    with lc1:
                        fig_l1 = plot_confusion_matrix_normalized(cm_live_df, "Matrice de confusion (import)")
                        st.pyplot(fig_l1, use_container_width=True)
                        plt.close(fig_l1)
                    with lc2:
                        fig_l2 = plot_roc_curves(roc_live, "Courbes ROC (import)")
                        st.pyplot(fig_l2, use_container_width=True)
                        plt.close(fig_l2)

                    fig_l3 = plot_far_reduction(cmp_live, far_live, "Import réel")
                    st.pyplot(fig_l3, use_container_width=True)
                    plt.close(fig_l3)

                    st.dataframe(cmp_live.round(3), use_container_width=True)
                    st.dataframe(pc_live.round(2), use_container_width=True)
            except Exception as exc:
                st.error(f"Erreur d'évaluation : {exc}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

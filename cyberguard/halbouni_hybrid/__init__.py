"""Méthodologie Halbouni et al. (IEEE Access 2022) enrichie par Règles Expertes & Fusion Neuro-Symbolique.

Implémente sur les trois jeux de données réels (CIC-IDS2017, UNSW-NB15, WSN-DS) :
- Nettoyage strict (NaN, +/-inf, doublons) et encodage sans fuite ;
- StandardScaler (Eq. 2) + SelectKBest (f_classif) + Stratified K-Fold Cross-Validation ;
- Architectures empilées CNN, LSTM, LSTM-CNN et CNN-LSTM (3 blocs Conv1D-MaxPool-BN-LSTM-Dropout 0.2) ;
- Innovation CyberGuard : Moteur de Règles Expertes spécifiques par domaine + Fusion Adaptative Neuro-Symbolique.
"""

from .datasets import (
    CICIDS_HALBOUNI_CLASSES,
    UNSW_HALBOUNI_CLASSES,
    WSN_HALBOUNI_CLASSES,
    DatasetBundle,
    load_and_clean_dataset,
    prepare_fold_data,
)
from .expert_rules import (
    AdaptiveNeuroSymbolicFusion,
    DomainExpertRuleEngine,
)
from .metrics import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    compute_per_class_dr_far,
)
from .models import (
    build_cnn_lstm_halbouni,
    build_cnn_only,
    build_lstm_cnn,
    build_lstm_only,
    compile_model,
    set_seeds,
)

__all__ = [
    "CICIDS_HALBOUNI_CLASSES",
    "UNSW_HALBOUNI_CLASSES",
    "WSN_HALBOUNI_CLASSES",
    "DatasetBundle",
    "load_and_clean_dataset",
    "prepare_fold_data",
    "DomainExpertRuleEngine",
    "AdaptiveNeuroSymbolicFusion",
    "compute_binary_metrics",
    "compute_multiclass_metrics",
    "compute_per_class_dr_far",
    "build_cnn_lstm_halbouni",
    "build_cnn_only",
    "build_lstm_cnn",
    "build_lstm_only",
    "compile_model",
    "set_seeds",
]

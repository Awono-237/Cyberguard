"""Module de gestion des datasets (CICIDS2017, UNSW-NB15, prétraitement et fenêtrage)."""

from .loader import generate_synthetic_dataset, load_cicids, load_dataset, load_unsw
from .preprocessing import (
    DatasetArtifacts,
    DeterministicCategoricalEncoder,
    assign_session_blocks,
    clean_flows,
    make_windows,
    rebalance_windows,
    resolve_key_columns,
    select_features,
    split_by_blocks,
)
from .schemas import (
    CIC_KEY_COLS,
    CICIDS_CLASSES,
    CICIDS_LEAKAGE_COLS,
    DEFAULT_CFG,
    UNSW_ALIAS,
    UNSW_CLASSES,
)

__all__ = [
    "CICIDS_CLASSES",
    "UNSW_CLASSES",
    "CIC_KEY_COLS",
    "UNSW_ALIAS",
    "CICIDS_LEAKAGE_COLS",
    "DEFAULT_CFG",
    "load_cicids",
    "load_unsw",
    "load_dataset",
    "generate_synthetic_dataset",
    "clean_flows",
    "DeterministicCategoricalEncoder",
    "assign_session_blocks",
    "split_by_blocks",
    "select_features",
    "make_windows",
    "rebalance_windows",
    "resolve_key_columns",
    "DatasetArtifacts",
]

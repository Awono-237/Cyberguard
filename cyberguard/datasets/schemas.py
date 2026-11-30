"""Schémas, constantes de classes et configuration par défaut pour les datasets réseau."""

from __future__ import annotations

CICIDS_CLASSES: list[str] = [
    "BENIGN",
    "DoS Hulk",
    "PortScan",
    "DDoS",
    "DoS GoldenEye",
    "FTP-Patator",
    "SSH-Patator",
    "Bot",
]

UNSW_CLASSES: list[str] = [
    "Normal",
    "Exploits",
    "Fuzzers",
    "Generic",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoors",
    "Shellcode",
    "Worms",
]

CIC_KEY_COLS: list[str] = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Total Fwd Packets",
    "Destination Port",
    "SYN Flag Count",
    "ACK Flag Count",
    "FIN Flag Count",
    "Packet Length Mean",
    "Packet Length Std",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd Packet Length Mean",
    "Init_Win_bytes_forward",
    "Bwd Packet Length Std",
    "Min Packet Length",
    "Fwd Packet Length Max",
]

UNSW_ALIAS: dict[str, str] = {
    "Flow Duration": "dur",
    "Flow Packets/s": "rate",
    "Flow Bytes/s": "sload",
    "Total Fwd Packets": "spkts",
    "Packet Length Mean": "smean",
}

# Colonnes identifiantes / temporelles à exclure pour éviter toute fuite de données
CICIDS_LEAKAGE_COLS: tuple[str, ...] = (
    "Flow ID",
    "Destination IP",
    "Dst IP",
    "Timestamp",
    "Source Port",
    "Src Port",
)

UNSW_DROP_COLS: tuple[str, ...] = (
    "id",
    "Label",
    "label",
    "dstip",
    "stime",
    "ltime",
    "attack_cat",
)

DEFAULT_CFG: dict = {
    "seed": 42,
    "window": 10,
    "split": (0.70, 0.10, 0.20),
    "batch_size": 256,
    "lr": 1e-3,
    "patience": 5,
    "max_epochs": 60,
    "dropout_cnn": (0.25, 0.5),
    "dropout_lstm": 0.3,
    "alpha_prio_weight": 0.85,
    "prio_margin": 0.15,
    "susp_threshold": 0.60,
    "r0_quantile": 0.1,
    "smote_floor_cicids": 20000,
    "smote_floor_unsw": 8000,
    "smote_floor_rare": 1000,
    "benign_cap_cicids": 750000,
    "benign_cap_unsw": 900000,
    "n_features_cicids": 32,
    "n_features_unsw": 30,
}

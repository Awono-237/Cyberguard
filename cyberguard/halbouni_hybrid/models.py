"""Architectures Deep Learning conformes à Halbouni et al. (IEEE Access 2022) :
- CNN seul (1 à 3 couches)
- LSTM seul (1 à 3 couches)
- LSTM-CNN (1 à 3 couches)
- CNN-LSTM hybride empilé (1 à 4 blocs Conv1D -> MaxPooling1D -> BatchNormalization -> LSTM -> Dropout)
avec gestion du Dropout (0.2 vs 0.5), Batch Normalization et optimiseurs Adam / RMSprop.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

# Filtres & tailles de noyau selon la Figure 2 et les Tableaux 9-14 de Halbouni et al. (2022)
LAYER_SPECS: list[tuple[int, int]] = [
    (16, 3),   # Bloc 1 : 16 filtres / 16 unités LSTM
    (32, 3),   # Bloc 2 : 32 filtres / 32 unités LSTM
    (64, 5),   # Bloc 3 : 64 filtres / 64 unités LSTM
    (128, 5),  # Bloc 4 (étude d'ablation 4 couches)
]


def set_seeds(seed: int = 42) -> None:
    """Assure la reproductibilité déterministe NumPy et TensorFlow."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _add_fc_head(
    x: Any,
    n_classes: int,
    n_fc_layers: int = 1,
    dropout_rate: float = 0.2,
) -> Any:
    """Ajoute 1 ou 2 couches Fully Connected terminées par Softmax."""
    if n_fc_layers >= 2:
        x = layers.Dense(64, activation="relu", name="fc_hidden")(x)
        x = layers.Dropout(dropout_rate, name="fc_dropout")(x)
    return layers.Dense(n_classes, activation="softmax", name="output_softmax")(x)


def build_cnn_lstm_halbouni(
    n_features: int,
    n_classes: int,
    n_layers: int = 3,
    dropout_rate: float = 0.2,
    n_fc_layers: int = 1,
) -> models.Model:
    """Architecture hybride CNN-LSTM empilée (Halbouni et al., 2022, Fig. 2).

    Chaque bloc l in {1..n_layers} applique :
      1. Conv1D(filters_l, kernel_l, activation='relu', padding='same')   [Eq. 1]
      2. MaxPooling1D(pool_size=2, padding='same')
      3. BatchNormalization()                                              [Eq. 2-3]
      4. LSTM(units_l, return_sequences=(l < n_layers))                    [Eq. 4]
      5. Dropout(dropout_rate)                                             [Anti-overfitting]
    Suivi de n_fc_layers couche(s) Fully Connected + Softmax.
    """
    inp = layers.Input(shape=(n_features, 1), name="input_features")
    x = inp
    for idx in range(n_layers):
        filters, kernel = LAYER_SPECS[idx]
        is_last = idx == (n_layers - 1)
        x = layers.Conv1D(
            filters=filters,
            kernel_size=kernel,
            padding="same",
            activation="relu",
            name=f"conv1d_b{idx + 1}",
        )(x)
        x = layers.MaxPooling1D(pool_size=2, padding="same", name=f"maxpool_b{idx + 1}")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"bn_b{idx + 1}")(x)
        x = layers.LSTM(
            units=filters,
            return_sequences=not is_last,
            name=f"lstm_b{idx + 1}",
        )(x)
        x = layers.Dropout(dropout_rate, name=f"dropout_b{idx + 1}")(x)

    out = _add_fc_head(x, n_classes=n_classes, n_fc_layers=n_fc_layers, dropout_rate=dropout_rate)
    return models.Model(inputs=inp, outputs=out, name=f"CNN_LSTM_{n_layers}L")


def build_cnn_only(
    n_features: int,
    n_classes: int,
    n_layers: int = 3,
    dropout_rate: float = 0.2,
    n_fc_layers: int = 1,
) -> models.Model:
    """Modèle de référence CNN seul (1 à 3 couches Conv1D + MaxPool + BN + Dropout)."""
    inp = layers.Input(shape=(n_features, 1), name="input_features")
    x = inp
    for idx in range(n_layers):
        filters, kernel = LAYER_SPECS[idx]
        x = layers.Conv1D(filters, kernel, padding="same", activation="relu", name=f"cnn_conv_{idx + 1}")(x)
        x = layers.MaxPooling1D(pool_size=2, padding="same", name=f"cnn_pool_{idx + 1}")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"cnn_bn_{idx + 1}")(x)
        x = layers.Dropout(dropout_rate, name=f"cnn_drop_{idx + 1}")(x)
    x = layers.Flatten(name="cnn_flatten")(x)
    out = _add_fc_head(x, n_classes=n_classes, n_fc_layers=n_fc_layers, dropout_rate=dropout_rate)
    return models.Model(inputs=inp, outputs=out, name=f"CNN_{n_layers}L")


def build_lstm_only(
    n_features: int,
    n_classes: int,
    n_layers: int = 3,
    dropout_rate: float = 0.2,
    n_fc_layers: int = 1,
) -> models.Model:
    """Modèle de référence LSTM seul (1 à 3 couches LSTM + BN + Dropout)."""
    inp = layers.Input(shape=(n_features, 1), name="input_features")
    x = inp
    for idx in range(n_layers):
        units, _ = LAYER_SPECS[idx]
        is_last = idx == (n_layers - 1)
        x = layers.LSTM(units, return_sequences=not is_last, name=f"lstm_only_{idx + 1}")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"lstm_bn_{idx + 1}")(x)
        x = layers.Dropout(dropout_rate, name=f"lstm_drop_{idx + 1}")(x)
    out = _add_fc_head(x, n_classes=n_classes, n_fc_layers=n_fc_layers, dropout_rate=dropout_rate)
    return models.Model(inputs=inp, outputs=out, name=f"LSTM_{n_layers}L")


def build_lstm_cnn(
    n_features: int,
    n_classes: int,
    n_layers: int = 3,
    dropout_rate: float = 0.2,
    n_fc_layers: int = 1,
) -> models.Model:
    """Modèle de référence inversé LSTM-CNN (LSTM -> Conv1D -> MaxPool -> BN -> Dropout)."""
    inp = layers.Input(shape=(n_features, 1), name="input_features")
    x = inp
    for idx in range(n_layers):
        filters, kernel = LAYER_SPECS[idx]
        x = layers.LSTM(filters, return_sequences=True, name=f"lc_lstm_{idx + 1}")(x)
        x = layers.Conv1D(filters, kernel, padding="same", activation="relu", name=f"lc_conv_{idx + 1}")(x)
        x = layers.MaxPooling1D(pool_size=2, padding="same", name=f"lc_pool_{idx + 1}")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"lc_bn_{idx + 1}")(x)
        x = layers.Dropout(dropout_rate, name=f"lc_drop_{idx + 1}")(x)
    x = layers.GlobalAveragePooling1D(name="lc_gap")(x)
    out = _add_fc_head(x, n_classes=n_classes, n_fc_layers=n_fc_layers, dropout_rate=dropout_rate)
    return models.Model(inputs=inp, outputs=out, name=f"LSTM_CNN_{n_layers}L")


def compile_model(
    model: models.Model,
    optimizer_name: str = "adam",
    lr: float = 1e-3,
) -> models.Model:
    """Compile un modèle Keras avec Adam ou RMSprop et sparse_categorical_crossentropy."""
    opt_key = optimizer_name.lower()
    if opt_key == "adam":
        opt = optimizers.Adam(learning_rate=lr)
    elif opt_key == "rmsprop":
        opt = optimizers.RMSprop(learning_rate=lr)
    else:
        raise ValueError(f"Optimiseur inconnu : {optimizer_name}")
    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

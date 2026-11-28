"""Modèles Deep Learning (CNN-LSTM principal + baselines) avec sauvegarde et rechargement."""

from __future__ import annotations

import copy
import json
import os
import pickle
from typing import Any

import numpy as np
from sklearn.neural_network import MLPClassifier

from cyberguard.datasets.schemas import DEFAULT_CFG

try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models, optimizers

    HAS_TF = True
except Exception:
    tf = None
    HAS_TF = False


def set_global_seed(seed: int) -> None:
    """Fixe les germes aléatoires NumPy et TensorFlow."""
    np.random.seed(seed)
    if HAS_TF and tf is not None:
        tf.random.set_seed(seed)


def build_cnn_lstm(
    window: int,
    n_features: int,
    n_classes: int,
    dropout_rate: float = DEFAULT_CFG["dropout_lstm"],
) -> Any:
    """Construit l'architecture hybride CNN 1D + LSTM pour fenêtres (W, F)."""
    inp = layers.Input(shape=(window, n_features))
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(inp)
    x = layers.MaxPooling1D(2, padding="same")(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.LSTM(128)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="CNN_LSTM")


def build_lstm(
    window: int,
    n_features: int,
    n_classes: int,
    dropout_rate: float = DEFAULT_CFG["dropout_lstm"],
) -> Any:
    """Construit le modèle de référence LSTM à 2 couches."""
    inp = layers.Input(shape=(window, n_features))
    x = layers.LSTM(128, return_sequences=True)(inp)
    x = layers.LSTM(64)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="LSTM")


def build_cnn1d(window: int, n_features: int, n_classes: int) -> Any:
    """Construit le modèle de référence CNN 1D sur le dernier flux."""
    inp = layers.Input(shape=(n_features, 1))
    x = inp
    for filters in (64, 128, 64):
        x = layers.Conv1D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(2, padding="same")(x)
        x = layers.Dropout(DEFAULT_CFG["dropout_cnn"][0])(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(DEFAULT_CFG["dropout_cnn"][1])(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="CNN_1D")


def build_dnn(window: int, n_features: int, n_classes: int) -> Any:
    """Construit le modèle de référence DNN (3x128 + BatchNormalization)."""
    inp = layers.Input(shape=(n_features,))
    x = inp
    for _ in range(3):
        x = layers.Dense(128, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="DNN")


class HybridDeepClassifier:
    """Enveloppe unifiée pour entraîner, évaluer, sauvegarder et recharger le CNN-LSTM."""

    def __init__(
        self,
        kind: str = "cnn_lstm",
        window: int = 10,
        n_features: int = 32,
        n_classes: int = 8,
        epochs: int = DEFAULT_CFG["max_epochs"],
        seed: int = DEFAULT_CFG["seed"],
        patience: int = DEFAULT_CFG["patience"],
        batch_size: int = DEFAULT_CFG["batch_size"],
        lr: float = DEFAULT_CFG["lr"],
    ) -> None:
        self.kind = kind
        self.window = int(window)
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.history: dict[str, list[float]] | None = None
        self.backend = "tensorflow" if HAS_TF else "sklearn_mlp_fallback"

        if HAS_TF:
            builders = {
                "cnn_lstm": build_cnn_lstm,
                "lstm": build_lstm,
                "cnn1d": build_cnn1d,
                "dnn": build_dnn,
            }
            if kind not in builders:
                raise ValueError(f"Architecture inconnue : {kind}")
            self.model = builders[kind](self.window, self.n_features, self.n_classes)
            self.model.compile(
                optimizer=optimizers.Adam(self.lr),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
        else:
            hidden_map = {
                "cnn_lstm": (128, 64),
                "lstm": (96, 48),
                "cnn1d": (96, 48),
                "dnn": (128, 128, 128),
            }
            self.model = MLPClassifier(
                hidden_layer_sizes=hidden_map[kind],
                batch_size=self.batch_size,
                learning_rate_init=self.lr,
                max_iter=1,
                random_state=self.seed,
            )

    def _shape_inputs(self, X_seq: np.ndarray) -> np.ndarray:
        if self.kind in ("cnn_lstm", "lstm"):
            return X_seq
        last = X_seq[:, -1, :]
        return last[..., None] if self.kind == "cnn1d" else last

    def fit(
        self,
        W_tr: np.ndarray,
        y_tr: np.ndarray,
        W_va: np.ndarray,
        y_va: np.ndarray,
    ) -> "HybridDeepClassifier":
        """Entraîne le modèle avec arrêt anticipé et restauration des meilleurs poids."""
        Xtr_ = self._shape_inputs(W_tr)
        Xva_ = self._shape_inputs(W_va)

        if self.backend == "tensorflow":
            lr_patience = max(1, self.patience // 2)
            cbs = [
                callbacks.EarlyStopping(
                    patience=self.patience,
                    restore_best_weights=True,
                    monitor="val_loss",
                ),
                callbacks.ReduceLROnPlateau(
                    factor=0.5,
                    patience=lr_patience,
                    monitor="val_loss",
                ),
            ]
            hist = self.model.fit(
                Xtr_,
                y_tr,
                validation_data=(Xva_, y_va),
                epochs=self.epochs,
                batch_size=self.batch_size,
                callbacks=cbs,
                verbose=0,
            )
            self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
            return self

        # Fallback sklearn : partial_fit cohérent + sauvegarde/restauration exacte des meilleurs poids
        Xtr2 = Xtr_.reshape(len(Xtr_), -1)
        Xva2 = Xva_.reshape(len(Xva_), -1)
        hist: dict[str, list[float]] = {
            "loss": [],
            "val_loss": [],
            "accuracy": [],
            "val_accuracy": [],
        }
        classes = np.arange(self.n_classes)
        best_loss = float("inf")
        bad_epochs = 0
        best_weights = None

        def _logloss(P: np.ndarray, y: np.ndarray) -> float:
            # Aligne P sur [0..C-1] même si certaines classes sont absentes au début
            full = np.full((len(P), self.n_classes), 1e-9, dtype=np.float64)
            full[:, self.model.classes_] = np.clip(P, 1e-9, 1.0)
            return float(-np.mean(np.log(full[np.arange(len(y)), y])))

        for ep in range(self.epochs):
            if ep == 0:
                self.model.partial_fit(Xtr2, y_tr, classes=classes)
            else:
                self.model.partial_fit(Xtr2, y_tr)

            ptr = self.model.predict_proba(Xtr2)
            pva = self.model.predict_proba(Xva2)
            tr_loss = _logloss(ptr, y_tr)
            va_loss = _logloss(pva, y_va)
            tr_acc = float((self.model.classes_[ptr.argmax(1)] == y_tr).mean())
            va_acc = float((self.model.classes_[pva.argmax(1)] == y_va).mean())

            hist["loss"].append(tr_loss)
            hist["val_loss"].append(va_loss)
            hist["accuracy"].append(tr_acc)
            hist["val_accuracy"].append(va_acc)

            if va_loss < best_loss - 1e-4:
                best_loss = va_loss
                bad_epochs = 0
                best_weights = copy.deepcopy((self.model.coefs_, self.model.intercepts_))
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_weights is not None:
            self.model.coefs_, self.model.intercepts_ = best_weights
        self.history = hist
        return self

    def warmup(self, sample_batch: np.ndarray) -> None:
        """Effectue un passage à blanc avant chronométrage de l'inférence."""
        if len(sample_batch) > 0:
            _ = self.predict_proba(sample_batch[: min(8, len(sample_batch))])

    def predict_proba(self, W_X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Retourne les probabilités prédites de forme (N, C)."""
        Xs = self._shape_inputs(W_X)
        if self.backend == "tensorflow":
            return self.model.predict(Xs, batch_size=batch_size, verbose=0)
        P = self.model.predict_proba(Xs.reshape(len(Xs), -1))
        out = np.zeros((len(P), self.n_classes), dtype=np.float64)
        out[:, self.model.classes_] = P
        return out

    def save(self, directory: str) -> None:
        """Sauvegarde le modèle entraîné et ses métadonnées."""
        os.makedirs(directory, exist_ok=True)
        if self.backend == "tensorflow":
            model_file = f"{self.kind}.keras"
            self.model.save(os.path.join(directory, model_file))
        else:
            model_file = f"{self.kind}_sklearn.pkl"
            with open(os.path.join(directory, model_file), "wb") as f:
                pickle.dump(self.model, f)

        meta = {
            "kind": self.kind,
            "window": self.window,
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "epochs": self.epochs,
            "seed": self.seed,
            "patience": self.patience,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "backend": self.backend,
            "model_file": model_file,
            "history": self.history,
        }
        with open(os.path.join(directory, f"{self.kind}_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, directory: str, kind: str = "cnn_lstm") -> "HybridDeepClassifier":
        """Recharge un modèle sauvegardé depuis le disque."""
        with open(os.path.join(directory, f"{kind}_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)

        obj = cls.__new__(cls)
        obj.kind = meta["kind"]
        obj.window = int(meta["window"])
        obj.n_features = int(meta["n_features"])
        obj.n_classes = int(meta["n_classes"])
        obj.epochs = int(meta["epochs"])
        obj.seed = int(meta["seed"])
        obj.patience = int(meta["patience"])
        obj.batch_size = int(meta["batch_size"])
        obj.lr = float(meta["lr"])
        obj.backend = meta["backend"]
        obj.history = meta.get("history")

        model_path = os.path.join(directory, meta["model_file"])
        if obj.backend == "tensorflow":
            if not HAS_TF:
                raise RuntimeError("TensorFlow est requis pour recharger ce modèle .keras.")
            obj.model = models.load_model(model_path)
        else:
            with open(model_path, "rb") as f:
                obj.model = pickle.load(f)
        return obj

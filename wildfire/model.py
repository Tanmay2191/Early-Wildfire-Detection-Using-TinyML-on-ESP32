"""Scaling, the 1-D CNN and its training."""
import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import class_weight

L = tf.keras.layers


def fit_scaler(X_train):
    return MinMaxScaler().fit(X_train.reshape(-1, X_train.shape[-1]))


def scale(scaler, X):
    if len(X) == 0:
        return X.astype(np.float32)
    return scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)


def build_cnn(window, n_features, learning_rate):
    """~3.4 k parameters: small enough for the microcontroller after int8 quantization."""
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(window, n_features)),
        L.Conv1D(16, 3, activation="relu"),
        L.MaxPooling1D(2),
        L.Conv1D(32, 3, activation="relu"),
        L.MaxPooling1D(2),
        L.Flatten(),
        L.Dense(32, activation="relu"),
        L.Dropout(0.2),
        L.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                           tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall")])
    return model


def balanced_class_weights(y):
    """Each class gets the same total weight, so a fire window counts n_no_fire / n_fire times more."""
    w = class_weight.compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    return {0: float(w[0]), 1: float(w[1])}


class FitMonitor(tf.keras.callbacks.Callback):
    """Unweighted loss and PR-AUC on train and val after every epoch.

    Keras' training loss includes the class weights, so it can't be compared with val; these can.
    """

    def __init__(self, splits):
        super().__init__()
        self.splits = {k: v for k, v in splits.items() if len(v[1]) and 0 < v[1].sum() < len(v[1])}
        self.log = {f"{k}_{m}": [] for k in self.splits for m in ("loss", "pr_auc")}

    def on_epoch_end(self, epoch, logs=None):
        for k, (X, y) in self.splits.items():
            p = np.clip(self.model.predict(X, verbose=0, batch_size=1024).ravel(), 1e-7, 1 - 1e-7)
            self.log[f"{k}_loss"].append(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))
            self.log[f"{k}_pr_auc"].append(float(average_precision_score(y, p)))


def train_cnn(Xs_tr, y_tr, Xs_va, y_va, cfg, verbose=2):
    """Class-weighted training with early stopping on val loss. Returns (model, history, fit_monitor)."""
    tf.keras.utils.set_random_seed(cfg["SEED"])
    model = build_cnn(Xs_tr.shape[1], Xs_tr.shape[2], cfg["LEARNING_RATE"])
    monitor = FitMonitor({"train": (Xs_tr, y_tr), "val": (Xs_va, y_va)})
    callbacks, val_data = [monitor], None
    if len(y_va):
        val_data = (Xs_va, y_va)
        callbacks.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min",
                                                          patience=cfg["EARLY_STOP_PATIENCE"],
                                                          restore_best_weights=True))
    history = model.fit(Xs_tr, y_tr, validation_data=val_data, epochs=cfg["EPOCHS"],
                        batch_size=cfg["BATCH_SIZE"], class_weight=balanced_class_weights(y_tr),
                        shuffle=True, callbacks=callbacks, verbose=verbose)
    return model, history, monitor


def predict(model, X):
    if len(X) == 0:
        return np.empty(0, np.float32)
    return model.predict(X, verbose=0, batch_size=2048).ravel()

#!/usr/bin/env python3
"""
Confusion matrices for the deployed model (artifacts/) on its exported windows
(artifacts/preprocessed/model_input_*.csv), with the fog check and threshold the server uses.

Usage: python evaluate_model.py
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from wildfire import config, evaluation, model, windows  # noqa: E402
from wildfire.utils import utf8_console  # noqa: E402

ART = os.path.join(BASE_DIR, "artifacts")


def fires_caught(meta, y, alarm, window):
    """Group fire windows into separate fires (same session, starts within one window) and count caught ones."""
    pos = meta.assign(alarm=alarm)[y == 1].sort_values(["split", "session_id", "start_step"])
    new = (pos["split"].ne(pos["split"].shift()) | pos["session_id"].ne(pos["session_id"].shift())
           | (pos["start_step"].diff() > window))
    caught = pos.groupby(new.cumsum())["alarm"].any()
    return int(caught.sum()), len(caught)


def show(title, meta, y, p, thr, window):
    evaluation.print_confusion(title, y, p, thr)
    m = evaluation.metrics(y, p, thr)
    caught, n = fires_caught(meta, y, p >= thr, window)
    print(f"precision {m['precision']:.3f} | recall {m['recall']:.3f} | "
          f"false-alarm rate {m['fp'] / max(m['tn'] + m['fp'], 1):.3%} | fires caught {caught}/{n}")


def main():
    utf8_console()
    with open(os.path.join(ART, "run_info.json")) as f:
        info = json.load(f)
    cfg = {**config.as_dict(), **info["config"]}
    feature_cols, window, thr = info["feature_cols"], int(cfg["WINDOW_SIZE"]), float(info["optimal_threshold"])
    cnn = tf.keras.models.load_model(os.path.join(ART, "wildfire_model.keras"))
    scaler = joblib.load(os.path.join(ART, "scaler.joblib"))
    print(f"Model: {len(feature_cols)} inputs, window {window}, threshold {thr:.3f}")

    parts = {}
    for name in windows.SPLITS:
        frame = pd.read_csv(os.path.join(ART, "preprocessed", f"model_input_{name}.csv"), low_memory=False)
        s = windows.frame_to_windows(frame, feature_cols, window)
        fog = evaluation.fog_windows(s.X, scaler, feature_cols, cfg)
        parts[name] = (s.meta.assign(split=name), s.y, np.where(fog, 0.0, model.predict(cnn, s.X)))

    meta, y, p = parts["test"]
    show("TEST (never used for training or threshold tuning)", meta, y, p, thr, window)
    syn = meta["synthetic"].to_numpy(bool) if "synthetic" in meta else np.zeros(len(y), bool)
    if syn.any() and (~syn).any():
        show("TEST, real logs only", meta[~syn], y[~syn], p[~syn], thr, window)
        show("TEST, synthetic only", meta[syn], y[syn], p[syn], thr, window)

    meta_all = pd.concat([parts[k][0] for k in parts], ignore_index=True)
    y_all, p_all = (np.concatenate([parts[k][i] for k in parts]) for i in (1, 2))
    show("WHOLE DATA (train + val + test)", meta_all, y_all, p_all, thr, window)
    print("Note: whole-data numbers include training and threshold-tuning windows; judge the model by TEST.")
    for name in ("train", "val"):
        show(f"{name.upper()} only", *parts[name], thr, window)


if __name__ == "__main__":
    main()

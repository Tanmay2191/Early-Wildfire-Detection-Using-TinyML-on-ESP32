"""Training pipeline steps. train_wildfire.py runs them all; the notebook runs them one at a time."""
import glob
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import cleaning, evaluation, export, features, labels, logs, model, windows


@dataclass
class Dataset:
    df: pd.DataFrame                 # one row per reading: values, features, labels
    feature_cols: list
    file_split: dict = field(default_factory=dict)   # synthetic file -> "train" / "val" / "test"


def load_dataset(cfg, real=True, synthetic=False):
    """Read, clean, sessionise, add features and label. Real logs use the rule, synthetic logs ground truth."""
    real_files = sorted(glob.glob(cfg["RAW_GLOB"])) if real else []
    syn_files = sorted(glob.glob(os.path.join(cfg["SYNTHETIC_DIR"], "SYNTHETIC_*.txt"))) if synthetic else []
    if not real_files and not syn_files:
        raise FileNotFoundError(f"No log files found (cwd: {os.getcwd()})")

    df = logs.read_logs(real_files + syn_files)
    syn_names = {os.path.basename(p) for p in syn_files}
    df["is_synthetic"] = df["source_file"].isin(syn_names)
    print(f"Loaded {len(real_files)} real and {len(syn_files)} synthetic files: {len(df):,} readings "
          f"from {df['MAC'].nunique()} nodes")

    df, stats = cleaning.clean(df, cfg)
    print(f"Cleaning: {stats['out_of_range']} out-of-range values, {stats['pm_corrupted']} corrupted and "
          f"{stats['pm25_above_pm10']} PM2.5>PM10 PM readings blanked, {stats['pm_capped']} capped at "
          f"{cfg['PM_SATURATION']}")

    df = features.assign_sessions(df, cfg)
    sizes = df.groupby("session_id").size()
    print(f"{sizes.size} sessions; length min/median/max = {sizes.min()}/{int(sizes.median())}/{sizes.max()}")
    df = features.add_features(df, cfg)
    feature_cols, dropped = features.feature_columns(df, cfg)
    if dropped:
        print(f"Dropped low-coverage channels: {dropped}")

    parts = labels.rule_labels(df, cfg)
    df["rule_event"] = parts["event"]
    df["event"] = parts["event"]
    df["scenario"] = np.where(df["is_synthetic"], "normal", "real")
    file_split = {}
    if syn_files:
        truth = pd.read_csv(os.path.join(cfg["SYNTHETIC_DIR"], "ground_truth.csv"),
                            parse_dates=["start_time", "end_time"])
        manifest = pd.read_csv(os.path.join(cfg["SYNTHETIC_DIR"], "manifest.csv"))
        file_split = dict(zip(manifest["file"], manifest["split"]))
        event, scenario = labels.truth_labels(df, truth[truth["file"].isin(syn_names)], cfg)
        syn = df["is_synthetic"].to_numpy()
        df.loc[syn, "event"] = event[syn]
        df.loc[syn, "scenario"] = scenario[syn]
    if real_files:
        labels.print_rule_breakdown(parts, ~df["is_synthetic"])
    if syn_files:
        s = df["is_synthetic"]
        print(f"Synthetic: {int((df.loc[s, 'event'] == 1).sum()):,} of {int(s.sum()):,} readings fire "
              f"(ground truth), {int(df.loc[s, 'event'].isna().sum()):,} unknown")
    print(f"{len(feature_cols)} features: {feature_cols}")
    return Dataset(df, feature_cols, file_split)


def split_and_scale(data, cfg):
    """Windows -> train/val/test, MinMax scaler fitted on train. Returns (splits, scaled splits, scaler)."""
    splits = windows.make_windows(data.df, data.feature_cols, cfg, data.file_split)
    windows.print_split_sizes(splits)
    tr = splits["train"]
    if len(tr) == 0 or len(np.unique(tr.y)) < 2:
        raise RuntimeError("The training split needs both fire and no-fire windows.")
    if len(splits["test"]) == 0 or splits["test"].y.sum() == 0:
        print("WARNING: no fire windows in test; recall cannot be measured.")
    scaler = model.fit_scaler(tr.X)
    scaled = {k: windows.Split(model.scale(scaler, s.X), s.y, s.meta) for k, s in splits.items()}
    return splits, scaled, scaler


def export_csv(data, scaled, cfg, csv_dir):
    """features_per_reading.csv (unscaled, one row per reading) and model_input_<split>.csv (what the model sees)."""
    cols = (["source_file", "epoch", "MAC", "session_id", "seq", "ts"] + cfg["RAW_CHANNELS"]
            + ["Temp_base", "PM25_bg", "Gas_ref"] + data.feature_cols
            + ["is_synthetic", "scenario", "rule_event", "event"])
    export.save_csv(data.df[cols], os.path.join(csv_dir, "features_per_reading.csv"),
                    index=False, float_format="%.6g")
    for name, s in scaled.items():
        frame = windows.windows_to_frame(s, data.feature_cols, cfg["WINDOW_SIZE"])
        path = export.save_csv(frame, os.path.join(csv_dir, f"model_input_{name}.csv"),
                               index_label="window", float_format="%.5g")
        print(f"Saved {path}: {len(frame):,} windows")


def predict_gated(cnn, scaled, scaler, feature_cols, cfg):
    """Model probability per split, set to 0 where the fog check fires (as on the server)."""
    out = {}
    for name, s in scaled.items():
        fog = evaluation.fog_windows(s.X, scaler, feature_cols, cfg)
        out[name] = np.where(fog, 0.0, model.predict(cnn, s.X))
    return out


def evaluate(scaled, probs, cfg):
    """Pick the threshold on val, score every split. Returns (threshold, metrics dict)."""
    thr = evaluation.pick_threshold(scaled["val"].y, probs["val"], cfg["F_BETA"])
    print(f"Decision threshold (max F{cfg['F_BETA']:g} on val): {thr:.3f}")
    metrics = {f"cnn_float_{k}": evaluation.report(f"CNN float32 ({k})", s.y, probs[k], thr)
               for k, s in scaled.items()}
    te = scaled["test"]
    syn = te.meta["synthetic"].to_numpy(bool) if len(te) else np.zeros(0, bool)
    if syn.any():
        metrics["cnn_float_test_real"] = evaluation.report("CNN (test, real)", te.y[~syn], probs["test"][~syn], thr)
        metrics["cnn_float_test_synthetic"] = evaluation.report("CNN (test, synthetic)", te.y[syn],
                                                                probs["test"][syn], thr)
        table = evaluation.by_scenario(te.meta[syn], te.y[syn], probs["test"][syn], thr)
        print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        metrics["synthetic_test_by_scenario"] = table.to_dict(orient="records")
    return thr, metrics


def quantize(cnn, scaled, scaler, feature_cols, thr, metrics, cfg, workdir):
    """int8 model for the firmware; checks it decides like the float model on test."""
    tflite_bytes = export.to_int8_tflite(cnn, scaled["train"].X, cfg["SEED"], workdir)
    q = export.Int8Model(tflite_bytes)
    te = scaled["test"]
    fog = evaluation.fog_windows(te.X, scaler, feature_cols, cfg)
    q_te = np.where(fog, 0.0, q.predict(te.X))
    print(f"int8 model: {len(tflite_bytes)} bytes")
    metrics["cnn_int8_test"] = evaluation.report("CNN int8 (test)", te.y, q_te, thr)
    if len(te):
        p_te = np.where(fog, 0.0, model.predict(cnn, te.X))
        metrics["float_int8_agreement"] = float(np.mean((q_te >= thr) == (p_te >= thr)))
        print(f"float/int8 decision agreement on test: {metrics['float_int8_agreement']:.1%}")
    return tflite_bytes, q

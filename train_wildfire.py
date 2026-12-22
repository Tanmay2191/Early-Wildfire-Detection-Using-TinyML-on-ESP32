#!/usr/bin/env python3
"""
TinyML wildfire detection: train the 1-D CNN and write the artifacts.
Created by Tanmay Patel

  python train_wildfire.py                             # real logs only -> artifacts/
  python train_wildfire.py --output-dir DIR --no-csv   # used by monthly_retrain.py

Outputs: wildfire_model.keras, scaler.joblib, run_info.json (server), wildfire_model.h (firmware),
and preprocessed/*.csv (the data the model was trained and tested on).
"""
import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from wildfire import config, evaluation, export, model, pipeline  # noqa: E402
from wildfire.utils import utf8_console  # noqa: E402


def run(output_dir, export_csv=True):
    cfg = config.as_dict()
    data = pipeline.load_dataset(cfg, real=True, synthetic=cfg["USE_SYNTHETIC"])
    splits, scaled, scaler = pipeline.split_and_scale(data, cfg)
    if export_csv:
        pipeline.export_csv(data, scaled, cfg, os.path.join(output_dir, "preprocessed"))

    tr, va = scaled["train"], scaled["val"]
    cnn, history, monitor = model.train_cnn(tr.X, tr.y, va.X, va.y, cfg)
    probs = pipeline.predict_gated(cnn, scaled, scaler, data.feature_cols, cfg)
    thr, metrics = pipeline.evaluate(scaled, probs, cfg)
    fit = evaluation.fit_check(history, monitor, metrics["cnn_float_test"].get("pr_auc"), cfg)

    os.makedirs(output_dir, exist_ok=True)
    tflite_bytes, q = pipeline.quantize(cnn, scaled, scaler, data.feature_cols, thr, metrics, cfg, output_dir)
    header = export.c_header(tflite_bytes, q, scaler, data.feature_cols, thr, cfg)
    run_info = {
        "files": sorted(data.df["source_file"].unique().tolist()),
        "feature_cols": data.feature_cols,
        "optimal_threshold": thr,
        "config": cfg,
        "split_sizes": {k: [len(s), int(s.y.sum())] for k, s in splits.items()},
        "metrics": metrics,
        "fit_check": fit,
    }
    export.save_artifacts(output_dir, cnn, scaler, header, run_info)
    print(f"\nDone. Artifacts in '{output_dir}/'")
    return run_info


def main():
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=config.OUTPUT_DIR)
    ap.add_argument("--no-csv", action="store_true", help="skip the preprocessed-data CSV export")
    args = ap.parse_args()
    os.chdir(BASE_DIR)                   # data paths in config are relative to the project folder
    run(args.output_dir, export_csv=not args.no_csv)


if __name__ == "__main__":
    main()

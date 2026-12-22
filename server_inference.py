#!/usr/bin/env python3
"""
Wildfire detection on the gateway server.

Replays a gateway log as a live stream:   python server_inference.py <log_file.txt>

Features come from the same code as training (wildfire/). Settings, feature list and threshold are read
from artifacts/run_info.json, so a retrained model is picked up without editing this file.
After the model: a noise gate (no smoke and no heat -> 0) and the fog check; DEBOUNCE_CYCLES predictions
in a row above the threshold raise an alarm.
"""
import collections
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
from wildfire import cleaning, config, features, logs  # noqa: E402
from wildfire.labels import is_fog  # noqa: E402
from wildfire.utils import utf8_console  # noqa: E402

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")


class CentralInferenceEngine:
    def __init__(self, artifacts_dir=ARTIFACTS_DIR):
        with open(os.path.join(artifacts_dir, "run_info.json")) as f:
            info = json.load(f)
        self.cfg = {**config.as_dict(), **info["config"]}     # settings the model was trained with
        self.feature_cols = info["feature_cols"]
        self.threshold = float(info["optimal_threshold"])
        self.model = tf.keras.models.load_model(os.path.join(artifacts_dir, "wildfire_model.keras"))
        self.scaler = joblib.load(os.path.join(artifacts_dir, "scaler.joblib"))
        if self.scaler.n_features_in_ != len(self.feature_cols):
            raise RuntimeError("scaler.joblib and run_info.json come from different training runs.")

        c = self.cfg
        self.window = int(c["WINDOW_SIZE"])
        self.min_readings = max(self.window, int(c["WARMUP_STEPS"]))
        # enough history for the temperature EMA and the PM/gas background of every row in the window
        self.max_history = max(400, int(12 * c["BASELINE_SPAN"]), int(c["PM_BG_WINDOW"]) + self.window)

        self.buffers = collections.defaultdict(list)       # recent readings per node
        self.session_counts = collections.defaultdict(int)  # readings since the node's session started
        self.debounce = collections.defaultdict(int)
        self.last_ts = {}
        self.seen_timestamps = False
        print(f"Model loaded: {len(self.feature_cols)} features, threshold {self.threshold:.1%}\n")

    # ---- sessions (same rules as training) ----
    def reset_node(self, mac):
        for d in (self.buffers, self.session_counts, self.debounce):
            d.pop(mac, None)

    def gateway_restart(self):
        """A restart starts new sessions only in logs without timestamps (training does the same)."""
        if self.cfg["WAITING_BREAKS_TIMED_LOGS"] or not self.seen_timestamps:
            for d in (self.buffers, self.session_counts, self.debounce, self.last_ts):
                d.clear()

    def _track_gap(self, mac, ts):
        self.seen_timestamps = True
        last = self.last_ts.get(mac)
        if last is not None and (ts - last).total_seconds() > self.cfg["GAP_BREAK_S"]:
            print(f"[{mac}] gap of {ts - last} since last reading: starting a new session")
            self.reset_node(mac)
        self.last_ts[mac] = ts

    # ---- features and decision ----
    def _features(self, buf):
        df = pd.DataFrame(buf).reindex(columns=self.cfg["PMS_FIELDS"] + self.cfg["SCALAR_FIELDS"]).astype(float)
        df, _ = cleaning.clean(df, self.cfg)
        df = df.ffill(limit=self.cfg["FFILL_LIMIT"]).assign(session_id=0)
        return features.add_features(df, self.cfg)

    def _gate(self, df, prob, mac):
        """Noise gate and fog check: both can only lower the probability to 0."""
        c = self.cfg
        recent_pm25 = df["PM2_5"].iloc[-(int(c["SMOKE_RECENT"]) + 1):].max()
        last = df.iloc[-1]
        hot = last["Temp_rise"] >= c["HOT_RISE"]
        if not (recent_pm25 >= c["SMOKE_WEAK_PM25"]) and not hot:
            return 0.0
        if is_fog(last["Humidity_avg"], last["Temp_rise"], last["Gas_drop"], last["PM2_5_avg"], c):
            if prob >= self.threshold:
                print(f"[{mac}] fog check: humidity {last['Humidity_avg']:.1f}% -> not a fire")
            return 0.0
        return prob

    def process_reading(self, mac, reading, ts=None):
        if ts is not None:
            self._track_gap(mac, ts)
        buf = self.buffers[mac]
        buf.append(reading)
        if len(buf) > self.max_history:
            buf.pop(0)
        self.session_counts[mac] += 1
        n = self.session_counts[mac]
        if n < self.min_readings:
            if n == 1 or n % 10 == 0:
                print(f"[{mac}] warming up: {n}/{self.min_readings} readings")
            return

        df = self._features(buf)
        window = df[self.feature_cols].iloc[-self.window:]
        if window.isna().any().any():
            print(f"[{mac}] skipped: missing {window.columns[window.isna().any()].tolist()}")
            self.debounce[mac] = 0
            return

        x = self.scaler.transform(window.to_numpy(np.float32))[None].astype(np.float32)
        prob = float(np.clip(self.model.predict(x, verbose=0)[0, 0], 0.0, 1.0))
        prob = self._gate(df, prob, mac)

        self.debounce[mac] = self.debounce[mac] + 1 if prob >= self.threshold else 0
        temp, pm25, pm10 = (float(reading.get(k, np.nan)) for k in ("Temperature", "PM2_5", "PM10"))
        cycles = self.cfg["DEBOUNCE_CYCLES"]
        if self.debounce[mac] >= cycles:
            print(f"\n🚨 [ALARM] WILDFIRE CONFIRMED AT NODE {mac} 🚨")
            print(f"    Confidence : {prob * 100:.1f}%")
            print(f"    Temperature: {temp:.1f}°C")
            print(f"    PM2.5 Smoke: {pm25:.1f} µg/m³")
            print(f"    PM10 Dust: {pm10:.1f} µg/m³\n")
        print(f"[{mac}] Prob: {prob * 100:>5.1f}% | Temp: {temp:>4.1f}°C | PM2.5: {pm25:>4.1f} | "
              f"PM10: {pm10:>4.1f} | Debounce: {self.debounce[mac]}/{cycles}")


def run_simulation(path):
    engine = CentralInferenceEngine()
    print(f"Tailing log file: {path} ... Each node needs {engine.min_readings} readings "
          f"before the first prediction.\n")
    for kind, block in logs.iter_log(path):
        if kind == logs.RESTART:
            engine.gateway_restart()
        else:
            engine.process_reading(block["MAC"], block, block["ts"])


if __name__ == "__main__":
    utf8_console()
    if len(sys.argv) < 2:
        sys.exit("Usage: python server_inference.py <raw_log_file.txt>   (python3 on the Raspberry Pi)")
    run_simulation(sys.argv[1])

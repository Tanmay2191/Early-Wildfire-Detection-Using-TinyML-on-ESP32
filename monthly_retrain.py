#!/usr/bin/env python3
"""
Monthly retraining with a safety gate.

1. Train into a staging directory (the live artifacts are never touched during training).
2. Check the staged model: files present, test metrics present, precision >= MIN_PRECISION.
3. Only if it passes: back up the live artifacts, promote the staged ones, restart inference.
   If anything fails, the current model stays live and the inference service keeps running.

Raspberry Pi cron entry (crontab -e), first day of every month at midnight:
0 0 1 * * /usr/bin/python3 /home/pi/EWD_TinyML_server/monthly_retrain.py >> /home/pi/EWD_TinyML_server/retrain_log.txt 2>&1
"""
import datetime
import json
import os
import shutil
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from wildfire.utils import utf8_console  # noqa: E402

TRAIN_SCRIPT = os.path.join(BASE_DIR, "train_wildfire.py")
LIVE_DIR = os.path.join(BASE_DIR, "artifacts")
STAGING_DIR = os.path.join(BASE_DIR, "artifacts_staging")
BACKUP_DIR = os.path.join(BASE_DIR, "artifacts_backup")
MODEL_FILES = ["wildfire_model.keras", "scaler.joblib", "run_info.json", "wildfire_model.h"]
MIN_PRECISION = 0.30
SERVICE = "wildfire_inference.service"


def send_alert(reason):
    print("\n🚨 CRITICAL ALERT: MONTHLY RETRAINING REJECTED 🚨")
    print(f"   Reason: {reason}")
    print("   Action: Keeping the current model live; inference service left running.")
    # TODO: notify the administrator (SMS / MQTT)


def check_staged():
    """Returns (ok, reason, precision)."""
    missing = [f for f in MODEL_FILES if not os.path.isfile(os.path.join(STAGING_DIR, f))]
    if missing:
        return False, f"training did not produce {missing}", None
    try:
        with open(os.path.join(STAGING_DIR, "run_info.json")) as f:
            m = json.load(f).get("metrics", {}).get("cnn_float_test") or {}
    except (OSError, json.JSONDecodeError) as e:
        return False, f"could not read staged run_info.json ({e})", None
    if "precision" not in m:
        return False, "no test-set metrics (test split is empty)", None
    if int(m.get("positives", 0)) == 0:
        return False, "test split has no fire windows, so precision/recall cannot be measured", None
    precision = float(m["precision"])
    if precision < MIN_PRECISION:
        return False, f"new model precision {precision:.1%} is below {MIN_PRECISION:.0%}", precision
    return True, "ok", precision


def promote_staged():
    backup = os.path.join(BACKUP_DIR, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(backup, exist_ok=True)
    for name in MODEL_FILES:
        live = os.path.join(LIVE_DIR, name)
        if os.path.isfile(live):
            shutil.copy2(live, os.path.join(backup, name))
    print(f"Backed up current artifacts to {backup}")

    os.makedirs(LIVE_DIR, exist_ok=True)
    for name in MODEL_FILES:
        tmp = os.path.join(LIVE_DIR, name + ".new")
        shutil.copy2(os.path.join(STAGING_DIR, name), tmp)
        os.replace(tmp, os.path.join(LIVE_DIR, name))     # atomic per file
    print(f"Promoted new artifacts into {LIVE_DIR}")


def restart_service():
    print("Restarting the inference service to load the new model...")
    try:
        return subprocess.run(["sudo", "systemctl", "restart", SERVICE]).returncode == 0
    except FileNotFoundError:            # not a systemd host (e.g. a dev machine)
        print("   systemctl not available; restart the inference process manually.")
        return False


def main():
    utf8_console()
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] Starting monthly model retraining...")
    shutil.rmtree(STAGING_DIR, ignore_errors=True)
    result = subprocess.run([sys.executable, TRAIN_SCRIPT, "--output-dir", STAGING_DIR, "--no-csv"],
                            cwd=BASE_DIR, env=dict(os.environ, MPLBACKEND="Agg"))
    if result.returncode != 0:
        send_alert(f"training script exited with code {result.returncode}")
        sys.exit(1)

    ok, reason, precision = check_staged()
    if not ok:
        send_alert(reason)
        sys.exit(1)
    print(f"\n✅ Retraining successful. New precision: {precision:.1%}")
    promote_staged()
    if not restart_service():
        send_alert("new model promoted, but restarting the inference service failed")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Pipeline settings.

Training reads them from here and stores a copy in artifacts/run_info.json; the server and the
firmware header use that copy, so a deployed model always runs with the settings it was trained with.
"""

# ---- Data ----
RAW_GLOB = "sensor_data/*.txt"          # real gateway logs (labelled by the rule in labels.py)
SYNTHETIC_DIR = "synthetic_data"        # simulated deployments (ground truth); see generate_synthetic_data.py
USE_SYNTHETIC = False                   # the deployed model is trained on real logs only
OUTPUT_DIR = "artifacts"
SEED = 42

# ---- Sessions ----
SAMPLE_PERIOD_S = 300                   # one reading per node every 5 minutes
GAP_BREAK_S = 24 * SAMPLE_PERIOD_S      # silence longer than 2 h starts a new session (warm-up again)
WAITING_BREAKS_TIMED_LOGS = False       # a gateway restart starts new sessions only in logs without timestamps

# ---- Cleaning ----
PMS_FIELDS = ["PM1_0", "PM2_5", "PM10", "PMS_4", "PMS_5", "PMS_6"]
SCALAR_FIELDS = ["Temperature", "Pressure", "Humidity", "Gas"]
PM_COLS = ["PM1_0", "PM2_5", "PM10"]
RAW_CHANNELS = PM_COLS + SCALAR_FIELDS
VALID_RANGES = {                        # values outside become missing
    "Temperature": (-40, 125),
    "Humidity": (0, 100),
    "Pressure": (80000, 120000),        # Pa; catches 0 and corrupted readings
    "Gas": (0, None),
}
PM_GLITCH_ABOVE = 3000                  # corrupted PM reading -> blank PM1.0/2.5/10 together
PM_SATURATION = 1000                    # PMS5003 rated maximum; heavier smoke is capped here
FFILL_LIMIT = 3                         # missing readings bridged by forward-fill within a session

# ---- Features ----
ROLL_STEPS = 2                          # <channel>_avg = mean of the last 2 readings
BASELINE_SPAN = 24                      # temperature baseline = EMA over ~2 h
TEMP_BASE_CLIP = 40.0                   # temperature capped before it feeds the baseline
WARMUP_STEPS = 60                       # readings a session needs before its first prediction (5 h)
PM_BG_WINDOW = 360                      # readings used for a node's own "normal" PM2.5 and gas
PM_BG_QUANTILE = 0.2
GAS_REF_QUANTILE = 0.8
TREND_CHANNELS = ["Temperature", "Humidity", "Pressure", "Gas_log", "PM2_5", "PM10"]
LEVEL_CHANNELS = ["Temp_rise", "PM_fine_ratio", "PM25_rel", "Gas_drop"]
MIN_COVERAGE = 0.5                      # channels present in fewer rows than this are dropped

# ---- Fire label rule (real logs) ----
SMOKE_STRONG_PM25 = 35.0                # US EPA 24-h PM2.5 standard
SMOKE_WEAK_PM25 = 15.0                  # WHO 24-h PM2.5 guideline
STRONG_FACTOR, STRONG_MARGIN = 3.0, 25.0    # strong smoke: >= 3x and >= +25 above the node's background
WEAK_FACTOR, WEAK_MARGIN = 2.0, 10.0        # faint smoke:  >= 2x and >= +10 above the node's background
SMOKE_FINE_RATIO = 0.6                  # PM2.5/PM10 of smoke; dust is coarser
DUST_PM10 = 150.0                       # US EPA 24-h PM10 standard
PERSIST_WINDOW, PERSIST_MIN = 3, 2      # smoke in 2 of the 3 readings centred on this one
HOT_RISE = 10.0                         # deg C above baseline: heat + strong smoke = fire straight away
SMOKE_RECENT = 3                        # ... with strong smoke within +-3 readings
HEAT_RISE = 5.0                         # supporting sign for faint smoke
GAS_DROP = 0.20                         # supporting sign: gas resistance 20 % below its normal
NEIGHBOUR_ROUNDS = 2                    # supporting sign: another node smoky/hot within +-2 rounds
FOG_RH = 97.0                           # fog: humid, no heat, no combustion gas, not heavy smoke
FOG_GAS_DROP = 0.40
FOG_MAX_PM25 = 150.0

# ---- Windows and split ----
WINDOW_SIZE = 12                        # 12 readings = 1 hour
STRIDE = 2
TIME_SPLIT = (0.70, 0.20)               # per session: first 70 % train, next 20 % val, last 10 % test

# ---- Training ----
EPOCHS = 120
BATCH_SIZE = 32
LEARNING_RATE = 5e-4
EARLY_STOP_PATIENCE = 10
F_BETA = 2.0                            # threshold: recall counts 2x precision
FIT_UNDERFIT_PR_AUC = 0.70
FIT_OVERFIT_GAP = 0.15

# ---- Server ----
DEBOUNCE_CYCLES = 3                     # consecutive predictions above the threshold that raise an alarm


def as_dict():
    """All settings above, as stored in run_info.json."""
    return {k: v for k, v in globals().items() if k.isupper()}

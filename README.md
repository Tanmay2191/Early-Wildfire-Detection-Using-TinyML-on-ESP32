# Early Wildfire Detection Using TinyML on ESP32

ESP32 sensor nodes measure smoke particles, temperature, humidity, pressure and gas every 5 minutes. A small 1-D
convolutional neural network (CNN) looks at the last hour of readings and decides whether a wildfire is starting.
The model has about 3.4 k parameters, about 13 KB after int8 quantization, so it can run on the node itself. It
also runs on the gateway server, which raises the alarm.

This repository holds the server side and the model wrappers for the firmware:
- data cleaning and feature engineering
- the fire labelling rule
- model training and evaluation
- export to a C header for the firmware
- live inference
- comparison experiments on synthetic data

*Author: Tanmay Patel*

## How it works

```
ESP32 sensor node -> central node (gateway) -> gateway log (.txt) -> server_inference.py -> alarm
     PMS5003 (PM1.0 / PM2.5 / PM10)
     BME680 (temperature, humidity, pressure, gas resistance)
```

1. **Read** the gateway logs: one reading per node every ~300 s.
2. **Clean**:
   - Impossible values are removed.
   - A corrupted PM reading blanks PM1.0, PM2.5 and PM10 together.
   - Heavy smoke is capped at the sensor's rated maximum of 1000 µg/m³.
3. **Sessions**: one node's continuous run. A silence longer than 2 hours starts a new session.
4. **Features**: 16 per reading.
   - Average and change since the previous reading for temperature, humidity, pressure, log gas resistance,
     PM2.5 and PM10.
   - Four values measured against the node's own normal:
     - `Temp_rise`: temperature above its ~2-hour average
     - `PM_fine_ratio`: PM2.5 / PM10, high for smoke and low for dust
     - `PM25_rel`: PM2.5 compared with the node's background level
     - `Gas_drop`: fall in gas resistance compared with the node's normal level
5. **Labels**: real logs are labelled by a rule ([wildfire/labels.py](wildfire/labels.py)). A reading is fire when
   PM2.5 smoke is well above the node's normal level (US EPA and WHO PM2.5 limits, relative to the node's
   background) and one of these holds:
   - heat together with smoke
   - persistent strong smoke
   - faint smoke confirmed by heat, a gas drop or a neighbouring node
   - several nodes at once

   Dust, single-reading spikes, heat without smoke and fog are never fire.
6. **Windows**: 12 readings (1 hour), every 2 readings. Each session is split in time: first 70 % train, next 20 %
   val, last 10 % test.
7. **Model**: two Conv1D + max-pool blocks, then a dense layer, trained with balanced class weights and early
   stopping. The alarm threshold is the best F2 score on val, because missing a fire costs more than a false alarm.
8. **Export**: an int8 TFLite model and `artifacts/wildfire_model.h`, which holds the scaler, the threshold, the
   fog check and the model bytes, for the firmware.
9. **Server**:
   - [server_inference.py](server_inference.py) replays a log as a live stream.
   - A noise gate and a fog check suppress false alarms.
   - An alarm needs 3 consecutive detections.

All settings, with the reason for each, are in [wildfire/config.py](wildfire/config.py).

## Repository layout

| Path | What it is |
|---|---|
| `wildfire/` | The pipeline as a Python package: `logs`, `cleaning`, `features`, `labels`, `windows`, `model`, `evaluation`, `export`, `pipeline`, `config` |
| `01_data_preprocessing.ipynb` | Main notebook: real logs → features → windows → CNN → int8 model → `artifacts/` |
| `train_wildfire.py` | The same steps as the notebook, from the command line |
| `server_inference.py` | Live inference on a gateway log |
| `evaluate_model.py` | Confusion matrices of the live model on its saved train/val/test data |
| `monthly_retrain.py` | Retrains into a staging folder and promotes the new model only if it passes checks (cron on a Raspberry Pi) |
| `generate_synthetic_data.py` | Simulated field deployments with ground truth: fire scenarios (nearby fire, smouldering, grass fire, distant smoke …) and nuisances (trucks, dust storms, fog, stuck sensors …) |
| `artifacts/` | The deployed model: `wildfire_model.keras`, `scaler.joblib`, `run_info.json`, `wildfire_model.h` |
| `decision_tree_model.h` | A depth-5 decision tree in C (micromlgen) for the central node |
| `firmware/` | Firmware helpers: `tflm_wrapper.cpp` runs the CNN with TensorFlow Lite Micro, `dt_wrapper.cpp` wraps the decision tree, `dt_test.c` is a test program for the tree |
| `sensor_data/` | 21 real gateway logs |
| `synthetic_data/` | 100 synthetic logs, plus `ground_truth.csv`, `fire_events.csv`, `manifest.csv` |
| `*.txt` (root) | Short test logs for `server_inference.py` (`FIRE.txt`, `NOT_FIRE.txt`, `LOW_TEMP_SMOKE.txt` …) |
| `syn_model/` | Logistic regression vs decision tree vs 1-D CNN on the synthetic data (`train_syn_models.ipynb`) |
| `syn_model/experimental/` | CNN v2 experiment: log-scaled PM features, early stopping on PR-AUC, 5-seed ensemble |

Preprocessed CSVs (`*/preprocessed/`) are not in the repository. The notebooks and `train_wildfire.py` recreate them.

## Setup

Use Python 3.10–3.12. TensorFlow 2.21 has no build for newer versions.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install tensorflow==2.21.0 keras==3.15.1 numpy==2.5.2 pandas==3.0.5 scikit-learn==1.9.0 \
            matplotlib==3.11.1 seaborn==0.13.2 joblib==1.6.0 micromlgen==1.1.28 ipykernel==7.3.0
```

In VS Code or Jupyter, select this environment as the notebook kernel.

## Usage

```bash
# Train on the real logs and write the model to artifacts/
python train_wildfire.py
# (or run 01_data_preprocessing.ipynb cell by cell)

# Confusion matrices of the deployed model
python evaluate_model.py

# Replay a log through the live inference engine
python server_inference.py FIRE.txt

# Regenerate the synthetic data (100 files, seed 7)
python generate_synthetic_data.py --files 100 --seed 7
```

The model comparison on synthetic data is in the notebooks `syn_model/train_syn_models.ipynb` and
`syn_model/experimental/cnn_v2_experiment.ipynb`. Run `train_syn_models.ipynb` first.

> Running `01_data_preprocessing.ipynb` or `train_wildfire.py` replaces the model in `artifacts/`.

## Results

### Real logs (deployed model)

Test set: the last 10 % of each session, 5,371 windows, 27 of them fire.

| Precision | Recall | PR-AUC | int8 size | float/int8 agreement |
|---|---|---|---|---|
| 0.41 | 0.48 | 0.46 | 13.2 KB | 99.9 % |

The real test set has only 27 fire windows, so these numbers move noticeably from one run to the next.

### Synthetic data

Test set: 14,389 windows from whole held-out files, 1,290 of them fire. Each threshold is the model's best F2 on val.

| Model | Precision | Recall | F1 | MCC | PR-AUC | False alarms | Missed fires |
|---|---|---|---|---|---|---|---|
| Logistic regression (v2 features) | 0.455 | 0.883 | 0.600 | 0.586 | 0.728 | 1,367 | 151 |
| Decision tree (v2 features, tuned on val) | 0.647 | 0.906 | 0.755 | 0.739 | 0.869 | 639 | 121 |
| **1-D CNN v2 (5-seed ensemble)** | **0.670** | **0.909** | **0.772** | **0.756** | **0.904** | **576** | **118** |

With the same features and the same selection rules, the CNN v2 ensemble scores best on every metric. Its
clearest gains are on intermittent smoke plumes (more fire windows caught) and passing trucks (fewer false alarms).
The tree still gives fewer false alarms for dust, stuck sensors and fog. The per-scenario table is in the
experiment notebook.

## Limitations

- **Real-log labels come from a rule, not from recorded fires.** On real data the model can at best learn the
  rule. The temperature-rise and fog thresholds were set by engineering judgement (see the comments in
  [wildfire/config.py](wildfire/config.py)). Humidity reached fog level (≥ 97 %) in only 3 real readings, so the
  fog check has not been validated on real data.
- **Models trained only on synthetic data don't transfer to the real logs yet.** They raise false alarms on 21–30 %
  of normal real windows.
- **Retrained results vary slightly between computers.** Retraining on a different CPU gives slightly different
  numbers, because TensorFlow's floating-point rounding differs between processors.
- **The fit check compares only train and val.** It doesn't look at test.

"""Sensor value cleaning (training and server use the same function)."""
import numpy as np
import pandas as pd


def clean(df, cfg):
    """Blank impossible values. Returns (cleaned copy, counts of what was blanked).

    PM1.0 / PM2.5 / PM10 are cleaned together as one reading: a corrupted value or PM2.5 > PM10 blanks all
    three, and plausible heavy smoke above the sensor's rated maximum is capped.
    """
    df = df.copy()
    stats = {"out_of_range": 0}
    for col, (lo, hi) in cfg["VALID_RANGES"].items():
        bad = pd.Series(False, index=df.index)
        if lo is not None:
            bad |= df[col] < lo
        if hi is not None:
            bad |= df[col] > hi
        stats["out_of_range"] += int(bad.sum())
        df.loc[bad, col] = np.nan

    pm_cols = cfg["PM_COLS"]
    pm = df[pm_cols]
    glitch = (pm < 0).any(axis=1) | (pm > cfg["PM_GLITCH_ABOVE"]).any(axis=1)
    inconsistent = df["PM2_5"] > df["PM10"]
    stats["pm_corrupted"] = int(glitch.sum())
    stats["pm25_above_pm10"] = int((inconsistent & ~glitch).sum())
    stats["pm_capped"] = int(((pm > cfg["PM_SATURATION"]).any(axis=1) & ~glitch).sum())
    df.loc[glitch | inconsistent, pm_cols] = np.nan
    df[pm_cols] = df[pm_cols].clip(upper=cfg["PM_SATURATION"])
    return df, stats

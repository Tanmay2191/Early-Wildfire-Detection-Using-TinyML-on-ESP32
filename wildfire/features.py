"""Sessions and feature engineering.

A session is one node's continuous run of readings: same file and MAC, no silence longer than
GAP_BREAK_S, and (in logs without timestamps) no gateway restart. Rolling values never cross sessions.
"""
import numpy as np
import pandas as pd

NODE_KEYS = ["source_file", "sess_epoch", "MAC"]


def assign_sessions(df, cfg):
    """Sort readings and add `session_id`; short gaps are forward-filled within a session."""
    timed = df.groupby("source_file")["ts"].transform(lambda t: t.notna().mean() > 0.9)
    df["sess_epoch"] = np.where(timed & (not cfg["WAITING_BREAKS_TIMED_LOGS"]), 0, df["epoch"])
    df = df.sort_values(NODE_KEYS + ["ts", "seq"], kind="mergesort").reset_index(drop=True)

    gap = df.groupby(NODE_KEYS)["ts"].diff() > pd.Timedelta(seconds=cfg["GAP_BREAK_S"])
    segment = gap.groupby([df[k] for k in NODE_KEYS]).cumsum()
    df["session_id"] = df.assign(segment=segment).groupby(NODE_KEYS + ["segment"], sort=False).ngroup()

    raw = cfg["PMS_FIELDS"] + cfg["SCALAR_FIELDS"]
    df[raw] = df.groupby("session_id")[raw].ffill(limit=cfg["FFILL_LIMIT"])
    return df


def add_features(df, cfg, group="session_id"):
    """Add every derived column and feature, computed per `group` (one session, or one node on the server).

    Gas_log       ln(Gas)
    PM_fine_ratio PM2.5 / (PM10 + 1)
    Temp_rise     temperature above its ~2 h baseline (EMA, temperature capped at TEMP_BASE_CLIP)
    PM25_rel      ln(1+PM2.5) - ln(1+background), background = low quantile of the node's recent PM2.5
    Gas_drop      1 - Gas / reference, reference = high quantile of the node's recent gas resistance
    <ch>_avg      mean of the last ROLL_STEPS readings;  <ch>_roc  change since the previous reading
    """
    g = df.groupby(group)
    win = cfg["PM_BG_WINDOW"]
    df["Gas_log"] = np.log(df["Gas"].where(df["Gas"] > 0))
    df["PM_fine_ratio"] = df["PM2_5"] / (df["PM10"] + 1.0)
    df["Temp_base"] = (df["Temperature"].clip(upper=cfg["TEMP_BASE_CLIP"]).groupby(df[group])
                       .transform(lambda x: x.ewm(span=cfg["BASELINE_SPAN"], adjust=False).mean()))
    df["Temp_rise"] = df["Temperature"] - df["Temp_base"]
    df["PM25_bg"] = g["PM2_5"].transform(
        lambda x: x.rolling(win, min_periods=1).quantile(cfg["PM_BG_QUANTILE"]))
    df["PM25_rel"] = np.log1p(df["PM2_5"]) - np.log1p(df["PM25_bg"])
    df["Gas_ref"] = g["Gas"].transform(
        lambda x: x.rolling(win, min_periods=1).quantile(cfg["GAS_REF_QUANTILE"]))
    df["Gas_drop"] = 1.0 - df["Gas"] / df["Gas_ref"]

    trend = cfg["TREND_CHANNELS"]
    grp = df.groupby(group)[trend]
    avg = grp.rolling(cfg["ROLL_STEPS"], min_periods=1).mean().reset_index(level=0, drop=True)
    roc = grp.diff()
    for c in trend:
        df[f"{c}_avg"] = avg[c]
        df[f"{c}_roc"] = roc[c]
    first = df.groupby(group).cumcount() == 0
    df.loc[first, [f"{c}_roc" for c in trend]] = 0.0
    return df


def feature_columns(df, cfg):
    """Feature list, without channels that are missing in more than (1 - MIN_COVERAGE) of the rows."""
    coverage = df[cfg["TREND_CHANNELS"] + cfg["LEVEL_CHANNELS"]].notna().mean()
    dropped = coverage[coverage < cfg["MIN_COVERAGE"]].index.tolist()
    trend = [c for c in cfg["TREND_CHANNELS"] if c not in dropped]
    level = [c for c in cfg["LEVEL_CHANNELS"] if c not in dropped]
    return [f"{c}_avg" for c in trend] + [f"{c}_roc" for c in trend] + level, dropped

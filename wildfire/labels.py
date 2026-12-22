"""Fire labels: the rule for real logs, ground truth for synthetic logs, and the fog check.

Label values: 1 = fire, 0 = no fire, NaN = unknown (warm-up readings or missing PM2.5).

Rule (real logs) - fine-particle smoke well above the node's own normal, and one of:
  heat + smoke   node >= HOT_RISE above its baseline with strong smoke within +-SMOKE_RECENT readings
  strong smoke   in >= PERSIST_MIN of PERSIST_WINDOW readings (a wandering plume still counts)
  faint smoke    in >= PERSIST_MIN of PERSIST_WINDOW readings, plus heat, a gas drop or a smoky/hot neighbour
  several nodes  one strong-smoke reading while another node is smoky or hot
Never fire: dust (coarse PM10), single-reading spikes, heat without smoke, stuck sensors, and fog.
"""
import numpy as np
import pandas as pd


def is_fog(humidity_avg, temp_rise, gas_drop, pm25, cfg):
    """Optical PM sensors count fog droplets as particles: humid, no heat, no combustion gas, not heavy smoke."""
    return ((humidity_avg >= cfg["FOG_RH"]) & (temp_rise < cfg["HEAT_RISE"])
            & (gas_drop < cfg["FOG_GAS_DROP"]) & (pm25 < cfg["FOG_MAX_PM25"]))


def known_mask(df, cfg):
    warm = df.groupby("session_id").cumcount() < cfg["WARMUP_STEPS"]
    return ~warm & df["PM2_5"].notna()


def _centred(flag, sess, width, how):
    r = flag.astype(float).groupby(sess).transform(
        lambda x: x.rolling(width, center=True, min_periods=1).sum())
    return r if how == "sum" else r > 0


def _other_nodes(df, flag, rounds):
    """True where ANOTHER node of the same file/epoch has `flag` within +-rounds reporting rounds."""
    out = pd.Series(False, index=df.index)
    order = df.sort_values(["source_file", "epoch", "seq"], kind="mergesort").index
    tmp = df.loc[order, ["source_file", "epoch", "MAC"]].assign(w=flag.loc[order].to_numpy())
    for _, g in tmp.groupby(["source_file", "epoch"], sort=False):
        macs = g["MAC"].unique()
        if len(macs) < 2 or not g["w"].any():
            continue
        win = 2 * rounds * len(macs) + 1
        w = g["w"].to_numpy()
        count = np.zeros(len(g))
        for m in macs:
            is_m = (g["MAC"] == m).to_numpy()
            near = pd.Series((is_m & w).astype(float)).rolling(win, center=True, min_periods=1).max().to_numpy()
            count += near * ~is_m
        out.loc[g.index] = count >= 1
    return out


def rule_labels(df, cfg):
    """Apply the label rule. Returns a DataFrame of boolean parts (for reporting) and `event`."""
    sess = df["session_id"]
    pm25, pm10, bg = df["PM2_5"], df["PM10"], df["PM25_bg"]
    fine = pm25 / pm10.clip(lower=1.0)

    dust = (pm10 >= cfg["DUST_PM10"]) & (fine < cfg["SMOKE_FINE_RATIO"])
    smoke_like = (fine >= cfg["SMOKE_FINE_RATIO"]) & ~dust
    strong = (smoke_like & (pm25 >= cfg["SMOKE_STRONG_PM25"])
              & (pm25 >= cfg["STRONG_FACTOR"] * bg) & (pm25 >= bg + cfg["STRONG_MARGIN"]))
    weak = (smoke_like & (pm25 >= cfg["SMOKE_WEAK_PM25"])
            & (pm25 >= cfg["WEAK_FACTOR"] * bg) & (pm25 >= bg + cfg["WEAK_MARGIN"]))
    heat = df["Temp_rise"] >= cfg["HEAT_RISE"]
    hot = df["Temp_rise"] >= cfg["HOT_RISE"]
    gas = df["Gas_drop"] >= cfg["GAS_DROP"]

    pw, pmin, rounds = cfg["PERSIST_WINDOW"], cfg["PERSIST_MIN"], cfg["NEIGHBOUR_ROUNDS"]
    parts = pd.DataFrame({
        "heat_smoke": hot & _centred(strong, sess, 2 * cfg["SMOKE_RECENT"] + 1, "any"),
        "strong_smoke": strong & (_centred(strong, sess, pw, "sum") >= pmin),
        "faint_smoke": (weak & (_centred(weak, sess, pw, "sum") >= pmin)
                        & (heat | gas | _other_nodes(df, weak | hot, rounds))),
        "several_nodes": strong & _other_nodes(df, strong | hot, rounds),
        "fog": is_fog(df["Humidity_avg"], df["Temp_rise"], df["Gas_drop"], pm25, cfg),
        "dust": dust, "spike": strong | weak, "heat": heat, "smoke_like": smoke_like,
    })
    fire = parts[["heat_smoke", "strong_smoke", "faint_smoke", "several_nodes"]].any(axis=1) & ~parts["fog"]
    parts["event"] = np.where(known_mask(df, cfg), fire.astype(float), np.nan)
    return parts


def print_rule_breakdown(parts, real_mask):
    k = real_mask & parts["event"].notna()
    fire = parts["event"] == 1
    print("Real logs - fire label breakdown (readings after warm-up; a reading can match several):")
    for name, col in (("heat + smoke", "heat_smoke"), ("strong smoke (2 of 3)", "strong_smoke"),
                      ("faint smoke + heat/gas/node", "faint_smoke"), ("several nodes at once", "several_nodes")):
        print(f"  fire, {name:28s}: {int((parts[col] & k).sum())}")
    print(f"  not fire, single smoke spike    : {int((parts['spike'] & ~fire & k).sum())}")
    print(f"  not fire, dust                  : {int((parts['dust'] & k).sum())}")
    print(f"  not fire, fog                   : {int((parts['fog'] & parts['spike'] & k).sum())}")
    print(f"  not fire, heat without smoke    : {int((parts['heat'] & ~fire & k).sum())}")
    print(f"Real: {int((fire & real_mask).sum())} of {int(real_mask.sum())} readings fire, "
          f"{int(parts.loc[real_mask, 'event'].isna().sum())} unknown")


def truth_labels(df, truth, cfg):
    """Synthetic logs: a reading is fire if it lies inside a fire event of its (file, MAC).

    Returns (event, scenario): scenario names the fire or nuisance event a reading is in, else "normal".
    """
    scenario = np.full(len(df), "normal", dtype=object)
    fire = np.zeros(len(df), bool)
    rows_of = df.groupby(["source_file", "MAC"]).indices
    ts_all = df["ts"].to_numpy()
    for r in truth.sort_values("is_fire").itertuples():      # fires last: an overlap is named after the fire
        idx = rows_of.get((r.file, r.MAC))
        if idx is None:
            continue
        ts = ts_all[idx]
        hit = idx[(ts >= np.datetime64(r.start_time)) & (ts <= np.datetime64(r.end_time))]
        scenario[hit] = r.scenario
        fire[hit] |= r.is_fire == 1
    event = np.where(known_mask(df, cfg), fire.astype(float), np.nan)
    return event, scenario

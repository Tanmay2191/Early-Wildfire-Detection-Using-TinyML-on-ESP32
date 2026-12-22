"""Gateway log parsing.

Two block formats exist; a block is one sensor reading:
  old:  "MAC: <mac>" then "PMS: ...", "Temperature: ..." ...
  new:  "Timestamp: <ts>", "Sensor Node MAC: <mac>", "Central Node MAC: ..." then the same fields
"Waiting for Node Assignment" means the gateway restarted.
"""
import os

import numpy as np
import pandas as pd

from . import config as C

RESTART = "restart"
READING = "reading"


def _num(token):
    try:
        return float(token)
    except ValueError:
        return np.nan            # "null" and corrupted tokens


def _values(fields):
    out = {}
    pms = fields.get("PMS", "").split(",")
    for i, name in enumerate(C.PMS_FIELDS):
        out[name] = _num(pms[i]) if i < len(pms) else np.nan
    for name in C.SCALAR_FIELDS:
        out[name] = _num(fields.get(name, ""))
    return out


def iter_log(path):
    """Yield (RESTART, None) for a gateway restart and (READING, block) for each reading, in file order.

    block: MAC, seq (line number), ts (pd.Timestamp or None) and the numeric fields of config.PMS_FIELDS
    and config.SCALAR_FIELDS (NaN when missing).
    """
    block, fields, pending_ts = None, None, None

    def finish():
        block.update(_values(fields))
        return block

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if "Waiting for Node Assignment" in line:
                if block is not None:
                    yield READING, finish()
                    block = None
                yield RESTART, None
            elif line.startswith("Timestamp:"):
                ts = pd.to_datetime(line.split(":", 1)[1].strip(), errors="coerce")
                pending_ts = None if pd.isna(ts) else ts
            elif line.startswith(("MAC:", "Sensor Node MAC:")):
                if block is not None:
                    yield READING, finish()
                block = {"MAC": line.split(":", 1)[1].strip(), "seq": line_no, "ts": pending_ts}
                fields, pending_ts = {}, None
            elif block is not None and ":" in line:
                key, val = line.split(":", 1)
                fields[key.strip()] = val.strip()
    if block is not None:
        yield READING, finish()


def read_log(path):
    """One row per reading; `epoch` counts gateway restarts."""
    rows, epoch = [], 0
    for kind, block in iter_log(path):
        if kind == RESTART:
            epoch += 1
        else:
            rows.append({**block, "epoch": epoch})
    df = pd.DataFrame(rows)
    df.insert(0, "source_file", os.path.basename(path))
    df["ts"] = pd.to_datetime(df["ts"]) if len(df) else pd.Series(dtype="datetime64[ns]")
    return df


def read_logs(paths):
    frames = [read_log(p) for p in paths]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)

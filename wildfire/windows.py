"""Model windows and the train / val / test split.

A window is WINDOW_SIZE consecutive readings of one session; it is fire if any reading in it is fire.
Windows with a missing feature, or with an unknown label and no fire, are dropped.
Split: synthetic files go whole to the split named in their manifest; real sessions are split in time
(first TIME_SPLIT[0] train, next TIME_SPLIT[1] val, rest test; windows straddling a boundary are dropped).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
META_COLS = ["session_id", "source_file", "MAC", "epoch", "start_step", "synthetic", "scenario"]


@dataclass
class Split:
    X: np.ndarray        # (n, WINDOW_SIZE, n_features), unscaled until scaled
    y: np.ndarray        # (n,) 0/1
    meta: pd.DataFrame   # one row per window

    def __len__(self):
        return len(self.y)


def _csum(a):
    return np.concatenate([[0], np.cumsum(a, dtype=np.int64)])


def _time_split(n, starts, ends, time_split):
    b1, b2 = int(n * time_split[0]), int(n * sum(time_split))
    split = np.full(len(starts), -1)
    split[ends <= b1] = 0
    split[(starts >= b1) & (ends <= b2)] = 1
    split[starts >= b2] = 2
    return split


def make_windows(df, feature_cols, cfg, file_split=None):
    """Returns {"train": Split, "val": Split, "test": Split}.

    file_split: {file name: "train"/"val"/"test"} for synthetic files; other files use the time split.
    The window's scenario is the fire in it, else a nuisance in it, else the session's background label.
    """
    W, file_split = cfg["WINDOW_SIZE"], file_split or {}
    parts = {k: ([], [], []) for k in range(3)}
    for sid, s in df.groupby("session_id", sort=False):
        n = len(s)
        if n < W:
            continue
        feat = s[feature_cols].to_numpy(np.float32)
        ev = s["event"].to_numpy()
        c_nan, c_pos, c_unk = _csum(np.isnan(feat).any(axis=1)), _csum(ev == 1), _csum(np.isnan(ev))
        starts = np.arange(0, n - W + 1, cfg["STRIDE"])
        ends = starts + W
        label = (c_pos[ends] - c_pos[starts]) > 0
        ok = ((c_nan[ends] - c_nan[starts]) == 0) & (label | ((c_unk[ends] - c_unk[starts]) == 0))

        src = s["source_file"].iloc[0]
        if src in file_split:
            split = np.full(len(starts), SPLITS.index(file_split[src]))
        else:
            split = _time_split(n, starts, ends, cfg["TIME_SPLIT"])

        sc = s["scenario"].to_numpy()
        rank = np.where(ev == 1, 2, np.where(np.isin(sc, ["normal", "real"]), 0, 1)) * 10 ** 6 + np.arange(n)
        pick = np.lib.stride_tricks.sliding_window_view(rank, W)[starts].max(axis=1) % 10 ** 6
        wins = np.lib.stride_tricks.sliding_window_view(feat, W, axis=0)
        for k in range(3):
            m = ok & (split == k)
            if not m.any():
                continue
            X, y, M = parts[k]
            X.append(wins[starts[m]].transpose(0, 2, 1))
            y.append(label[m].astype(np.int32))
            M.append(pd.DataFrame({"session_id": sid, "source_file": src, "MAC": s["MAC"].iloc[0],
                                   "epoch": s["epoch"].iloc[0], "start_step": starts[m],
                                   "synthetic": src in file_split, "scenario": sc[pick][m]}))

    out = {}
    for k, name in enumerate(SPLITS):
        X, y, M = parts[k]
        out[name] = Split(np.concatenate(X) if X else np.empty((0, W, len(feature_cols)), np.float32),
                          np.concatenate(y) if y else np.empty(0, np.int32),
                          pd.concat(M, ignore_index=True) if M else pd.DataFrame(columns=META_COLS))
    return out


def print_split_sizes(splits):
    for name, s in splits.items():
        syn = s.meta["synthetic"].to_numpy(bool) if len(s) else np.zeros(0, bool)
        rate = f"{s.y.mean():.1%}" if len(s) else "n/a"
        line = f"{name:5s}: {len(s):6,} windows, {int(s.y.sum()):5,} fire ({rate})"
        if syn.any():
            line += (f"  |  real {int((~syn).sum()):,} ({int(s.y[~syn].sum())} fire), "
                     f"synthetic {int(syn.sum()):,} ({int(s.y[syn].sum())} fire)")
        print(line)


def windows_to_frame(split, feature_cols, window):
    """One row per window: metadata, label, then t00_<feature> ... t11_<feature> (X.reshape(n, -1) order)."""
    cols = [f"t{t:02d}_{c}" for t in range(window) for c in feature_cols]
    body = pd.DataFrame(split.X.reshape(len(split), -1), columns=cols)
    body.insert(0, "label", split.y)
    return pd.concat([split.meta.reset_index(drop=True), body], axis=1)


def frame_to_windows(frame, feature_cols, window):
    """Inverse of windows_to_frame."""
    cols = [f"t{t:02d}_{c}" for t in range(window) for c in feature_cols]
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"CSV does not match the model's features (e.g. {missing[0]})")
    X = frame[cols].to_numpy(np.float32).reshape(len(frame), window, len(feature_cols))
    meta = frame[[c for c in META_COLS if c in frame.columns]].copy()
    return Split(X, frame["label"].to_numpy(np.int32), meta)

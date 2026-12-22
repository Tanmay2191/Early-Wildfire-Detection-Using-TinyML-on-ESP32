"""Decision threshold, metrics, the fog check on windows, and the fit check."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, fbeta_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

MODEL_COLORS = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3 (colour-blind safe as a set)

from .labels import is_fog


def pick_threshold(y, p, beta):
    """Threshold with the best F-beta on (y, p); 0.5 if y has a single class."""
    if len(y) == 0 or y.sum() in (0, len(y)):
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    fb = (1 + beta ** 2) * prec * rec / np.maximum(beta ** 2 * prec + rec, 1e-12)
    return float(thr[np.argmax(fb[:-1])])


def metrics(y, p, thr):
    """Confusion counts and scores at `thr`; {} for an empty split."""
    if len(y) == 0:
        return {}
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    both = 0 < y.sum() < len(y)
    return {"windows": int(len(y)), "positives": int(y.sum()), "threshold": float(thr),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "accuracy": float(accuracy_score(y, yhat)),
            "balanced_acc": float(balanced_accuracy_score(y, yhat)),
            "precision": float(precision_score(y, yhat, zero_division=0)),
            "recall": float(recall_score(y, yhat, zero_division=0)),
            "specificity": float(tn / max(1, tn + fp)),
            "f1": float(f1_score(y, yhat, zero_division=0)),
            "f2": float(fbeta_score(y, yhat, beta=2, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, yhat)),
            "roc_auc": float(roc_auc_score(y, p)) if both else None,
            "pr_auc": float(average_precision_score(y, p)) if both else None}


def report(name, y, p, thr):
    m = metrics(y, p, thr)
    if not m:
        print(f"{name}: no windows")
        return m
    pr = "n/a" if m["pr_auc"] is None else f"{m['pr_auc']:.3f}"
    print(f"{name:24s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} PR-AUC={pr}  "
          f"[TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}]")
    return m


def print_confusion(title, y, p, thr):
    m = metrics(y, p, thr)
    if not m:
        return
    print(f"\n{title}: {m['windows']:,} windows, {m['positives']:,} fire")
    print(f"{'':16s}{'pred: no fire':>16s}{'pred: FIRE':>14s}")
    print(f"{'actual: no fire':16s}{m['tn']:>16,}{m['fp']:>14,}")
    print(f"{'actual: FIRE':16s}{m['fn']:>16,}{m['tp']:>14,}")


def fog_windows(Xs, scaler, feature_cols, cfg):
    """True where the window's last reading is fog (the model's output is then set to 0)."""
    if len(Xs) == 0:
        return np.zeros(0, bool)
    last = pd.DataFrame(scaler.inverse_transform(Xs[:, -1, :]), columns=feature_cols)
    return is_fog(last["Humidity_avg"], last["Temp_rise"], last["Gas_drop"], last["PM2_5_avg"], cfg).to_numpy()


def by_scenario(meta, y, p, thr):
    """Synthetic windows per scenario: recall on fire scenarios, false-alarm rate on the others."""
    d = meta.assign(y=y, alarm=p >= thr, node=meta["source_file"] + "|" + meta["MAC"])
    rows = []
    for scen, g in d.groupby("scenario"):
        fires = g[g["y"] == 1]
        rows.append({"scenario": scen, "windows": len(g), "fire_windows": len(fires),
                     "recall": fires["alarm"].mean() if len(fires) else np.nan,
                     "node_fires_caught": (f"{fires.groupby('node')['alarm'].any().sum()}/{fires['node'].nunique()}"
                                           if len(fires) else ""),
                     "false_alarm_rate": (g["alarm"] & (g["y"] == 0)).sum() / max(1, (g["y"] == 0).sum())})
    return pd.DataFrame(rows).sort_values(["fire_windows", "false_alarm_rate"], ascending=False)


def fit_check(history, monitor, test_pr_auc, cfg):
    """UNDER-FITTING / OVER-FITTING / GOOD FIT from the unweighted PR-AUC at the epoch early stopping kept."""
    h = history.history
    epochs_run = len(h["loss"])
    best_epoch = int(np.argmin(h["val_loss"])) + 1 if "val_loss" in h else epochs_run

    def at_best(key):
        v = monitor.log.get(key) or []
        return v[best_epoch - 1] if len(v) >= best_epoch else None

    tr, va = at_best("train_pr_auc"), at_best("val_pr_auc")
    if tr is None or va is None:
        status, advice = "UNKNOWN", "Train or val split lacks one of the classes."
    elif tr < cfg["FIT_UNDERFIT_PR_AUC"]:
        status = "UNDER-FITTING"
        advice = (f"Train PR-AUC {tr:.2f} < {cfg['FIT_UNDERFIT_PR_AUC']}: the model can't separate fire from "
                  "no-fire even on its training data (noisy labels, missing information or too small a model).")
    elif tr - va > cfg["FIT_OVERFIT_GAP"]:
        status = "OVER-FITTING"
        advice = (f"Train PR-AUC {tr:.2f} is much higher than val {va:.2f}: try more data, more dropout, "
                  "a smaller model or fewer epochs.")
    else:
        status = "GOOD FIT"
        advice = f"Train ({tr:.2f}) and val ({va:.2f}) PR-AUC are close."

    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    print("=" * 70)
    print("FIT CHECK")
    print(f"  epochs run       : {epochs_run} of {cfg['EPOCHS']} (kept epoch {best_epoch})")
    print(f"  PR-AUC           : train {fmt(tr)} | val {fmt(va)} | test {fmt(test_pr_auc)}")
    print(f"  loss (unweighted): train {fmt(at_best('train_loss'))} | val {fmt(at_best('val_loss'))}")
    print(f"  STATUS           : {status}\n  {advice}")
    print("=" * 70)
    return {"status": status, "advice": advice, "epochs_run": epochs_run, "best_epoch": best_epoch,
            "pr_auc": {"train": tr, "val": va, "test": test_pr_auc},
            "loss_unweighted": {"train": at_best("train_loss"), "val": at_best("val_loss")},
            "history": {**{k: [float(x) for x in v] for k, v in h.items()}, **monitor.log}}


def plot_confusion(rows, title):
    """One confusion matrix per model; rows are metrics() dicts with a "model" key. Returns the figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(rows), figsize=(5 * len(rows), 4.6), squeeze=False)
    for ax, r in zip(axes[0], rows):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}\n({share[i, j]:.1%})", ha="center", va="center", fontsize=11,
                    color="white" if share[i, j] > 0.5 else "#191919")
        ax.set_title(f"{r['model']}\nP {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}", fontsize=10)
        ax.set_xticks([0, 1], ["no fire", "fire"])
        ax.set_yticks([0, 1], ["no fire", "fire"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
    fig.suptitle(title)
    fig.tight_layout()
    return fig

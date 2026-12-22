"""
Fair tuning of the 1-D CNN and the decision tree on the synthetic data.

  * every choice (architecture, hyper-parameters, seed, threshold) is made on VAL only;
  * TEST is used once, at the end, for the chosen CNN and the chosen tree;
  * the tree gets its own grid search with the same selection rule (best F2 on val);
  * the two best CNN designs are trained with 3 seeds each.

Run from the project folder:   python -u syn_model/tune_models.py
Outputs: syn_model/tuning/
"""
import json
import os
import sys
import time

import joblib
import pandas as pd
import tensorflow as tf
from sklearn.tree import DecisionTreeClassifier

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from wildfire import config, evaluation, model, pipeline  # noqa: E402

OUT = os.path.join(HERE, "tuning")
SEEDS = (42, 7, 123)
L = tf.keras.layers

CONFIGS = {
    "C0_original_arch":  dict(filters=[16, 32], dense=32),
    "C1_wider":          dict(filters=[32, 64], dense=64),
    "C2_wider_bn":       dict(filters=[32, 64], dense=64, bn=True),
    "C3_global_pool":    dict(filters=[32, 64, 64], padding="same", head="global", bn=True, dense=64),
    "C4_last_step_skip": dict(filters=[32, 64], dense=64, last_step=True),
    "C5_skip_bn_l2":     dict(filters=[32, 64], dense=64, last_step=True, bn=True, l2=1e-4, dropout=0.3),
    "C6_dilated_skip":   dict(filters=[32, 32, 64], padding="same", dilations=[1, 2, 4], pool=False,
                              head="global", last_step=True, bn=True, dense=64),
    "C7_skip_no_cw":     dict(filters=[32, 64], dense=64, last_step=True, class_weight=False),
}


def build(arch, window, n_features):
    reg = tf.keras.regularizers.l2(arch["l2"]) if arch.get("l2") else None
    inp = tf.keras.Input(shape=(window, n_features))
    x = inp
    for i, f in enumerate(arch["filters"]):
        x = L.Conv1D(f, 3, padding=arch.get("padding", "valid"),
                     dilation_rate=arch.get("dilations", [1] * 9)[i], kernel_regularizer=reg)(x)
        if arch.get("bn"):
            x = L.BatchNormalization()(x)
        x = L.Activation("relu")(x)
        last_layer = i == len(arch["filters"]) - 1
        if arch.get("pool", True) and not (last_layer and arch.get("head") == "global"):
            x = L.MaxPooling1D(2)(x)
    if arch.get("head") == "global":
        x = L.Concatenate()([L.GlobalMaxPooling1D()(x), L.GlobalAveragePooling1D()(x)])
    else:
        x = L.Flatten()(x)
    if arch.get("last_step"):            # the latest reading also goes straight to the dense layer
        x = L.Concatenate()([x, L.Flatten()(L.Cropping1D((window - 1, 0))(inp))])
    x = L.Dense(arch.get("dense", 32), activation="relu", kernel_regularizer=reg)(x)
    x = L.Dropout(arch.get("dropout", 0.2))(x)
    m = tf.keras.Model(inp, L.Dense(1, activation="sigmoid")(x))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    return m


def load_synthetic():
    os.chdir(ROOT)
    cfg = config.as_dict()
    _, scaled, _ = pipeline.split_and_scale(pipeline.load_dataset(cfg, real=False, synthetic=True), cfg)
    return cfg, scaled


def flat(X):
    return X.reshape(len(X), -1)


def score(name, y, p, thr):
    return {"model": name, **evaluation.metrics(y, p, thr)}


def val_f2(y, p, beta):
    thr = evaluation.pick_threshold(y, p, beta)
    return evaluation.metrics(y, p, thr)["f2"], thr


def train(arch, tr, va, seed, beta):
    tf.keras.utils.set_random_seed(seed)
    m = build(arch, tr.X.shape[1], tr.X.shape[2])
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=15,
                                                  restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5,
                                                      patience=6, min_lr=1e-5)]
    t = time.time()
    h = m.fit(tr.X, tr.y, validation_data=(va.X, va.y), epochs=150, batch_size=256, shuffle=True,
              class_weight=model.balanced_class_weights(tr.y) if arch.get("class_weight", True) else None,
              callbacks=callbacks, verbose=0)
    p_va = model.predict(m, va.X)
    f2, thr = val_f2(va.y, p_va, beta)
    return m, {"val_f2": f2, "val_pr_auc": evaluation.metrics(va.y, p_va, thr)["pr_auc"], "thr": thr,
               "epochs": len(h.history["loss"]), "params": m.count_params(), "secs": time.time() - t}


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cfg, scaled = load_synthetic()
    tr, va, te = scaled["train"], scaled["val"], scaled["test"]
    beta = cfg["F_BETA"]

    print("\n=== Decision tree grid (selected on val F2) ===")
    trees = []
    for depth in [4, 6, 8, 10, 12, 16]:
        for leaf in [5, 20, 50, 100, 200]:
            dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced",
                                        random_state=cfg["SEED"]).fit(flat(tr.X), tr.y)
            f2, thr = val_f2(va.y, dt.predict_proba(flat(va.X))[:, 1], beta)
            trees.append({"max_depth": depth, "min_leaf": leaf, "val_f2": f2, "thr": thr, "model": dt})
    trees = pd.DataFrame(trees).sort_values("val_f2", ascending=False)
    print(trees.drop(columns="model").head(8).round(4).to_string(index=False))
    best_dt = trees.iloc[0]

    print("\n=== CNN designs, seed 42 (selected on val F2) ===", flush=True)
    search = []
    for name, arch in CONFIGS.items():
        _, r = train(arch, tr, va, cfg["SEED"], beta)
        search.append({"config": name, **r})
        print(f"  {name:20s} val F2 {r['val_f2']:.4f}  val PR-AUC {r['val_pr_auc']:.4f}  "
              f"{r['params']:6,} params  {r['epochs']:3d} ep  {r['secs']:.0f} s", flush=True)
    search = pd.DataFrame(search).sort_values("val_f2", ascending=False)
    search.to_csv(os.path.join(OUT, "cnn_search.csv"), index=False, float_format="%.4f")

    print("\n=== Top 2 designs, 3 seeds each ===", flush=True)
    runs, models = [], {}
    for name in search["config"].head(2):
        for seed in SEEDS:
            m, r = train(CONFIGS[name], tr, va, seed, beta)
            models[(name, seed)] = (m, r["thr"])
            runs.append({"config": name, "seed": seed, **r})
            print(f"  {name:20s} seed {seed:3d}  val F2 {r['val_f2']:.4f}  val PR-AUC {r['val_pr_auc']:.4f}",
                  flush=True)
    runs = pd.DataFrame(runs)
    print(runs.groupby("config")[["val_f2", "val_pr_auc"]].agg(["mean", "std"]).round(4).to_string())
    best_cfg = runs.groupby("config")["val_f2"].mean().idxmax()
    best_seed = int(runs[runs["config"] == best_cfg].sort_values("val_f2").iloc[-1]["seed"])
    print(f"Chosen CNN: {best_cfg} (best mean val F2), seed {best_seed} (best val F2 of its 3 seeds)")

    # ---- TEST, once ----
    original = tf.keras.models.load_model(os.path.join(HERE, "cnn_model.keras"))
    cnn, cnn_thr = models[(best_cfg, best_seed)]
    final = {
        "Decision Tree (tuned)": (best_dt.model.predict_proba(flat(te.X))[:, 1], best_dt.thr),
        "1-D CNN (original)": (model.predict(original, te.X),
                               evaluation.pick_threshold(va.y, model.predict(original, va.X), beta)),
        "1-D CNN (tuned)": (model.predict(cnn, te.X), cnn_thr),
    }
    rows = [score(k, te.y, p, t) for k, (p, t) in final.items()]
    res = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.width", 220)
    print(f"\n=== TEST ({len(te):,} windows, {int(te.y.sum()):,} fire) ===")
    print(res[["threshold", "accuracy", "balanced_acc", "precision", "recall", "specificity", "f1", "f2", "mcc",
               "roc_auc", "pr_auc", "tp", "fp", "fn", "tn"]].round(3).to_string())

    spread = [score(f"seed {s}", te.y, model.predict(models[(best_cfg, s)][0], te.X),
                         models[(best_cfg, s)][1]) for s in SEEDS]
    sp = pd.DataFrame(spread).set_index("model")[["precision", "recall", "f1", "f2", "mcc", "pr_auc", "fp", "fn"]]
    print(f"\nTuned CNN ({best_cfg}) on test, all 3 seeds:\n{sp.round(3).to_string()}")
    print("mean:", sp.mean().round(3).to_dict())

    print("\nTest by scenario (fire: recall | others: false-alarm rate):")
    tab = {k: evaluation.by_scenario(te.meta, te.y, p, t).set_index("scenario")
           .pipe(lambda d: d["recall"].fillna(d["false_alarm_rate"])) for k, (p, t) in final.items()}
    counts = te.meta.assign(y=te.y).groupby("scenario")["y"].agg(windows="size", fire_windows="sum")
    print(pd.concat([counts, pd.DataFrame(tab)], axis=1).sort_values("fire_windows", ascending=False)
          .round(2).to_string())

    cnn.save(os.path.join(OUT, "cnn_tuned.keras"))
    joblib.dump(best_dt.model, os.path.join(OUT, "decision_tree_tuned.joblib"))
    res.to_csv(os.path.join(OUT, "test_comparison.csv"), float_format="%.4f")
    runs.to_csv(os.path.join(OUT, "cnn_seeds.csv"), index=False, float_format="%.4f")
    evaluation.plot_confusion(rows, "Synthetic TEST set after tuning").savefig(
        os.path.join(OUT, "confusion_matrices_tuned.png"), dpi=120)
    with open(os.path.join(OUT, "chosen.json"), "w") as f:
        json.dump({"cnn_config": best_cfg, "cnn_arch": CONFIGS[best_cfg], "cnn_seed": best_seed,
                   "cnn_threshold": cnn_thr, "dt_max_depth": int(best_dt.max_depth),
                   "dt_min_leaf": int(best_dt.min_leaf), "dt_threshold": float(best_dt.thr)}, f, indent=2)
    print(f"\nSaved to {OUT}  (total {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

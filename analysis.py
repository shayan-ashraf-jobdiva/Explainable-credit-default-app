"""Report figures and LIME sensitivity experiments. Usage: python analysis.py figures | lime"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import train
from explain import ART, explain, load

FIG = Path("results/figures")
FIG.mkdir(parents=True, exist_ok=True)
model, meta, ex = load()
test = pd.read_csv(ART / "test.csv.gz")
FEATS = meta["features"]


def figures():
    X, y = test[FEATS], test["default"]
    p_lgbm = model.predict_proba(X)[:, 1]
    p_lr = joblib.load(ART / "baseline.joblib").predict_proba(X)[:, 1]

    # Random Forest was not saved, so refit it with its recorded best parameters on the same split.
    df = train.load(meta["data_file"])
    Xa, ya = df.drop(columns="default"), df["default"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(Xa, ya, test_size=0.2, stratify=ya, random_state=train.SEED)
    assert Xte.reset_index(drop=True).equals(X.reset_index(drop=True)), "split differs from train.py"
    comp = pd.read_csv("results/model_comparison.csv").set_index("model")
    rf = RandomForestClassifier(random_state=train.SEED, n_jobs=-1,
                                **json.loads(comp.loc["random_forest", "params"])).fit(Xtr, ytr)
    p_rf = rf.predict_proba(X)[:, 1]
    for name, p in [("logistic_regression", p_lr), ("random_forest", p_rf), ("lightgbm", p_lgbm)]:
        auc = roc_auc_score(y, p)
        assert abs(auc - comp.loc[name, "test_auc"]) < 1e-3, (name, auc)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p, c in [("Logistic regression", p_lr, "#6b7280"), ("Random Forest", p_rf, "#1d4ed8"),
                       ("LightGBM", p_lgbm, "#c2410c")]:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right")
    ax.set_title("ROC curves on the held-out test set")
    fig.tight_layout(); fig.savefig(FIG / "roc_curves.png", dpi=200); plt.close(fig)

    thr = meta["threshold"]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(y, p_lgbm >= thr, display_labels=["No default", "Default"],
                                            ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"LightGBM at threshold {thr:.2f}")
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png", dpi=200); plt.close(fig)
    pd.crosstab(y, p_lgbm >= thr, rownames=["actual"], colnames=["predicted_default"]).to_csv(
        "results/confusion_matrix.csv")

    Xs = X.sample(500, random_state=1)
    sv = ex["shap"].shap_values(Xs, check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATS).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv("results/global_shap_importance.csv")
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top.index, top.values, color="#c2410c")
    ax.set_xlabel("Mean absolute SHAP value (probability of default)")
    ax.set_title("Global feature importance (500 test rows)")
    fig.tight_layout(); fig.savefig(FIG / "shap_global_importance.png", dpi=200); plt.close(fig)

    shap.summary_plot(sv, Xs, max_display=12, show=False)
    plt.title("SHAP values by feature (500 test rows)")
    plt.gcf().tight_layout(); plt.gcf().savefig(FIG / "shap_beeswarm.png", dpi=200, bbox_inches="tight"); plt.close()
    print(imp.head(12).round(4).to_string())


def lime_experiments():
    sample = test.sample(50, random_state=7)            # same 50 rows as evaluate.py
    lime = ex["lime"]
    default_kw = np.sqrt(len(FEATS)) * 0.75
    set_kw = lambda kw: setattr(lime.base, "kernel_fn", lambda d: np.sqrt(np.exp(-(d ** 2) / kw ** 2)))
    rows = []

    def run(setting, value, kw, ns):
        set_kw(kw)
        for i in sample.index:
            r = explain(test.loc[[i]], model, meta, ex, seed=42, num_samples=ns)
            rows.append({"setting": setting, "value": value, "index": i, "lime_r2": r["r2"],
                         "agreement": r["agreement"], "direction": r["direction"]})
        print(setting, value, "done", flush=True)

    for ns in [1000, 5000, 20000]:
        run("num_samples", ns, default_kw, ns)
    for kw in [1.0, 2.0, default_kw, 8.0]:
        run("kernel_width", round(float(kw), 2), kw, 5000)
    d = pd.DataFrame(rows)
    d.to_csv("results/lime_sensitivity_rows.csv", index=False)
    s = d.groupby(["setting", "value"]).agg(mean_r2=("lime_r2", "mean"), median_r2=("lime_r2", "median"),
                                           mean_agreement=("agreement", "mean"),
                                           mean_direction=("direction", "mean")).reset_index()
    s.to_csv("results/lime_sensitivity.csv", index=False)
    print(s.round(3).to_string())
    cases = d[d["index"].isin([1137, 1178, 1208]) & (d.setting == "kernel_width")]
    cases.pivot(index="index", columns="value", values="lime_r2").to_csv("results/lime_kernel_cases.csv")
    print(cases.pivot(index="index", columns="value", values="lime_r2").round(3))

    # Seed stability for the same observation as the seed experiment, by number of samples
    set_kw(default_kw)
    obs, out = sample.index[0], []
    for ns in [1000, 5000, 20000]:
        runs = [explain(test.loc[[obs]], model, meta, ex, seed=s, num_samples=ns) for s in range(5)]
        out.append({"num_samples": ns, "distinct_top3_sets": len({frozenset(r["top_lime"]) for r in runs}),
                    "same_top1": len({r["top_lime"][0] for r in runs}) == 1,
                    "r2_min": min(r["r2"] for r in runs), "r2_max": max(r["r2"] for r in runs),
                    "pay1_weight_std": float(np.std([r["lime"]["PAY_1"] for r in runs]))})
    o = pd.DataFrame(out)
    o.to_csv("results/lime_seed_vs_samples.csv", index=False)
    print(o.round(4).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for a, key, xl in [(ax[0], "num_samples", "LIME samples (kernel width default)"),
                       (ax[1], "kernel_width", "Kernel width (5,000 samples)")]:
        t = s[s.setting == key]
        a.plot(t["value"].astype(float), t["mean_r2"], "o-", color="#c2410c", label="mean R²")
        a.plot(t["value"].astype(float), t["mean_agreement"], "s--", color="#1d4ed8", label="mean top-3 agreement")
        a.set_xlabel(xl); a.set_xscale("log"); a.legend(fontsize=8)
    ax[0].set_title("Effect of sample size"); ax[1].set_title("Effect of neighbourhood width")
    fig.tight_layout(); fig.savefig(FIG / "lime_sensitivity.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    {"figures": figures, "lime": lime_experiments}[sys.argv[1]]()

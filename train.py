"""Train, tune and compare models. Usage: python train.py data/<file> [--allow-small]"""
import argparse, json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CAT = ["SEX", "EDUCATION", "MARRIAGE"]


def load(path):
    if path.endswith((".xls", ".xlsx")):
        df = pd.read_excel(path, header=1)  # official UCI file has a two-row header
    else:
        df = pd.read_csv(path)
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "default",
                            "default.payment.next.month": "default"})
    df = df.drop(columns=["ID"], errors="ignore")
    # Fixed rules from the data dictionary (nothing is learned from data, so no leakage)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--allow-small", action="store_true", help="development runs only")
    a = ap.parse_args()
    df = load(a.data)
    if len(df) < 25000 and not a.allow_small:
        raise SystemExit(f"Only {len(df)} rows; the project needs at least 25,000.")
    X, y = df.drop(columns="default"), df["default"].astype(int)
    assert X.shape[1] > 15 and not X.isna().any().any()
    Path("artifacts").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    eda = {"rows": len(df), "features": X.shape[1], "default_rate": float(y.mean()),
           "duplicate_rows": int(df.duplicated().sum())}
    X.describe().T.to_csv("results/eda_summary.csv")
    X.corrwith(y).sort_values().to_csv("results/eda_target_correlation.csv")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    num = [c for c in X.columns if c not in CAT]
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    searches = {
        "logistic_regression": (
            Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=5000))]),
            {"m__C": [0.001, 0.01, 0.1, 1, 10], "m__class_weight": [None, "balanced"]}, 10),
        "random_forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {"n_estimators": [200, 400], "max_depth": [6, 10, 14, None],
             "min_samples_leaf": [5, 20, 50], "max_features": ["sqrt", 0.5]}, 15),
        "lightgbm": (
            LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1),
            {"n_estimators": [200, 400, 700], "learning_rate": [0.01, 0.02, 0.05],
             "num_leaves": [7, 15, 31], "min_child_samples": [20, 50, 100],
             "subsample": [0.8, 1.0], "colsample_bytree": [0.7, 1.0],
             "reg_lambda": [0, 1, 5]}, 30),
    }
    fitted, rows = {}, []
    for name, (est, grid, n) in searches.items():
        s = RandomizedSearchCV(est, grid, n_iter=n, cv=cv, random_state=SEED, n_jobs=-1,
                               scoring={"auc": "roc_auc", "ap": "average_precision"}, refit="auc")
        s.fit(Xtr, ytr)
        pd.DataFrame(s.cv_results_).to_csv(f"results/search_{name}.csv", index=False)
        i = s.best_index_
        rows.append({"model": name, "cv_auc": s.best_score_,
                     "cv_auc_std": s.cv_results_["std_test_auc"][i],
                     "cv_ap": s.cv_results_["mean_test_ap"][i], "params": json.dumps(s.best_params_)})
        fitted[name] = s.best_estimator_
        print(name, round(s.best_score_, 4), flush=True)

    # Final model and thresholds are chosen on training data only
    best = max((r for r in rows if r["model"] != "logistic_regression"), key=lambda r: r["cv_auc"])["model"]
    grid = np.linspace(0.05, 0.75, 141)
    for r in rows:
        m = fitted[r["model"]]
        oof = cross_val_predict(m, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        t = float(grid[np.argmax([f1_score(ytr, oof >= g) for g in grid])])
        p = m.predict_proba(Xte)[:, 1]
        yhat = p >= t
        r.update(threshold=t, test_auc=roc_auc_score(yte, p), test_ap=average_precision_score(yte, p),
                 test_f1=f1_score(yte, yhat), test_precision=precision_score(yte, yhat),
                 test_recall=recall_score(yte, yhat),
                 test_bal_acc=balanced_accuracy_score(yte, yhat), test_brier=brier_score_loss(yte, p))
    res = pd.DataFrame(rows)
    res.to_csv("results/model_comparison.csv", index=False)

    thr = float(res.set_index("model").loc[best, "threshold"])
    joblib.dump(fitted[best], "artifacts/model.joblib", compress=3)
    joblib.dump(fitted["logistic_regression"], "artifacts/baseline.joblib", compress=3)
    Xtr.to_csv("artifacts/background.csv.gz", index=False)
    Xte.assign(default=yte).to_csv("artifacts/test.csv.gz", index=False)
    meta = {"model": best, "threshold": thr, "features": list(X.columns), "categorical": CAT,
            "ranges": {c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in X.columns},
            "medians": Xtr.median().to_dict(), "data_file": a.data, "eda": eda}
    Path("artifacts/meta.json").write_text(json.dumps(meta, indent=2))
    print(eda)
    print("selected:", best)
    print(res.drop(columns="params").round(4).T.to_string())


if __name__ == "__main__":
    main()

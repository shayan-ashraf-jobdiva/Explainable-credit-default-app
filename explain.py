"""LIME + SHAP for one observation. Both explain P(default) of the same model."""
import json
import sys
from pathlib import Path
import dill, joblib, numpy as np, pandas as pd, shap
from lime.lime_tabular import LimeTabularExplainer

ART = Path(__file__).parent / "artifacts"


PYVER = f"{sys.version_info.major}.{sys.version_info.minor}"


def make_explainers():
    """Build LIME and SHAP from the saved model and background data (no model retraining)."""
    model, meta = joblib.load(ART / "model.joblib"), json.loads((ART / "meta.json").read_text())
    bg = pd.read_csv(ART / "background.csv.gz")
    feats = meta["features"]
    cat_idx = [feats.index(c) for c in meta["categorical"]]
    labels = {"SEX": {1: "male", 2: "female"},
              "EDUCATION": {1: "graduate school", 2: "university", 3: "high school", 4: "other"},
              "MARRIAGE": {1: "married", 2: "single", 3: "other"}}
    names = {feats.index(c): [labels[c].get(i, str(i)) for i in range(max(labels[c]) + 1)] for c in labels}
    lime = LimeTabularExplainer(bg.values.astype(float), feature_names=feats, categorical_features=cat_idx,
                                categorical_names=names, class_names=["no default", "default"],
                                discretize_continuous=True, random_state=42)
    tree = shap.TreeExplainer(model, data=bg.sample(100, random_state=42), model_output="probability",
                              feature_perturbation="interventional")
    return {"lime": lime, "shap": tree}


def build_explainers():
    """Run once after train.py; saves both explainers and the Python version that wrote them."""
    with open(ART / "explainers.dill", "wb") as f:
        dill.dump(make_explainers(), f)
    (ART / "explainers.pyver").write_text(PYVER)


def load():
    """Load saved explainers. dill stores LIME's functions as bytecode, which only runs on the Python
    minor version that saved it, so on any other version the explainers are rebuilt from the saved
    background data instead."""
    tag = ART / "explainers.pyver"
    if tag.exists() and tag.read_text().strip() == PYVER:
        with open(ART / "explainers.dill", "rb") as f:
            ex = dill.load(f)
    else:
        ex = make_explainers()
    return joblib.load(ART / "model.joblib"), json.loads((ART / "meta.json").read_text()), ex


def explain(row, model, meta, ex, seed=42, num_samples=5000):
    """row: one-row DataFrame with the model's features."""
    feats = meta["features"]
    row = row[feats]
    predict = lambda a: model.predict_proba(pd.DataFrame(a, columns=feats))
    prob = float(model.predict_proba(row)[0, 1])

    lime = ex["lime"]
    rs = np.random.RandomState(seed)
    for obj in (lime, lime.base, lime.discretizer):
        obj.random_state = rs
    e = lime.explain_instance(row.values[0].astype(float), predict, labels=(1,),
                              num_features=len(feats), num_samples=num_samples)
    weights = dict(e.local_exp[1])
    lw = pd.Series([weights.get(i, 0.0) for i in range(len(feats))], index=feats)

    sv = ex["shap"].shap_values(row, check_additivity=False)
    base = ex["shap"].expected_value
    if isinstance(sv, list):          # some tree models return one array per class
        sv, base = sv[1], base[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv, base = sv[:, :, 1], np.asarray(base)[1]
    sw = pd.Series(sv[0], index=feats)
    base = float(np.ravel(base)[-1])

    top_l = list(lw.abs().sort_values(ascending=False).index[:3])
    top_s = list(sw.abs().sort_values(ascending=False).index[:3])
    shared = [f for f in top_l if f in top_s]
    return {
        "prob": prob, "lime": lw, "shap": sw, "top_lime": top_l, "top_shap": top_s,
        "r2": float(e.score), "surrogate": float(np.ravel(e.local_pred)[0]),
        "base": base, "reconstructed": base + float(sw.sum()),
        "recon_error": abs(base + float(sw.sum()) - prob),
        "agreement": len(shared) / 3,
        "direction": float(np.mean([np.sign(lw[f]) == np.sign(sw[f]) for f in shared])) if shared else np.nan,
    }


if __name__ == "__main__":
    build_explainers()
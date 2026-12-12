"""Evaluate explanations on 50 random test rows (covers the 30 minimum) and check seed stability."""
import pandas as pd
from explain import ART, explain, load

model, meta, ex = load()
test = pd.read_csv(ART / "test.csv.gz")
sample = test.sample(50, random_state=7)
rows = []
for i in sample.index:
    r = explain(test.loc[[i]], model, meta, ex)
    rows.append({"index": i, "actual": test.at[i, "default"], "prob": r["prob"], "surrogate": r["surrogate"],
                 "lime_r2": r["r2"], "shap_error": r["recon_error"], "agreement": r["agreement"],
                 "direction": r["direction"], "top_lime": " ".join(r["top_lime"]),
                 "top_shap": " ".join(r["top_shap"])})
d = pd.DataFrame(rows)
d.to_csv("results/explanation_eval.csv", index=False)
summary = d[["lime_r2", "shap_error", "agreement", "direction"]].agg(["count", "mean", "median", "std", "min", "max"]).T
summary.to_csv("results/explanation_summary.csv")

cases = {"high_fidelity_strong_agreement": d.sort_values(["agreement", "lime_r2"], ascending=False).iloc[0],
         "low_fidelity": d.sort_values("lime_r2").iloc[0],
         "disagreement": d.drop(d.lime_r2.idxmin()).sort_values(["agreement", "direction", "lime_r2"]).iloc[0]}
c = pd.DataFrame(cases).T
c.to_csv("results/cases.csv")
detail = []
for name, case in cases.items():
    r = explain(test.loc[[case["index"]]], model, meta, ex)
    for f in dict.fromkeys(r["top_lime"] + r["top_shap"]):
        detail.append({"case": name, "feature": f, "value": test.at[case["index"], f],
                       "lime": r["lime"][f], "shap": r["shap"][f]})
pd.DataFrame(detail).to_csv("results/case_details.csv", index=False)

runs = {s: explain(test.loc[[sample.index[0]]], model, meta, ex, seed=s) for s in [0, 1, 2, 3, 4]}
stab = pd.DataFrame({f"seed_{s}": r["lime"] for s, r in runs.items()})
stab = stab.loc[stab.abs().mean(axis=1).sort_values(ascending=False).index].head(8)
stab.to_csv("results/seed_stability.csv")
seeds = pd.DataFrame([{"seed": s, "r2": r["r2"], "top3": " ".join(r["top_lime"])} for s, r in runs.items()])
seeds.to_csv("results/seed_runs.csv", index=False)
print(summary.round(4).to_string()); print(c.T.to_string()); print(pd.DataFrame(detail).round(3).to_string())
print(stab.round(4).to_string()); print(seeds.to_string())

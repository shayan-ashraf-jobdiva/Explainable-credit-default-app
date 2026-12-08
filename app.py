import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from explain import ART, explain, load

st.set_page_config(page_title="Credit default explainer", layout="wide")
resources = st.cache_resource(load)      # loads saved artifacts once; never retrains
model, meta, ex = resources()
FEATS = meta["features"]
test = st.cache_data(pd.read_csv)(ART / "test.csv.gz")

MONTHS = ["Sep 2005", "Aug 2005", "Jul 2005", "Jun 2005", "May 2005", "Apr 2005"]
PAY = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
LABEL = {"LIMIT_BAL": "Credit limit (NTD)", "SEX": "Sex", "EDUCATION": "Education",
         "MARRIAGE": "Marital status", "AGE": "Age"}
for i, m in enumerate(MONTHS, 1):
    LABEL[f"PAY_{i}"] = f"Repayment status, {m}"
    LABEL[f"BILL_AMT{i}"] = f"Bill amount, {m} (NTD)"
    LABEL[f"PAY_AMT{i}"] = f"Amount paid, {m} (NTD)"
OPTIONS = {"SEX": {1: "Male", 2: "Female"},
           "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
           "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"}}

st.title("Credit card default risk, explained")
st.caption("A course project. Not for real lending decisions.")
pick = st.number_input("Start from test example number", 0, len(test) - 1, 0)

with st.form("input"):
    cols = st.columns(4)
    values = {}
    for i, f in enumerate(FEATS):
        c, default, key = cols[i % 4], int(test.at[pick, f]), f"{f}_{pick}"
        if f in OPTIONS:
            keys = list(OPTIONS[f])
            values[f] = c.selectbox(LABEL[f], keys, keys.index(default), OPTIONS[f].get, key=key)
        elif f in PAY:
            values[f] = c.number_input(LABEL[f], -2, 8, default, key=key,
                                       help="-2 no use, -1 paid in full, 0 revolving, 1-8 months late")
        else:
            values[f] = c.number_input(LABEL[f], value=default, step=1, key=key)
    go = st.form_submit_button("Predict and explain")

if not go:
    st.stop()

errors = []
if values["LIMIT_BAL"] <= 0:
    errors.append("Credit limit must be greater than zero.")
if not 18 <= values["AGE"] <= 100:
    errors.append("Age must be between 18 and 100.")
errors += [f"{LABEL[f]} cannot be negative." for f in FEATS if f.startswith("PAY_AMT") and values[f] < 0]
if errors:
    for e in errors:
        st.error(e)
    st.stop()
outside = [LABEL[f] for f in FEATS if not meta["ranges"][f][0] <= values[f] <= meta["ranges"][f][1]]
if outside:
    st.warning("Outside the range seen in training, so treat results with caution: " + ", ".join(outside))

row = pd.DataFrame([values])[FEATS]
with st.spinner("Explaining..."):
    r = explain(row, model, meta, ex)
flag = r["prob"] >= meta["threshold"]
a, b, c = st.columns(3)
a.metric("Probability of default", f"{r['prob']:.1%}")
b.metric("Probability of no default", f"{1 - r['prob']:.1%}")
c.metric("Predicted class", "Default" if flag else "No default")
st.caption(f"A case is flagged as default at {meta['threshold']:.1%} or higher.")


def chart(s, title, xlabel):
    top = s.reindex(s.abs().sort_values(ascending=False).index[:10])[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh([f"{LABEL[f]} = {values[f]}" for f in top.index], top.values,
            color=["#c2410c" if v > 0 else "#1d4ed8" for v in top.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    return fig


st.subheader("Why? Orange raises the risk, blue lowers it")
left, right = st.columns(2)
with left:
    st.pyplot(chart(r["lime"], "LIME", "local surrogate weight (probability)"))
    st.write(f"Local weighted fidelity R²: **{r['r2']:.3f}**")
    st.write(f"Model: **{r['prob']:.3f}**, LIME surrogate: **{r['surrogate']:.3f}**")
    if r["r2"] < 0.3:
        st.info("The simple LIME model fits poorly here, so read its bars as rough hints.")
with right:
    st.pyplot(chart(r["shap"], "SHAP", "contribution to probability of default"))
    st.write(f"Output scale: **probability**. Baseline (expected value): **{r['base']:.4f}**")
    st.write(f"Reconstructed output: **{r['reconstructed']:.4f}**, "
             f"absolute error: **{r['recon_error']:.2e}**")

st.subheader("Do the two methods agree?")
d = "not applicable (no shared features)" if pd.isna(r["direction"]) else f"{r['direction']:.0%}"
st.write(f"Top-3 feature agreement: **{r['agreement']:.2f}**. Directional agreement: **{d}**.")
st.write("LIME top 3: " + ", ".join(LABEL[f] for f in r["top_lime"]))
st.write("SHAP top 3: " + ", ".join(LABEL[f] for f in r["top_shap"]))

st.subheader("In plain language")
reasons = "; ".join(f"{LABEL[f].lower()} ({'raises' if r['shap'][f] > 0 else 'lowers'} the risk)"
                    for f in r["top_shap"])
st.write(f"The model estimates a {r['prob']:.0%} chance of missing next month's payment. "
         f"Compared with a typical customer, the biggest influences were: {reasons}.")
st.write("**Limits:** these describe how the model behaves, not what causes someone to default. "
         "Changing a value will not necessarily change the real outcome. LIME is an approximation that "
         "varies with random sampling, and SHAP depends on the reference customers it compares against. "
         "Related inputs, such as bills in consecutive months, can share credit in misleading ways.")

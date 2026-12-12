import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from explain import ART, explain, load

st.set_page_config(page_title="Credit Default Risk Assistant", layout="wide")


@st.cache_resource
def resources():
    model, meta, ex = load()                      # saved artifacts only; nothing is retrained
    test = pd.read_csv(ART / "test.csv.gz")
    return model, meta, ex, test, model.predict_proba(test[meta["features"]])[:, 1]


model, meta, ex, test, probs = resources()
FEATS, THR = meta["features"], meta["threshold"]
PAY = [f"PAY_{i}" for i in range(1, 7)]
WHEN = ["Last month", "2 months ago", "3 months ago", "4 months ago", "5 months ago", "6 months ago"]
STATUS = {-2: "Card not used", -1: "Paid in full", 0: "Minimum / revolving"}
STATUS.update({n: f"{n} mo. late" for n in range(1, 9)})
OPTIONS = {"SEX": {1: "Male", 2: "Female"},
           "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
           "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"}}
LABEL = {"LIMIT_BAL": "Credit limit", "SEX": "Sex", "EDUCATION": "Education",
         "MARRIAGE": "Marital status", "AGE": "Age"}
for i, w in enumerate(WHEN, 1):
    LABEL[f"PAY_{i}"] = f"Repayment status, {w.lower()}"
    LABEL[f"BILL_AMT{i}"] = f"Bill, {w.lower()}"
    LABEL[f"PAY_AMT{i}"] = f"Payment made, {w.lower()}"


def show(f, v):
    if f in PAY:
        return STATUS.get(int(v), str(v))
    if f in OPTIONS:
        return OPTIONS[f].get(int(v), str(v))
    return f"{int(v)} years" if f == "AGE" else f"NTD {v:,.0f}"


def nearest(target):
    return int((pd.Series(probs) - target).abs().idxmin())


def load_example(idx):
    for f in FEATS:
        st.session_state[f"in_{f}"] = int(test.at[idx, f])
    st.session_state["run"] = True
    st.session_state.pop("result", None)


def reset():
    for f in FEATS:
        st.session_state[f"in_{f}"] = int(meta["medians"][f])
    st.session_state.pop("result", None)


for f in FEATS:
    st.session_state.setdefault(f"in_{f}", int(meta["medians"][f]))

page = st.sidebar.radio("Page", ["Assess a customer", "Model results (analysts)"])
st.sidebar.caption("Course project using the UCI Default of Credit Card Clients data (Taiwan, 2005). "
                   "Decision support only, not for real lending decisions.")

st.title("Credit Default Risk Assistant")

if page.startswith("Model results"):
    res = ART.parent / "results"
    comp = pd.read_csv(res / "model_comparison.csv")
    eval_df = pd.read_csv(res / "explanation_eval.csv")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = range(len(comp))
        w = 0.25
        for idx, (col, label, color) in enumerate([
            ("test_auc", "Test AUC", "#1d4ed8"),
            ("test_ap", "Test AP", "#0284c7"),
            ("test_f1", "Test F1", "#c2410c"),
        ]):
            ax.bar([i + (idx - 1) * w for i in x], comp[col], width=w, label=label, color=color)
        ax.set_xticks(list(x))
        ax.set_xticklabels(comp["model"].str.replace("_", " ").str.title())
        ax.set_ylim(0, 1.0)
        ax.set_title("Model comparison (test set)")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.scatter(eval_df["lime_r2"], eval_df["agreement"], alpha=0.75, color="#1e3a8a", edgecolors="white")
        ax.set_xlabel("LIME local fidelity (R²)")
        ax.set_ylabel("Top-3 agreement (LIME vs SHAP)")
        ax.set_title("Explanation fidelity vs. agreement (50 test rows)")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Model comparison")
    st.caption("5-fold stratified CV on training set (80%) and held-out test set (20%) metrics.")
    st.dataframe(comp.drop(columns="params").round(3), hide_index=True)
    st.subheader("Explanation quality on 50 test rows")
    st.caption("Summary of LIME fidelity (R²), SHAP reconstruction error, top-3 agreement, and directional agreement.")
    st.dataframe(pd.read_csv(res / "explanation_summary.csv", index_col=0).round(4))
    st.subheader("Representative cases")
    st.caption("Selected test observations illustrating high agreement, low LIME fidelity, and method disagreement.")
    st.dataframe(pd.read_csv(res / "cases.csv", index_col=0))
    st.dataframe(pd.read_csv(res / "case_details.csv").round(3), hide_index=True)
    st.subheader("LIME seed stability (one observation)")
    st.caption("LIME weights and top-3 features across 5 random seeds (0–4) for a single test observation.")
    st.dataframe(pd.read_csv(res / "seed_stability.csv", index_col=0).round(4))
    st.dataframe(pd.read_csv(res / "seed_runs.csv").round(3), hide_index=True)
    st.stop()

st.markdown("Estimate how likely a credit card customer is to **miss next month's payment**, "
            "and see **why** in plain language.")
with st.expander("How to use this page", expanded=False):
    st.markdown("1. Enter the customer's details, or load an example below.\n"
                "2. Press **Assess customer**.\n"
                "3. Read the verdict and the reasons. Open the other tabs for technical detail.")

st.caption("Quick start")
b = st.columns(4)
b[0].button("Example: reliable payer", on_click=load_example, args=(nearest(0.06),), use_container_width=True)
b[1].button("Example: borderline", on_click=load_example, args=(nearest(THR),), use_container_width=True)
b[2].button("Example: high risk", on_click=load_example, args=(nearest(0.75),), use_container_width=True)
b[3].button("Reset to typical customer", on_click=reset, use_container_width=True)

values = {}
with st.form("customer"):
    st.markdown("#### 1. About the customer")
    c = st.columns(5)
    values["LIMIT_BAL"] = c[0].number_input("Credit limit (NTD)", step=10000, key="in_LIMIT_BAL")
    values["AGE"] = c[1].number_input("Age (years)", step=1, key="in_AGE")
    for col, f, name in [(c[2], "SEX", "Sex"), (c[3], "EDUCATION", "Education"), (c[4], "MARRIAGE", "Marital status")]:
        values[f] = col.selectbox(name, list(OPTIONS[f]), format_func=OPTIONS[f].get, key=f"in_{f}")

    st.markdown("#### 2. Last six months of card activity")
    cols = st.columns(6)
    for i in range(1, 7):
        with cols[i - 1]:
            st.markdown(f"**{WHEN[i - 1]}**")
            values[f"PAY_{i}"] = st.selectbox(
                "Repayment", list(range(-2, 9)), format_func=STATUS.get, key=f"in_PAY_{i}",
                help="Card not used, paid in full, minimum paid (revolving credit), or how many months late (mo. = months).")
            values[f"BILL_AMT{i}"] = st.number_input("Bill (NTD)", step=1000, key=f"in_BILL_AMT{i}")
            values[f"PAY_AMT{i}"] = st.number_input("Paid (NTD)", min_value=0, step=500, key=f"in_PAY_AMT{i}")
    submit = st.form_submit_button("Assess customer", type="primary")

if submit or st.session_state.pop("run", False):
    problems = []
    if values["LIMIT_BAL"] <= 0:
        problems.append("Credit limit must be greater than zero.")
    if not 18 <= values["AGE"] <= 100:
        problems.append("Age must be between 18 and 100.")
    if problems:
        st.session_state.pop("result", None)
        for p in problems:
            st.error(p)
        st.stop()
    row = pd.DataFrame([values])[FEATS]
    with st.spinner("Assessing and explaining..."):
        st.session_state["result"] = {"values": values, "r": explain(row, model, meta, ex)}

res = st.session_state.get("result")
if not res:
    st.info("Enter the details above or load an example, then press **Assess customer**.")
    st.stop()
values, r = res["values"], res["r"]
prob, base = r["prob"], r["base"]

st.divider()
outside = [LABEL[f] for f in FEATS if not meta["ranges"][f][0] <= values[f] <= meta["ranges"][f][1]]
if prob >= THR:
    st.error(f"**Higher risk.** The model estimates a **{prob:.0%}** chance this customer will miss next "
             f"month's payment (average customer: {base:.0%}). Consider a manual review before extending credit.")
elif prob >= 0.7 * THR:
    st.warning(f"**Watch.** The model estimates a **{prob:.0%}** chance of a missed payment "
               f"(average customer: {base:.0%}). Consider keeping an eye on this account.")
else:
    st.success(f"**Lower risk.** The model estimates a **{prob:.0%}** chance of a missed payment "
               f"(average customer: {base:.0%}). No special action is indicated by the model.")
if outside:
    st.warning("Some values are outside what the model saw in training, so treat this estimate with extra "
               "caution: " + ", ".join(outside))
m = st.columns(3)
m[0].metric("Chance of missing payment", f"{prob:.1%}")
m[1].metric("Chance of paying on time", f"{1 - prob:.1%}")
m[2].metric("Model's call", "Default" if prob >= THR else "No default",
            help=f"Customers at or above {THR:.1%} estimated risk are flagged as likely defaults.")

util = values["BILL_AMT1"] / values["LIMIT_BAL"]
late_months = sum(values[f"PAY_{i}"] > 0 for i in range(1, 7))
total_bill = sum(max(values[f"BILL_AMT{i}"], 0) for i in range(1, 7))
total_paid = sum(values[f"PAY_AMT{i}"] for i in range(1, 7))
pay_ratio = f"{total_paid / total_bill:.0%}" if total_bill > 0 else "N/A"
st.caption(
    f"**Account snapshot (last 6 mo):** Latest credit utilization **{util:.0%}** · "
    f"Months with late payment **{late_months} of 6** · "
    f"Total paid / billed **{pay_ratio}** (NTD {total_paid:,.0f} / NTD {total_bill:,.0f})"
)

fig, ax = plt.subplots(figsize=(8, 1.15))
ax.barh([0], [0.7 * THR], color="#dcfce7", height=0.55)
ax.barh([0], [0.3 * THR], left=[0.7 * THR], color="#fef3c7", height=0.55)
ax.barh([0], [1.0 - THR], left=[THR], color="#fee2e2", height=0.55)
ax.axvline(base, color="#475569", linestyle="--", lw=1.4, label=f"Avg customer ({base:.0%})")
ax.axvline(THR, color="#b91c1c", linestyle=":", lw=1.6, label=f"Flag threshold ({THR:.0%})")
ax.scatter([prob], [0], color="#1e3a8a", s=110, zorder=5, label=f"This customer ({prob:.0%})")
ax.set_xlim(0, 1)
ax.set_yticks([])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.48), ncol=3, frameon=False, fontsize=8)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


def chart(s, title, xlabel):
    top = s.reindex(s.abs().sort_values(ascending=False).index[:10])[::-1]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh([f"{LABEL[f]}\n{show(f, values[f])}" for f in top.index], top.values,
            color=["#c2410c" if v > 0 else "#1d4ed8" for v in top.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def bullets(s, sign):
    s = s[s * sign >= 0.005].sort_values(ascending=sign < 0).head(5)
    if s.empty:
        return "- Nothing notable"
    pts = lambda v: f"about {round(abs(v) * 100)} point{'s' if round(abs(v) * 100) != 1 else ''}"
    return "\n".join(f"- **{LABEL[f]}**: {show(f, values[f])} ({pts(v)})" for f, v in s.items())


t1, t2, t3 = st.tabs(["Why this result", "Detailed explanations (LIME and SHAP)", "Do the two methods agree?"])
with t1:
    a, c = st.columns(2)
    a.markdown("##### What raises the risk")
    a.markdown(bullets(r["shap"], 1))
    c.markdown("##### What lowers the risk")
    c.markdown(bullets(r["shap"], -1))
    st.caption("Points are percentage points of estimated risk, compared with the average customer.")
    names = [LABEL[f].lower() for f in r["top_shap"]]
    top = "; ".join(names[:-1]) + "; and " + names[-1]
    st.markdown(f"**In plain language.** The model puts this customer's chance of missing next month's payment at "
                f"{prob:.0%}. The three factors that mattered most were: {top}.")
    if values["PAY_1"] >= 0:
        cf = dict(values, PAY_1=-1)
        cf_prob = float(model.predict_proba(pd.DataFrame([cf])[FEATS])[0, 1])
        delta = cf_prob - prob
        st.info(f"**What-if check:** If this customer had **paid in full last month** instead of "
                f"*{STATUS[int(values['PAY_1'])].lower()}*, estimated risk would shift from "
                f"**{prob:.1%}** to **{cf_prob:.1%}** ({delta:+.1%} percentage points).")
    st.markdown("**Please keep in mind.** This is decision support, and a credit officer makes the final call. "
                "The explanations describe how the model behaves, not what causes someone to default. "
                "LIME is an approximation that can change slightly between runs, and SHAP depends on the reference "
                "customers it compares against. Related inputs, such as bills in consecutive months, can share "
                "credit in misleading ways. The model also uses age, sex and marital status, which a real lender "
                "should not rely on.")

with t2:
    st.caption("Orange bars raise the estimated risk, blue bars lower it. Both methods explain the probability of default.")
    left, right = st.columns(2)
    with left:
        st.markdown("##### LIME")
        chart(r["lime"], "LIME: local surrogate weights", "weight (probability)")
        st.write(f"Local weighted fidelity R²: **{r['r2']:.3f}**")
        st.write(f"Model prediction: **{r['prob']:.3f}**. LIME surrogate prediction: **{r['surrogate']:.3f}**")
        if r["r2"] < 0.3:
            st.info("The simple LIME model fits poorly here, so read its bars as rough hints.")
    with right:
        st.markdown("##### SHAP")
        chart(r["shap"], "SHAP: contribution to probability", "contribution (probability)")
        st.write(f"Output scale: **probability**. Baseline (expected value): **{r['base']:.4f}**")
        st.write(f"Reconstructed model output: **{r['reconstructed']:.4f}**. "
                 f"Absolute error: **{r['recon_error']:.2e}**")

with t3:
    shared = round(r["agreement"] * 3)
    d = "not applicable (no shared features)" if pd.isna(r["direction"]) else f"{r['direction']:.0%}"
    st.write(f"Top-3 feature agreement: **{r['agreement']:.2f}** ({shared} of 3 features appear in both lists).")
    st.write(f"Directional agreement among shared features: **{d}**.")
    st.write("LIME top 3: " + ", ".join(LABEL[f] for f in r["top_lime"]))
    st.write("SHAP top 3: " + ", ".join(LABEL[f] for f in r["top_shap"]))
    union = list(dict.fromkeys(r["top_lime"] + r["top_shap"]))
    rows = []
    for f in union:
        lw, sw = float(r["lime"][f]), float(r["shap"][f])
        in_l, in_s = f in r["top_lime"], f in r["top_shap"]
        in_both = in_l and in_s
        rows.append({
            "Feature": LABEL[f],
            "Customer value": show(f, values[f]),
            "LIME weight": round(lw, 4),
            "SHAP contribution": round(sw, 4),
            "Top-3 in": "Both" if in_both else ("LIME only" if in_l else "SHAP only"),
            "Direction": ("Same" if (lw >= 0) == (sw >= 0) else "Opposite") if in_both else "—",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Higher agreement means the two methods tell the same story, so the explanation is easier to trust.")

summary_lines = [
    "CREDIT DEFAULT RISK ASSESSMENT SUMMARY",
    f"Predicted P(default): {prob:.1%} | Threshold: {THR:.1%} | Call: {'Default' if prob >= THR else 'No default'}",
    f"Average customer baseline (SHAP expected value): {base:.4f}",
    f"LIME local fidelity R^2: {r['r2']:.3f} | LIME surrogate: {r['surrogate']:.3f}",
    f"SHAP reconstructed output: {r['reconstructed']:.4f} | Abs error: {r['recon_error']:.2e} (probability scale)",
    f"Top-3 agreement: {r['agreement']:.2f} | Directional agreement: {d}",
    "Top-3 SHAP drivers: " + ", ".join(f"{LABEL[f]} ({show(f, values[f])}: {r['shap'][f]:+.4f})" for f in r["top_shap"]),
    "Top-3 LIME drivers: " + ", ".join(f"{LABEL[f]} ({show(f, values[f])}: {r['lime'][f]:+.4f})" for f in r["top_lime"]),
]
st.download_button(
    "Download assessment summary (.txt)",
    data="\n".join(summary_lines),
    file_name="credit_assessment.txt",
    mime="text/plain",
)

---
title: "Explainable Credit Card Default Prediction"
subtitle: "Machine Learning Project 2 (DRAFT: results from a 24,000-row development copy)"
---

# 1. Modeling workflow

**Problem.** Predict whether a credit card client will default on next month's payment, and explain each prediction.

**Data.** UCI Default of Credit Card Clients (Taiwan, 2005), 23 input features: credit limit, demographics, and six months of repayment status, bills and payments. The development copy has 24,000 rows, a 22.1% default rate and 24 duplicate rows. *Rerun on the full 30,000-row file before submission.*

**Preprocessing.** No missing values. Undocumented EDUCATION codes (0, 5, 6) were merged into "other", and MARRIAGE code 0 into "other". The split is 80/20, stratified, seed 42. Scaling and one-hot encoding for logistic regression sit inside the pipeline, so they are fitted on training folds only.

**Experiments.** Randomized search with stratified 5-fold CV on the training set, scored by ROC AUC: 10 configurations for logistic regression, 15 for Random Forest, 30 for LightGBM. Decision thresholds maximise F1 on out-of-fold training predictions. Full records are in `results/`.

| Model | CV AUC | Test AUC | Test AP | Test F1 | Precision | Recall | Brier |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.725 | 0.716 | 0.502 | 0.514 | 0.544 | 0.488 | 0.208 |
| Random Forest | 0.783 | 0.777 | 0.554 | 0.543 | 0.513 | 0.576 | 0.134 |
| LightGBM | 0.786 | 0.775 | 0.556 | 0.535 | 0.491 | 0.588 | 0.133 |

**Choice and trade-off.** LightGBM had the highest CV AUC, although its margin over Random Forest (0.003) is much smaller than the fold-to-fold standard deviation (about 0.011). It gains about 0.06 AUC over logistic regression, which we judge worth losing built-in coefficients, provided each prediction is explained. Part of the Brier gap may come from class weighting in the baseline.

# 2. Explainability findings

**Implementation.** LIME (tabular, discretised numeric features, 5,000 samples) and interventional TreeSHAP (100 background training rows) both explain P(default) and map to the 23 original features.

| Measure (50 test rows) | Mean | Median | Min | Max |
|---|---|---|---|---|
| LIME weighted R² | 0.239 | 0.163 | 0.093 | 0.504 |
| SHAP reconstruction error | < 0.0001 | < 0.0001 | < 0.0001 | < 0.0001 |
| Top-3 agreement | 0.673 | 0.667 | 0.000 | 1.000 |
| Directional agreement (49 rows) | 0.993 | 1.000 | 0.667 | 1.000 |

LIME fidelity is low overall: a linear model on binned features captures only a limited part of the local behaviour.

**Case 1, good fidelity and full agreement** (test row 1703, probability 0.764, R² 0.487). Both rank September, August and April repayment status first, all two months late and all raising risk. Even here the surrogate predicts 0.533, so "high" fidelity is only relative.

**Case 2, low fidelity** (row 1163, probability 0.098, R² 0.093). LIME stresses repayment status, credit limit and marital status; SHAP stresses July payment and September bill. A likely reason is that the model's behaviour near this low-risk point depends on interactions and step changes that one linear surrogate cannot represent. This is a hypothesis we have not tested.

**Case 3, disagreement** (row 1933, probability 0.297, agreement 0). For September repayment status (one month late), LIME gives +0.203 and SHAP +0.018. LIME measures the effect of being in the value's bin against sampled alternatives, whereas SHAP averages contributions against background clients, including interactions. Zero payments and bills may reduce what a one-month delay adds for this client; this is also untested.

**Seed stability.** For one observation, seeds 0 to 4 gave the same top three (September repayment status, credit limit, August payment), with R² from 0.144 to 0.165. Weights lower in the ranking varied more.

# 3. Application and deployment

**Interface.** A form pre-filled from a test example, input validation with out-of-range warnings, class probabilities, side-by-side LIME and SHAP charts with diagnostics, agreement measures, and a plain-language summary with limitations.

**Architecture and MLOps.** Training, explainer building and evaluation are separate scripts. The app loads saved artifacts and never retrains. Versions are pinned, searches are recorded, and two automated tests cover prediction and validation.

**Challenges.** The currency label "NT\$" was rendered as maths in Streamlit; it was renamed to NTD. *[Add deployment challenges after deploying.]*

# 4. Links and team notes

- Application: *[link]*
- Repository: *[link]*
- Contributions: *[member and contribution]*
- AI tools: Claude (Anthropic) was used to write the pipeline, explanation code, application and this draft. *[Add how the team checked and understood the work.]*

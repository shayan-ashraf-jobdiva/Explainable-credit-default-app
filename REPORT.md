---
title: "Explainable Credit Card Default Prediction"
subtitle: "Machine Learning Project 2 (DRAFT)"
---

# 1. Modeling workflow

**Problem.** Predict whether a credit card client will default on next month's payment, and explain each prediction.

**Data.** UCI Default of Credit Card Clients (Taiwan, 2005), 23 input features: credit limit, demographics, and six months of repayment status, bills and payments. The dataset has 30,000 rows, a 22.1% default rate and 35 rows that are duplicates once the ID is removed; these were kept.

**Preprocessing.** No missing values. Undocumented EDUCATION codes (0, 5, 6) were merged into "other", and MARRIAGE code 0 into "other". The split is 80/20, stratified, seed 42. Scaling and one-hot encoding for logistic regression sit inside the pipeline, so they are fitted on training folds only.

**Experiments.** Randomized search with stratified 5-fold CV on the training set, scored by ROC AUC: 10 configurations for logistic regression, 15 for Random Forest, 30 for LightGBM. Decision thresholds maximise F1 on out-of-fold training predictions. Full records are in `results/`.

| Model | CV AUC | Test AUC | Test AP | Test F1 | Precision | Recall | Brier |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.728 | 0.710 | 0.491 | 0.493 | 0.531 | 0.460 | 0.209 |
| Random Forest | 0.786 | 0.776 | 0.554 | 0.542 | 0.519 | 0.567 | 0.135 |
| LightGBM | 0.787 | 0.779 | 0.555 | 0.541 | 0.511 | 0.575 | 0.135 |

**Choice and trade-off.** LightGBM had the highest CV AUC, although its margin over Random Forest (0.001) is much smaller than the fold-to-fold standard deviation (about 0.005 to 0.006). It gains about 0.06 to 0.07 AUC over logistic regression, which we judge worth losing built-in coefficients, provided each prediction is explained. Part of the Brier gap may come from class weighting in the baseline.

# 2. Explainability findings

**Implementation.** LIME (tabular, discretised numeric features, 5,000 samples) and interventional TreeSHAP (100 background training rows) both explain P(default) and map to the 23 original features.

| Measure (50 test rows) | Mean | Median | Min | Max |
|---|---|---|---|---|
| LIME weighted R² | 0.232 | 0.167 | 0.090 | 0.550 |
| SHAP reconstruction error | < 0.0001 | < 0.0001 | < 0.0001 | < 0.0001 |
| Top-3 agreement | 0.740 | 0.667 | 0.333 | 1.000 |
| Directional agreement | 0.970 | 1.000 | 0.500 | 1.000 |

Of the 50 rows, 14 had full top-3 agreement, 33 shared two features and 3 shared one. The first 30 sampled rows alone give similar means: R² 0.252, agreement 0.722, directional agreement 0.961. LIME fidelity is low overall: a linear model on binned features captures only a limited part of the local behaviour.

**Case 1, high fidelity and full agreement** (test row 1137, probability 0.695, R² 0.550). Both rank September, August and July repayment status first (3, 2 and 2 months late), all raising risk. The surrogate predicts 0.671, close to the model.

**Case 2, low fidelity** (row 1178, probability 0.210, R² 0.090). The methods share only September repayment status in their top three. LIME gives the September bill a small negative weight (-0.009) while SHAP gives it a positive one (+0.026). A likely reason is that the effect of this small bill (326) depends on interactions with the payment amounts, which one linear surrogate cannot represent. This is a hypothesis we have not tested.

**Case 3, disagreement** (row 1208, probability 0.093, R² 0.134, agreement 0.333). LIME ranks credit limit in its top three (+0.022), but SHAP gives it almost nothing (+0.001); SHAP instead ranks the September bill and July payment. LIME measures the effect of being in a value's bin against sampled alternatives, whereas SHAP averages contributions against background clients, including interactions. Which of these drives the gap is untested. No sampled row had zero agreement.

**Seed stability.** For one observation, September repayment status ranked first under all five seeds, with a stable weight (-0.083 to -0.091). The second and third places were less stable: three seeds gave the September bill and August repayment status, while the other two brought in the August bill or July repayment status. R² ranged from 0.149 to 0.168. Only the leading feature should be treated as reliable for this observation.

# 3. Application and deployment

**Interface.** The app is designed for a bank credit officer rather than a data scientist. The officer enters plain-language details (credit limit, age, and for each of the last six months a repayment status, bill and payment), or loads an example customer in one click. Input is validated, with warnings for values outside the training range. The result opens with a colour-coded verdict (lower risk, watch, higher risk), the probability of default and of repaying, and the model's call at the tuned threshold. Three tabs follow: (1) *Why this result*, listing in plain words what raises and lowers the risk, with a non-technical summary and limitations; (2) *Detailed explanations*, with LIME and SHAP charts and their diagnostics (LIME fidelity and surrogate prediction; SHAP baseline, reconstruction and error, on the probability scale); (3) *Do the two methods agree?*, with top-3 and directional agreement. A separate analyst page shows model comparison and the explanation evaluation. The layout adapts to phone screens.

**Architecture and MLOps.** Training, explainer building and evaluation are separate scripts. The app loads saved artifacts and never retrains. Versions are pinned, searches are recorded, and four automated tests cover prediction, examples, validation, and the analyst results page.

**Challenges.** The currency label "NT\$" was rendered as maths in Streamlit; it was renamed to NTD. *[Add deployment challenges after deploying.]*

# 4. Links and team notes

- Application: *[link]*
- Repository: https://github.com/shayan-ashraf-jobdiva/Explainable-credit-default-app
- Contributions: *[member and contribution]*
- AI tools: Claude (Anthropic) was used to write the pipeline, explanation code, application and this draft. *[Add how the team checked and understood the work.]*

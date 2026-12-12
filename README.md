# Explainable credit card default prediction

LightGBM / Random Forest / logistic regression on UCI "Default of Credit Card Clients",
with LIME and SHAP explanations in a Streamlit app. Both explain P(default).

## Reproduce (Python 3.12)
1. `pip install -r requirements.txt`
2. Download the data from https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients into `data/`
3. `python train.py "data/default of credit card clients.xls"`
4. `python explain.py`      (builds and saves the explainers)
5. `python evaluate.py`     (50-row evaluation, cases, seed stability)
6. `python analysis.py figures` and `python analysis.py lime` (report figures and LIME sensitivity experiments; the second takes a few minutes)
7. `python -m pytest -q test_app.py`
8. `streamlit run app.py`

## Layout
- `artifacts/` saved model, explainers, SHAP/LIME background data, test set
- `results/` hyperparameter search records, evaluation tables and `figures/`
- `analysis.py` report figures and LIME sensitivity experiments

The app only loads artifacts; it never retrains.

## Deploy (Streamlit Community Cloud)
Push to GitHub, create a new app pointing at `app.py`, and choose Python 3.12
(the saved explainers depend on the Python and library versions).

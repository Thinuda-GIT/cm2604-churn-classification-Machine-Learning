# Telco Customer Churn Prediction (CM2604 Coursework)

Binary classification of customer churn (Yes/No) on the IBM *Telco Customer Churn* dataset,
comparing K-Nearest Neighbours, Logistic Regression and Random Forest, each with and without
hyperparameter tuning, plus a fairness and ethics review.

> Status: in progress. Results will be added once the experiments have run.

## Repository structure

| Path | Contents |
|---|---|
| `data/` | Dataset CSV (see *Data* below) |
| `notebooks/` | Jupyter notebooks: EDA, modelling, evaluation, fairness |
| `src/` | Reusable Python modules (config, preprocessing, models) |
| `figures/` | PNG figures produced by the notebooks and used in the report |
| `report/` | Report draft |

## Data

Source: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(IBM sample data). Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it in `data/`.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Then run the notebooks in `notebooks/` in numerical order. All random steps use `RANDOM_STATE = 42`
(see `src/config.py`), so results are reproducible.

## Results summary

To be added.

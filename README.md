# Telco Customer Churn Prediction (CM2604 Coursework)

Binary classification of customer churn (Yes/No) on the IBM *Telco Customer Churn* dataset.
K-Nearest Neighbours, Logistic Regression and Random Forest are compared with default and tuned
hyperparameters inside leakage-safe scikit-learn pipelines. The project also includes a fairness audit and an AI-ethics review.

**Author:** [NAME] ([STUDENT ID]) · **Module:** CM2604 Machine Learning (RGU / IIT)

## Results summary

Held-out test set: 1,409 customers, 374 churners. The primary metric is F1 for the churn class.

| Model | Setting | CV F1 (mean ± sd) | Test F1 | Test recall | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | baseline | 0.565 ± 0.010 | 0.565 | 0.741 | 0.482 | 0.771 |
| KNN | tuned | 0.621 ± 0.009 | 0.600 | 0.807 | 0.573 | 0.818 |
| Logistic Regression | baseline | 0.628 ± 0.020 | 0.611 | 0.791 | 0.635 | 0.842 |
| Logistic Regression | tuned | 0.631 ± 0.020 | 0.627 | 0.797 | 0.628 | 0.840 |
| Random Forest | baseline | 0.611 ± 0.026 | 0.596 | 0.647 | 0.608 | 0.820 |
| **Random Forest** | **tuned** | **0.636 ± 0.012** | **0.641** | 0.789 | **0.648** | **0.844** |

- **Recommended model:** tuned Random Forest (200 trees, min_samples_leaf 5, min_samples_split 20,
  `class_weight='balanced'`), deployed **without** gender, SeniorCitizen, Partner or Dependents.
  Without them, test F1 is 0.634 (0.641 with them). Tuned Logistic Regression is kept as the interpretable benchmark.
- **Main churn drivers:** month-to-month contract, short tenure, fibre-optic internet, electronic-check
  payment, and no online security or tech support.
- **Fairness:** no gender bias. Recall is 16–19 points lower for churners with a partner or dependents,
  and seniors have a higher false-positive rate. Removing the attributes does not close these gaps,
  because other features act as proxies (details in notebook 05).

## Repository structure

| Path | Contents |
|---|---|
| `data/` | Dataset CSV (IBM sample, as published on Kaggle) |
| `notebooks/01_eda.ipynb` | Data audit, cleaning rationale, EDA figures and insights, K-Means segments |
| `notebooks/02_preprocessing.ipynb` | Split, pipeline, feature-set and imbalance experiments |
| `notebooks/03_models.ipynb` | Theory notes, baseline and GridSearchCV-tuned models, bias–variance curves |
| `notebooks/04_evaluation.ipynb` | Test-set metrics, confusion matrices, ROC/PR curves, feature importance |
| `notebooks/05_fairness_ethics.ipynb` | Per-group fairness audit, blind-model experiment, ethics and post-deployment plan |
| `src/` | Reusable modules: `config`, `data_prep`, `preprocessing`, `models`, `plot_style` |
| `figures/` | All PNG figures (numbers match the notebooks and the report) |
| `results/` | CSV/JSON results behind every reported number |

## Data

Source: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(IBM sample data). The CSV is included in `data/`. To download it yourself, save it as
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in numerical order, choosing the kernel of this environment. Notebook 03 runs three grid searches
(about 7 minutes on a 12-core laptop). Every random step uses `RANDOM_STATE = 42` (`src/config.py`), so all
results are reproducible.

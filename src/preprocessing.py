"""Train/test split, feature engineering and leakage-safe preprocessing pipelines.

Everything that LEARNS from data (scaler means/stds, one-hot categories, SMOTE neighbours)
lives inside a Pipeline. When the Pipeline is cross-validated, those steps are re-fitted on
the training folds only, so the validation fold and the test set never influence them.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.pipeline import Pipeline   # imblearn's Pipeline allows SMOTE as a step

from src.config import RANDOM_STATE, TARGET

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
SERVICE_COLS = ["PhoneService", "MultipleLines"] + ADDON_COLS


def split_data(df, test_size=0.2):
    """Stratified 80/20 split: both parts keep the same ~26.5% churn rate.

    customerID is dropped: it is a unique label with no predictive meaning, and a model
    could only memorise it.
    """
    X = df.drop(columns=["customerID", TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def cv_splitter(n_splits=5):
    """Stratified 5-fold CV: every fold keeps the churn ratio; shuffled with a fixed seed."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-by-row feature changes. Learns nothing in fit(), so it cannot leak.

    recode_redundant : 'No internet service' / 'No phone service' -> 'No'
                       (that information is already in InternetService / PhoneService)
    drop_total       : drop TotalCharges (almost exactly tenure x MonthlyCharges, r = 0.9996)
    add_features     : add tenure_group, n_services and avg_monthly_spend
    drop_cols        : extra columns to remove, e.g. sensitive attributes for a 'blind' model
    """

    def __init__(self, recode_redundant=True, drop_total=False, add_features=False, drop_cols=()):
        self.recode_redundant = recode_redundant
        self.drop_total = drop_total
        self.add_features = add_features
        self.drop_cols = drop_cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.recode_redundant:
            X[ADDON_COLS] = X[ADDON_COLS].replace("No internet service", "No")
            X["MultipleLines"] = X["MultipleLines"].replace("No phone service", "No")
        if self.add_features:
            # Contract-length-style tenure bands, matching the steep early drop in churn (EDA Fig 4)
            X["tenure_group"] = pd.cut(X["tenure"], bins=[-1, 12, 24, 48, 72],
                                       labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
            # How many services the customer pays for (more services = more 'locked in')
            X["n_services"] = (X[SERVICE_COLS] == "Yes").sum(axis=1) + (X["InternetService"] != "No")
            # Average actually paid per month; tenure 0 customers have paid nothing yet, so use MonthlyCharges
            X["avg_monthly_spend"] = np.where(X["tenure"] > 0,
                                              X["TotalCharges"] / X["tenure"].clip(lower=1),
                                              X["MonthlyCharges"])
        if self.drop_total:
            X = X.drop(columns="TotalCharges")
        if self.drop_cols:
            X = X.drop(columns=list(self.drop_cols))
        return X


def build_preprocessor(scale=True):
    """One-hot encode text columns; standardise numeric columns (optional).

    Columns are picked by dtype *after* feature engineering, so the same code works for
    every feature set.
    - OneHotEncoder(drop='if_binary'): yes/no columns become one 0/1 column; multi-level
      columns keep one column per level so every level stays readable in LR coefficients.
      handle_unknown='ignore' means an unseen category in new data becomes all zeros
      instead of crashing.
    - StandardScaler: z = (x - mean) / std, fitted on training data only.
      Needed by KNN (distance) and LR (gradient-based fitting + fair L1/L2 penalty);
      not needed by Random Forest, whose splits only depend on the order of values.
    """
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("num", numeric, make_column_selector(dtype_include=np.number)),
         ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
          make_column_selector(dtype_exclude=np.number))],
        verbose_feature_names_out=False,
    )


def make_pipeline(model, scale=True, sampler=None, **fe_options):
    """FeatureEngineer -> preprocessing -> (optional SMOTE) -> model, as one estimator.

    SMOTE sits inside the imblearn Pipeline, so it only runs during fit() on training data.
    At predict() time it is skipped, so validation/test data are never resampled.
    """
    steps = [("features", FeatureEngineer(**fe_options)),
             ("prep", build_preprocessor(scale=scale))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return Pipeline(steps)

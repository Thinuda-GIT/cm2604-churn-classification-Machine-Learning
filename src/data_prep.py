"""Loading and row-level cleaning of the Telco Customer Churn data.

Only deterministic, row-by-row fixes happen here. Nothing is *learned* from the data
(no means, medians or scalers), so running this before the train/test split cannot
leak test-set information into training. Anything learned lives in the sklearn Pipeline.
"""
import pandas as pd

from src.config import DATA_PATH, TARGET


def load_raw(path=DATA_PATH):
    """Read the CSV exactly as published."""
    return pd.read_csv(path)


def clean(df):
    """Return a cleaned copy of the raw data.

    1. TotalCharges is stored as text because 11 rows hold a blank string. All 11 are
       customers with tenure = 0 who have not been billed yet, so their true total is 0.
       We set 0 instead of dropping rows or imputing a mean (a mean would invent charges).
    2. Churn Yes/No -> 1/0 so it can be used as the target y.
    """
    df = df.copy()
    blank = df["TotalCharges"].astype(str).str.strip() == ""
    assert (df.loc[blank, "tenure"] == 0).all(), "blank TotalCharges should only occur at tenure 0"
    df.loc[blank, "TotalCharges"] = "0"
    df["TotalCharges"] = df["TotalCharges"].astype(float)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def load_clean(path=DATA_PATH):
    return clean(load_raw(path))

"""Shared settings used by every script and notebook, so results are reproducible."""
from pathlib import Path

# Fixed seed for every random step (train/test split, CV shuffling, Random Forest, SMOTE)
RANDOM_STATE = 42

# Project paths, worked out relative to this file so the code runs from any folder
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = ROOT / "figures"

TARGET = "Churn"

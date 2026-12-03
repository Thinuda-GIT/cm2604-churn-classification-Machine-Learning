"""The three classifiers: baseline pipelines and hyperparameter search spaces.

Settings chosen in notebook 02 by 5-fold CV on the training set:
- feature set C: original features + tenure_group, n_services, avg_monthly_spend (TotalCharges kept)
- imbalance: class_weight='balanced' for LR and RF; SMOTE (training folds only) for KNN
- scaling: StandardScaler for KNN and LR; none for RF (tree splits ignore feature scale)

"Baseline" = default hyperparameters + the settings above, so tuning is the ONLY difference
between the two experimental settings.
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.config import RANDOM_STATE
from src.preprocessing import make_pipeline

FEATURE_SET = dict(drop_total=False, add_features=True)
MODEL_NAMES = ["KNN", "LogReg", "RandomForest"]


def baseline_pipeline(name):
    """Pipeline with default hyperparameters for the given model name."""
    if name == "KNN":
        return make_pipeline(KNeighborsClassifier(), scale=True,
                             sampler=SMOTE(random_state=RANDOM_STATE), **FEATURE_SET)
    if name == "LogReg":
        # max_iter raised only so the optimiser converges; it is not a modelling choice
        return make_pipeline(LogisticRegression(class_weight="balanced", max_iter=5000,
                                                random_state=RANDOM_STATE),
                             scale=True, **FEATURE_SET)
    if name == "RandomForest":
        return make_pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                             scale=False, **FEATURE_SET)
    raise ValueError(name)


C_VALUES = np.logspace(-3, 2, 11)    # 0.001 ... 100, evenly spaced on a log scale

PARAM_GRIDS = {
    # k: small = flexible (low bias, high variance); large = smooth (high bias, low variance)
    # weights: 'distance' lets closer neighbours count more
    # p: 1 = Manhattan distance, 2 = Euclidean distance (Minkowski metric)
    "KNN": {
        "model__n_neighbors": list(range(3, 62, 2)),     # odd k avoids tied votes
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    },
    # C = 1 / regularisation strength: small C = strong penalty (simpler model, more bias)
    # l1_ratio: 0 = L2 (ridge), 1 = L1 (lasso, can set coefficients to exactly 0), 0.5 = elastic net
    # (scikit-learn 1.8+ expresses the penalty through l1_ratio; the old `penalty=` is deprecated)
    "LogReg": [
        {"model__solver": ["lbfgs"], "model__l1_ratio": [0.0], "model__C": C_VALUES},
        {"model__solver": ["liblinear", "saga"], "model__l1_ratio": [0.0, 1.0], "model__C": C_VALUES},
        {"model__solver": ["saga"], "model__l1_ratio": [0.5], "model__C": C_VALUES},
    ],
    # More trees = lower variance (never more overfitting, just slower).
    # max_depth / min_samples_split / min_samples_leaf limit tree growth = less variance, more bias.
    # max_features: features tried per split; fewer = less correlated trees = lower ensemble variance.
    "RandomForest": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [None, 6, 10, 15],
        "model__min_samples_split": [2, 10, 20],
        "model__min_samples_leaf": [1, 5, 10],
        "model__max_features": ["sqrt", 0.5],
    },
}

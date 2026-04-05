"""
config.py — Central configuration for the Fake Instagram Detector.
All hyper-parameters, paths, and feature definitions live here.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PATHS = {
    "data":    os.path.join(BASE_DIR, "data",    "instagram_accounts.csv"),
    "models":  os.path.join(BASE_DIR, "models"),
    "outputs": os.path.join(BASE_DIR, "outputs"),
}

# ─── Feature Columns ──────────────────────────────────────────────────────────

FEATURES = [
    "profile pic",
    "nums/length username",
    "fullname words",
    "nums/length fullname",
    "name==username",
    "description length",
    "external URL",
    "private",
    "#posts",
    "#followers",
    "#follows",
    "followers_following_ratio",
]

TARGET = "fake"

# Readable display names for plots / UI
FEATURE_DISPLAY = {
    "profile pic":              "Has Profile Picture",
    "nums/length username":     "Nums in Username (%)",
    "fullname words":           "Words in Full Name",
    "nums/length fullname":     "Nums in Full Name (%)",
    "name==username":           "Name = Username",
    "description length":       "Bio Length (chars)",
    "external URL":             "Has External URL",
    "private":                  "Private Account",
    "#posts":                   "Post Count",
    "#followers":               "Follower Count",
    "#follows":                 "Following Count",
    "followers_following_ratio":"Follower/Following Ratio",
}

# ─── XGBoost Hyper-parameters ────────────────────────────────────────────────

MODEL_PARAMS = {
    # Booster (optimized via Optuna)
    "n_estimators":       673,
    "learning_rate":      0.019,
    "max_depth":          9,
    "min_child_weight":   1,
    "gamma":              0.095,

    # Regularisation (optimized via Optuna)
    "subsample":          0.90,
    "colsample_bytree":   0.574,
    "reg_alpha":          0.00016,
    "reg_lambda":         0.0033,

    # Misc
    "objective":          "binary:logistic",
    "eval_metric":        "auc",
    "random_state":       42,
    "n_jobs":             1,
    "early_stopping_rounds": 30,
}

# ─── Training Config ─────────────────────────────────────────────────────────

TRAIN_CONFIG = {
    "test_size":    0.20,
    "val_size":     0.15,   # of training set, used for early stopping
    "random_state": 42,
    "cv_folds":     5,
}

# ─── Inference Thresholds ─────────────────────────────────────────────────────

THRESHOLDS = {
    "fake_default":  0.50,   # standard binary decision
    "fake_high_recall": 0.35,  # flag more accounts (higher recall, lower precision)
    "fake_high_precision": 0.65, # only flag very likely fakes
}

"""
utils.py — Data loading, preprocessing helpers, and logging setup.
"""

import logging
import sys
import numpy as np
import pandas as pd

from config import FEATURES, TARGET


# ─── Logging ──────────────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
            datefmt="%H:%M:%S"
        ))
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    return logger


logger = get_logger(__name__)


# ─── Loading ──────────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """Read CSV, strip whitespace from column names."""
    df = pd.read_csv(path, encoding='utf-8')
    df.columns = df.columns.str.strip()
    logger.info(f"Loaded {len(df)} rows from '{path}'")
    return df


# ─── Preprocessing ────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and feature-engineer the raw Instagram dataset.
    Steps:
      1. Drop exact duplicates
      2. Clip extreme outliers in follower/following counts
      3. Engineer derived features
      4. Fill any remaining NaN with column median
      5. Validate expected columns are present
    """
    initial_len = len(df)

    # 1. Duplicates
    df = df.drop_duplicates().copy()
    logger.info(f"Dropped {initial_len - len(df)} duplicate rows")

    # 2. Clip outliers (IQR × 10 ceiling to preserve heavy-tails)
    for col in ["#followers", "#follows", "#posts"]:
        if col in df.columns:
            cap = df[col].quantile(0.99)
            df[col] = df[col].clip(upper=cap)

    # 3. Derived features
    if "followers_following_ratio" not in df.columns:
        denom = df["#follows"].replace(0, np.nan)
        df["followers_following_ratio"] = df["#followers"] / denom
        df["followers_following_ratio"] = df["followers_following_ratio"].fillna(df["#followers"])

    # 4. Fill NaN
    for col in FEATURES:
        if col in df.columns:
            median = df[col].median()
            n_missing = df[col].isna().sum()
            if n_missing:
                logger.warning(f"  Filling {n_missing} NaN in '{col}' with median={median:.3f}")
            df[col] = df[col].fillna(median)

    # 5. Validate
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    logger.info(f"Preprocessing complete. Final shape: {df.shape}")
    return df


# ─── Inference helpers ────────────────────────────────────────────────────────

def build_input_dict() -> dict:
    """Return a template dict with all feature keys set to 0."""
    return {f: 0 for f in FEATURES}


def dict_to_df(account: dict) -> pd.DataFrame:
    """Convert a single account dict → single-row DataFrame."""
    row = {f: [account.get(f, 0)] for f in FEATURES}
    return pd.DataFrame(row)


def interpret_score(score: float, threshold: float = 0.50) -> dict:
    """
    Map raw probability → human-readable verdict + risk tier.
    Returns:
      verdict  : "FAKE" | "REAL"
      risk     : "HIGH" | "MEDIUM" | "LOW"
      confidence: float (0–1)
    """
    if score >= 0.75:
        risk = "HIGH"
    elif score >= 0.50:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "verdict":    "FAKE" if score >= threshold else "REAL",
        "risk":       risk,
        "confidence": round(float(score), 4),
        "threshold":  threshold,
    }

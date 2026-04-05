"""
predict.py — Run inference on new accounts using a trained model.

Usage (CLI):
    python predict.py --input accounts.csv --output results.csv
    python predict.py --single '{"#followers":50,"#follows":900,"#posts":2}'

Usage (Python):
    from predict import FakeAccountDetector
    det = FakeAccountDetector()
    result = det.predict_one({"#followers": 50, "#follows": 900, ...})
    print(result)
"""

import argparse
import ast
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

# Allow running from src/ directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PATHS, FEATURES, THRESHOLDS
from utils import get_logger, dict_to_df, interpret_score, preprocess, load_data

logger = get_logger(__name__)


class FakeAccountDetector:
    """
    Wrapper around the trained XGBoost model.

    Attributes
    ----------
    model  : xgboost.XGBClassifier
    scaler : sklearn.preprocessing.StandardScaler
    threshold : float — decision boundary for fake label
    """

    def __init__(
        self,
        model_dir: str = None,
        threshold: float = THRESHOLDS["fake_default"],
    ):
        model_dir = model_dir or PATHS["models"]
        self.threshold = threshold
        self.model, self.scaler = self._load(model_dir)

    # ── Loading ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load(model_dir: str):
        model_path  = os.path.join(model_dir, "xgb_model.pkl")
        scaler_path = os.path.join(model_dir, "scaler.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No trained model found at '{model_path}'. "
                "Run `python src/train.py` first."
            )

        with open(model_path,  "rb") as f: model  = pickle.load(f)
        with open(scaler_path, "rb") as f: scaler = pickle.load(f)
        logger.info(f"Model loaded from '{model_dir}'")
        return model, scaler

    # ── Single prediction ─────────────────────────────────────────────────────

    def predict_one(self, account: dict) -> dict:
        """
        Parameters
        ----------
        account : dict  — feature key/value pairs (missing features → 0)

        Returns
        -------
        dict with keys: verdict, risk, confidence, threshold, raw_features
        """
        df = dict_to_df(account)
        X  = pd.DataFrame(self.scaler.transform(df), columns=FEATURES)
        score = float(self.model.predict_proba(X)[0, 1])
        result = interpret_score(score, self.threshold)
        result["raw_features"] = account
        return result

    # ── Batch prediction ──────────────────────────────────────────────────────

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parameters
        ----------
        df : pd.DataFrame with at least the columns in FEATURES

        Returns
        -------
        df with additional columns: fake_prob, verdict, risk
        """
        # Fill missing feature cols with 0
        for col in FEATURES:
            if col not in df.columns:
                df[col] = 0

        X  = df[FEATURES].copy()
        Xs = pd.DataFrame(self.scaler.transform(X), columns=FEATURES)

        probs = self.model.predict_proba(Xs)[:, 1]
        df = df.copy()
        df["fake_prob"] = probs
        df["verdict"]   = ["FAKE" if p >= self.threshold else "REAL" for p in probs]
        df["risk"]      = [
            "HIGH"   if p >= 0.75 else
            "MEDIUM" if p >= 0.50 else
            "LOW"
            for p in probs
        ]
        return df

    # ── Threshold tuning helper ───────────────────────────────────────────────

    def score_summary(self, df: pd.DataFrame) -> dict:
        """Return count of FAKE/REAL/HIGH/MEDIUM/LOW across a batch result."""
        return {
            "total":  len(df),
            "fake":   int((df["verdict"] == "FAKE").sum()),
            "real":   int((df["verdict"] == "REAL").sum()),
            "high":   int((df["risk"]    == "HIGH").sum()),
            "medium": int((df["risk"]    == "MEDIUM").sum()),
            "low":    int((df["risk"]    == "LOW").sum()),
        }


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fake Instagram Account Detector — Inference"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input",  "-i",
        help="Path to CSV file with accounts to classify"
    )
    group.add_argument(
        "--single", "-s",
        help='JSON string of a single account, e.g. \'{"#followers":50}\''
    )
    parser.add_argument(
        "--output", "-o",
        default=os.path.join(PATHS["outputs"], "predictions.csv"),
        help="Output CSV path (for batch mode)"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=THRESHOLDS["fake_default"],
        help="Decision threshold (default: 0.50)"
    )
    args = parser.parse_args()

    detector = FakeAccountDetector(threshold=args.threshold)

    if args.single:
        try:
            account = json.loads(args.single)
        except json.JSONDecodeError:
            # Try Python dict syntax (handles single quotes)
            try:
                account = ast.literal_eval(args.single)
            except (ValueError, SyntaxError):
                logger.error("Invalid JSON or dict format. Use double quotes for JSON or Python dict syntax.")
                sys.exit(1)
        result  = detector.predict_one(account)
        print(json.dumps(result, indent=2))

    else:
        df = pd.read_csv(args.input)
        df = df.drop(columns=["fake"], errors="ignore")   # drop label if present
        results = detector.predict_batch(df)
        results.to_csv(args.output, index=False)
        summary = detector.score_summary(results)
        print(json.dumps(summary, indent=2))
        logger.info(f"Predictions saved → {args.output}")


if __name__ == "__main__":
    main()
